"""
FastAPI 接口层与项目闭环入口

负责承接前端的任务提交、任务取消、文件上传/下载、输出文件列表查询和
WebSocket 长连接。HTTP 接口只做轻量调度，真正的 DeepAgents 执行放到后台
任务中；执行进度、工具调用和最终结果由 monitor 按 thread_id 推送给前端。
"""

import asyncio
import os
import secrets

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import aiofiles
import uvicorn
from fastapi import(
    FastAPI,
    File,
    Form,
    HTTPException,
    Depends,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect

)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field,ConfigDict,JsonValue
from langgraph.graph.state import CompiledStateGraph
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.factory import create_main_agent
from app.agent.main_agent import (
    get_pending_interrupts,
    prepare_resume_command,
    resume_deep_agent,
    run_deep_agent,
)
from app.memory.state import WorkingMemoryContext, assert_checkpoint_scope
from app.memory.checkpointer import open_checkpointer
from app.memory.runtime import open_memory_store
from app.api.monitor import manager
from app.utils.upload_guard import (
    MAX_UPLOAD_BYTES,
    sanitize_upload_name,
    validate_thread_id,
)

# `MAX_UPLOAD_BYTES` is imported above and remains a module-level name
# so tests can monkeypatch it.

@asynccontextmanager
async def lifespan(_app:FastAPI):
    """
    服务生命周期入口。

    启动时打开检查点、创建共享记忆 Store 和主智能体，并绑定事件循环。
    关闭时先等待后台任务退出，再关闭向量化客户端和数据库。
    """
    loop = asyncio.get_running_loop()
    manager.set_loop(loop)
    print(f"[Server] WebSocket Manager bound to loop: {id(loop)}")
    _app.state.agent = None
    async with open_checkpointer() as checkpointer, open_memory_store() as store:
        _app.state.agent = create_main_agent(checkpointer, store=store)
        try:
            yield
        finally:
            # 先停止接收新任务，再等待使用当前数据库连接的任务退出。
            _app.state.agent = None
            pending = list(running_tasks)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            active_tasks.clear()
            running_tasks.clear()
            thread_locks.clear()


# 当前文件位于 app/api/server.py，运行时目录统一收敛到 app 目录
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent

app = FastAPI(title="DeepAgents API",lifespan=lifespan)

# 保存 thread_id -> 后台 Agent 任务，用于同一会话任务替换和主动取消
active_tasks: dict[str, asyncio.Task] = {}
# 额外跟踪正在退出的旧任务；替换 active_tasks 后它们仍可能使用检查点连接。
running_tasks: set[asyncio.Task] = set()
# 仅保护当前服务进程；多进程部署需要共享的会话锁或任务队列。
thread_locks: dict[str, asyncio.Lock] = {}


def _thread_lock(thread_id: str) -> asyncio.Lock:
    """普通执行、恢复执行和中断查询使用同一把会话锁。"""
    return thread_locks.setdefault(thread_id, asyncio.Lock())

# output 保存每个会话最终工作区，前端只允许从这里浏览和下载生成文件
output_dir = project_root / "output"
output_dir.mkdir(exist_ok=True)

# updated 暂存用户上传文件，run_deep_agent 启动时会复制到对应 output/session_xxx
updated_dir = project_root / "updated"
updated_dir.mkdir(exist_ok=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class TaskRequest(BaseModel):
    query : str
    thread_id : str = None
    # 项目选择不是鉴权；当前本地模式的用户身份由服务端配置提供。
    project_id: str | None = Field(default=None, min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')



class ResumeRequest(BaseModel):
    '''提交某次待处理中断的人工回复'''

    model_config = ConfigDict(extra= 'forbid')

    interrupt_id : str = Field(min_length= 1)
    checkpoint_id : str = Field(min_length= 1)
    value:JsonValue


def validate_reviewer_token(
        token:str | None
)->None:
    '''校验本地审核口令，通过后允许继续处理请求'''

    agnet_review_token = os.getenv('AGENT_REVIEW_TOKEN')
    if not agnet_review_token :
        raise HTTPException(status_code=503,detail='审核口令未配置')

    if not token:
        raise HTTPException(status_code=401, detail="请提供审核口令")

    if not secrets.compare_digest(
        token.encode('utf-8'),
        agnet_review_token.encode('utf-8')
    ):
        raise HTTPException(status_code=401, detail="审核口令无效")




# 解析请求头后交给项目自己的校验函数，统一处理缺失或错误的口令。
_reviewer_bearer = HTTPBearer(auto_error=False)


def _require_reviewer(
    credentials: HTTPAuthorizationCredentials | None = Depends(_reviewer_bearer),
) -> None:
    """作为路由依赖，在读取待办和恢复任务前校验本地审核口令。"""
    token = credentials.credentials if credentials is not None else None
    try:
        validate_reviewer_token(token)
    except HTTPException as exc:
        if exc.status_code == 401:
            exc.headers = {"WWW-Authenticate": "Bearer"}
        raise


def _forget_task(thread_id : str, task : asyncio.Task) -> None:
    """
    清理已结束任务的登记关系。

    done_callback 触发时，active_tasks 中可能已经被新任务替换；只有仍是同一个
    task 时才删除，避免误清理同 thread_id 下刚启动的新任务。
    """

    running_tasks.discard(task)
    if active_tasks.get(thread_id) is task:
        active_tasks.pop(thread_id, None)

async def _run_after_previous(
    agent: CompiledStateGraph,
    query: str,
    thread_id: str,
    previous: asyncio.Task | None,
    project_id: str | None = None,
) -> None:
    """同一会话替换任务时，等待旧任务退出后才开始读写检查点。"""
    if previous is not None:
        await asyncio.gather(previous, return_exceptions=True)
    async with _thread_lock(thread_id):
        await run_deep_agent(query, thread_id, agent=agent, project_id=project_id)


@app.post("/api/task")
async def run_task(request:TaskRequest):
    """
    启动一次 DeepAgents 后台任务。

    HTTP 请求只负责创建后台协程并立即返回，后续执行轨迹、子智能体调用和最终
    答案都会由 monitor 通过 `/ws/{thread_id}` 推送给同一会话的前端。
    """

    thread_id  = request.thread_id or str(uuid.uuid4())
    try:
        thread_id = validate_thread_id(thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    agent = getattr(app.state, "agent", None)
    if agent is None:
        raise HTTPException(status_code=503, detail="智能体尚未启动或服务正在关闭")

    # 立即登记新任务；它在后台等待旧任务结束，接口仍然立即返回。
    # 连续替换会形成等待链，避免多个请求同时读写同一个 thread_id 的状态。
    old_task = active_tasks.get(thread_id)
    if old_task is not None and not old_task.done():
        old_task.cancel()
    task = asyncio.create_task(
        _run_after_previous(agent, request.query, thread_id, old_task, request.project_id)
    )
    running_tasks.add(task)
    active_tasks[thread_id] = task
    task.add_done_callback(lambda finished_task: _forget_task(thread_id, finished_task))

    return {"status":"started","thread_id":thread_id}



def _idle_agent(thread_id: str) -> CompiledStateGraph:
    """执行中的会话不接收恢复操作，也不返回可能尚未稳定的中断快照。"""
    agent = getattr(app.state, "agent", None)
    if agent is None:
        raise HTTPException(status_code=503, detail="智能体尚未启动或服务正在关闭")
    task = active_tasks.get(thread_id)
    if task is not None and not task.done():
        raise HTTPException(status_code=409, detail="当前会话仍在执行，请稍后重试")
    return agent


async def _owned_snapshot(agent, thread_id: str, project_id: str | None):
    """本地单用户模式：身份来自服务端配置；此处不提供登录或审核人鉴权。"""
    context = WorkingMemoryContext(
        user_id=os.getenv("MEMORY_USER_ID") or "local-user",
        project_id=project_id if project_id is not None else os.getenv("MEMORY_PROJECT_ID") or "deepsearch",
        thread_id=thread_id,
        initial_goal="读取已有会话",
    )
    snapshot = await agent.aget_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="会话不存在")
    try:
        assert_checkpoint_scope(snapshot.values, context)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return snapshot, context


async def _resume_with_lock(agent, context, request: ResumeRequest) -> None:
    """登记任务后重新校验；锁覆盖校验和整段执行，防止重复恢复。"""
    async with _thread_lock(context.thread_id):
        await resume_deep_agent(
            agent=agent,
            context=context,
            checkpoint_id=request.checkpoint_id,
            interrupt_id=request.interrupt_id,
            value=request.value,
        )


@app.get("/api/task/{thread_id}/state")
async def read_task_state(
    thread_id: str,
    project_id: str | None = Query(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
):
    """返回本地单用户工作区快照；待审操作仍由鉴权后的中断接口读取。"""
    try:
        thread_id = validate_thread_id(thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _idle_agent(thread_id)
    async with _thread_lock(thread_id):
        agent = _idle_agent(thread_id)
        snapshot, _ = await _owned_snapshot(agent, thread_id, project_id)
        values = snapshot.values
        memory = values.get("working_memory", {})
        visible_memory = {
            key: memory.get(key, [] if key in {"constraints", "open_questions", "evidence_refs"} else "")
            for key in ("goal", "summary", "constraints", "open_questions", "evidence_refs")
        }
        # 只读最近一条用户消息之后的最终回答，避免把上一轮答案当成本轮结果。
        answer = None
        for message in reversed(values.get("messages", [])):
            if isinstance(message, HumanMessage):
                break
            if isinstance(message, AIMessage) and not message.tool_calls and message.text:
                answer = message.text
                break
        files = values.get("files", {})
        note = files.get("/progress.md") if isinstance(files, dict) else None
        content = note.get("content") if isinstance(note, dict) else None
        if isinstance(content, list) and all(isinstance(line, str) for line in content):
            content = "\n".join(content)
        progress_note = content if isinstance(content, str) else None
        session_path = output_dir / f"session_{thread_id}"
        return {
            "thread_id": thread_id,
            "status": "review" if snapshot.interrupts else "completed" if answer else "idle",
            "checkpoint_id": snapshot.config.get("configurable", {}).get("checkpoint_id"),
            "working_memory": visible_memory,
            "progress_note": progress_note,
            "todos": [
                {"content": item["content"], "status": item["status"]}
                for item in values.get("todos", [])
                if isinstance(item, dict) and isinstance(item.get("content"), str)
                and isinstance(item.get("status"), str)
            ],
            "answer": None if snapshot.interrupts else answer,
            "session_path": str(session_path) if session_path.is_dir() else None,
        }


@app.get("/api/task/{thread_id}/interrupts", dependencies=[Depends(_require_reviewer)])
async def read_interrupts(
    thread_id: str,
    project_id: str | None = Query(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
):
    """查询持久化的待处理中断；前端重连后可重新取得检查点版本。"""
    try:
        thread_id = validate_thread_id(thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _idle_agent(thread_id)
    async with _thread_lock(thread_id):
        agent = _idle_agent(thread_id)
        snapshot, context = await _owned_snapshot(agent, thread_id, project_id)
        # 两次读取都在同一把锁内，保证版本与中断列表来自同一稳定状态。
        pending = await get_pending_interrupts(agent=agent, context=context)
        return {
            "thread_id": thread_id,
            "checkpoint_id": snapshot.config.get("configurable", {}).get("checkpoint_id"),
            "interrupts": pending,
        }


@app.post("/api/task/{thread_id}/resume", dependencies=[Depends(_require_reviewer)])
async def resume_task(
    thread_id: str,
    request: ResumeRequest,
    project_id: str | None = Query(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
):
    """校验后登记后台恢复任务，执行进度仍通过现有监控事件返回。"""
    try:
        thread_id = validate_thread_id(thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _idle_agent(thread_id)
    async with _thread_lock(thread_id):
        agent = _idle_agent(thread_id)
        _, context = await _owned_snapshot(agent, thread_id, project_id)
        try:
            await prepare_resume_command(
                agent=agent,
                context=context,
                checkpoint_id=request.checkpoint_id,
                interrupt_id=request.interrupt_id,
                value=request.value,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        task = asyncio.create_task(_resume_with_lock(agent, context, request))
        running_tasks.add(task)
        active_tasks[thread_id] = task
        task.add_done_callback(lambda finished_task: _forget_task(thread_id, finished_task))
        return {"status": "resuming", "thread_id": thread_id}

@app.post("/api/task/{thread_id}/cancel")
async def cancel_task(thread_id: str):
    """
    取消指定 thread_id 对应的后台 Agent 任务。

    注意：取消会向 asyncio.Task 注入 CancelledError。若底层第三方工具正在执行不可中断
    的同步阻塞调用，任务可能需要等该调用返回后才会真正结束。
    """

    task = active_tasks.get(thread_id)
    if not task or task.done():
        active_tasks.pop(thread_id,None)
        raise HTTPException(status_code=404, detail="任务不存在或已结束")
    # 先发出取消信号，再短暂等待协程响应；若底层阻塞中，则返回 cancelling 给前端继续展示状态
    task.cancel()
    try:
        await asyncio.wait_for(task,timeout=1.0)
    except asyncio.CancelledError:
        _forget_task(thread_id, task)
        return {"status": "cancelled", "thread_id": thread_id}
    except asyncio.TimeoutError:
        return {"status": "cancelling", "thread_id": thread_id}
    except Exception as e:
        _forget_task(thread_id, task)
        return {"status": "cancelled", "thread_id": thread_id, "message": str(e)}

    _forget_task(thread_id, task)
    return {"status": "cancelled", "thread_id": thread_id}


@app.post("/api/upload")
async def upload_files(files:List[UploadFile]=File(...),thread_id: str = Form(...)):
    """
    文件上传接口 (File Upload)。

    目标：
    1. 接收用户上传的一个或多个文件。
    2. 保存到 `updated/session_{thread_id}` 目录。
    3. 供 Agent 在后续任务中读取和分析。

    Args:
        files (List[UploadFile]): 文件对象列表。
        thread_id (str): 关联的任务会话 ID。
    """

    try:
        thread_id = validate_thread_id(thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # 上传文件先按会话隔离保存，避免不同任务读取到彼此的附件
    target_dir = updated_dir / f"session_{thread_id}"
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []

    for file in files:
        try:
            safe_name = sanitize_upload_name(file.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        target = (target_dir / safe_name).resolve()
        if not target.is_relative_to(target_dir.resolve()):
            raise HTTPException(status_code=400, detail="非法路径")

        total = 0
        try:
            async with aiofiles.open(target, "wb") as buffer:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="文件过大")
                    await buffer.write(chunk)
        except HTTPException:
            target.unlink(missing_ok=True)
            raise
        saved_files.append(safe_name)

    return {"status": "uploaded", "files": saved_files}

@app.get("/api/download")
async def download_file(path:str):
    """
    文件下载接口 (File Download)。

    目标：
    1. 根据绝对路径下载文件。
    2. 严格的安全检查，防止越权访问。

    Args:
        path (str): 文件的绝对路径 (通常从 list_files 接口获取)。
    """

    try:
        # resolve 后再做 is_relative_to，防止 `../` 之类的路径穿越到 output 之外
        abs_path = Path(path).resolve()
        output_abs = output_dir.resolve()

        if not abs_path.is_relative_to(output_abs):
            return {"error":"拒绝访问：只能下载输出目录下的文件"}
    except Exception:
        return {"error":"无效的路径参数"}

    if not abs_path.exists():
        return {"error": "文件不存在"}

    # FileResponse 会以流式响应返回文件内容，并让浏览器使用原文件名下载
    return FileResponse(abs_path, filename=abs_path.name)


@app.get("/api/files")
async def list_files(path:str):
    """
    文件列表查询接口 (File Explorer)。

    目标：
    1. 列出指定目录下的所有生成文件。
    2. 提供文件元数据（大小、修改时间、下载所需路径）。
    3. 严格的安全检查，防止路径遍历攻击。

    Args:
        path (str): 目标目录的绝对路径 (必须在 output 目录下)。
    """
    print(f"[DEBUG] 请求文件列表: {path}")

    try:
        # 和下载接口保持同一条安全边界：前端只能查看 output 目录内部内容
        abs_path = Path(path).resolve()
        output_abs = output_dir.resolve()

        if not abs_path.is_relative_to(output_abs):
            print(f"[ERROR] 拒绝访问: {abs_path} 不在 {output_abs} 目录下")
            return {"error": "拒绝访问: 只能访问输出目录下的文件"}
    except Exception as e:
        print(f"[ERROR] 路径解析失败: {e}")
        return {"error": f"路径无效: {e}"}

    if not abs_path.exists():
        return {"error":"目录不存在"}

    files =[]
    try:
        #递归返回文件元数据
        for file_path in abs_path.rglob("*"):
            if file_path.is_file():
                stat = file_path.stat()
                files.append(
                    {
                        "name":file_path.name,
                        "type":"file",
                        "path":str(file_path),
                        "size":stat.st_size,
                        "mtime":stat.st_mtime
                    }
                )

    except Exception as e:
        print(f"[ERROR] 遍历文件失败: {e}")
        return {"error": str(e)}

    #最新生成的文件排在前面
    files.sort(key=lambda x : x.get("mtime",0),reverse=True)
    print(f"[DEBUG] 找到 {len(files)} 个文件")
    return {"files":files}


@app.websocket("/ws/{thread_id}")
async def websocket_endpoint(websocket: WebSocket, thread_id: str):
    """
    WebSocket 实时通讯核心接口 (Real-time Communication)。

    连接建立后，ConnectionManager 会用 thread_id 保存 WebSocket。monitor 后续
    发送事件时只需要按 thread_id 查找连接，就能把进度推给对应页面。循环中的
    receive_text 用于接收前端心跳，避免连接空闲断开。
    """
    print(f"会话向我们发起了请求，要求建立连接：{thread_id} 对应：{websocket}")

    # 连接建立后立即按 thread_id 注册，monitor 后续才能把事件定向推给当前页面
    await manager.connect(websocket, thread_id)

    try:
        while True:
            # 前端通常发送 ping 心跳；服务端回复 pong，顺便维持连接活跃
            data = await websocket.receive_text()
            await websocket.send_json(
                {"type": "pong", "message": f"服务端已收到: {data}"}
            )

    except WebSocketDisconnect:
        # 只移除当前 WebSocket 实例，避免旧连接断开时误删同 thread_id 的新连接
        manager.disconnect(websocket, thread_id)
        print(f"[WebSocket] 客户端已断开: {thread_id}")

    except Exception as e:
        print(f"[WebSocket] 连接异常: {e}")
        manager.disconnect(websocket, thread_id)


if __name__ == "__main__":
    uvicorn.run("app.api.server:app", host="0.0.0.0", port=8000, reload=True)
