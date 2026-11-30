import asyncio
import os
import shutil
from pathlib import Path


from langgraph.graph.state import CompiledStateGraph

from langgraph.types import Interrupt,StateSnapshot,Command

from app.api.context import(
    reset_session_context,
    set_session_context,
    set_thread_context
)

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from app.api.monitor import monitor
from app.memory.state import WorkingMemoryContext, assert_checkpoint_scope
from app.memory.working_memory import WorkingMemory


# 当前文件位于 app/agent/main_agent.py，parents[1] 即 app 目录
project_root_path = Path(__file__).parents[1].resolve()



class ApproveDecision(BaseModel):
    """批准当前待审操作，不能附带替换参数。"""

    model_config = ConfigDict(extra="forbid")

    type: Literal["approve"]


class RejectDecision(BaseModel):
    """拒绝当前待审操作；本项目要求填写原因。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    type: Literal["reject"]
    message: str = Field(min_length=1)


ReviewDecision = Annotated[
    ApproveDecision | RejectDecision,
    Field(discriminator="type"),
]


class ApprovalResponse(BaseModel):
    """针对一批待审操作，按原顺序提供决定。"""

    model_config = ConfigDict(extra="forbid")
    decisions: list[ReviewDecision] = Field(min_length=1)


def validate_approval_response(
        *,
        pending:Interrupt,
        value:JsonValue,
)->dict:
    """校验人工决定与待审操作逐项对应，返回规范化回复。"""
    request = pending.value
    if not isinstance(request,dict):
        raise ValueError("审批需求必须是字典")

    actions = request.get('action_requests')
    configs = request.get('review_configs')
    if not isinstance(actions, list) or not actions:
        raise ValueError("待审批操作必须是非空列表")

    if not isinstance(configs, list) or not configs:
        raise ValueError("审批配置必须是非空列表")

    if len(actions) != len(configs):
        raise ValueError("待审批操作与审批配置数量不一致")

    response = ApprovalResponse.model_validate(value)
    if len(response.decisions)!=len(actions):
        raise ValueError("当前审批和操作不一致")

    for action,config,decision in zip(actions,configs,response.decisions,strict=True):
        if action["name"] != config["action_name"]:
            raise ValueError("工具名称与审批配置不一致")

        if decision.type not in config["allowed_decisions"]:
            raise ValueError("该操作不允许此审批决定")
    return response.model_dump()


async def run_deep_agent(
    task_query: str,
    session_id: str,
    *,
    agent: CompiledStateGraph,
    project_id: str | None = None,
) -> None:

    """
    异步流式执行主智能体

    API 层会为每次任务传入用户问题和 session_id。本函数负责准备会话目录、
    复制上传文件、写入 ContextVar，并在流式执行过程中把关键事件上报给前端。
    :param agent: 服务启动时创建的智能体，其检查点连接必须保持打开
    :param task_query: 前端提交的原始任务问题
    :param session_id: 当前任务 ID，同时用于 thread_id、输出目录和 WebSocket 定向推送
    :param project_id: 当前选择的项目；未指定时使用服务端默认项目
    """


    config = {"configurable": {"thread_id": session_id}}
    try:
        context = WorkingMemoryContext(
            user_id=os.getenv('MEMORY_USER_ID') or 'local-user',
            project_id=project_id if project_id is not None else os.getenv('MEMORY_PROJECT_ID') or 'deepsearch',
            thread_id=session_id, initial_goal=task_query,
        )
        previous = await agent.aget_state(config)
        assert_checkpoint_scope(previous.values, context)
        # 待处理中断必须通过恢复入口处理，避免新消息绕开人工确认。
        if previous.interrupts:
            raise ValueError("当前会话正在等待人工处理，请先处理待办中断")
    except ValueError as exc:
        monitor._emit('error', str(exc))
        return

    print(f"[MainAgent]开始执行会话,session_id={session_id}")

    session_dir = project_root_path / "output" / f"session_{session_id}"
    session_dir.mkdir(parents=True, exist_ok=True)

    # 前端和工具使用绝对路径；提示词里只给模型相对路径，降低模型误用系统绝对路径的概率
    session_dir_str = str(session_dir).replace("\\", "/")
    relative_session_dir_str = str(session_dir.relative_to(project_root_path)).replace(
        "\\", "/"
    )

    # 上传文件先落在 updated/session_{session_id}，执行前复制到本次 output 工作目录
    # 这样读文件工具和生成文件工具都只需要围绕同一个 session_dir 工作
    updated_dir_path = project_root_path / "updated" / f"session_{session_id}"
    updated_info_prompt = ""
    if updated_dir_path.exists():
        files = [f.name for f in updated_dir_path.iterdir() if f.is_file()]

        if files:
            for filename in files:
                # copy2 会保留上传文件的修改时间、权限等元数据，便于后续排查文件来源
                shutil.copy2(updated_dir_path / filename, session_dir / filename)

            #把上传文件列表注入用户消息，提醒模型先调用 read_file_content 获取附件内容
            updated_info_prompt=(
              "\n    [已上传文件] 已加载到工作目录:\n"
                + "\n".join([f"    - {f}" for f in files])
                + "\n    请优先使用工具（read_file_content）读取并参考这些文件。"
            )

    #ContextVar 让深层工具无需显式传参
    session_dir_token = set_session_context(session_dir_str)
    session_id_token  = set_thread_context(session_id)

    #前端拿到工作目录之后，展示本次任务生成的Markdown/pdf
    monitor.report_session_dir(session_dir_str)

    # 检查点按 thread_id 找回已有状态；新建 thread_id 则开始独立会话
    # config 已在提交消息前用于检查归属，继续执行时复用相同的 thread_id。

    # 工作环境指令是运行时动态补充的，约束模型只在当前会话目录读写文件
    path_instruction = f"""
    【工作环境指令】
    工作目录: {relative_session_dir_str}
    {updated_info_prompt}

    规则：
    1. 新生成文件必须保存到工作目录：'{relative_session_dir_str}/filename'
    2. 读取已上传的文件时，请直接将文件名（例如：'开篇.txt'）作为 filename 参数传入（read_file_content）读取工具，不要带上任何目录前缀。
    3. 使用相对路径，禁止使用绝对路径
    4. 若存在上传文件，请先分析内容
    """

    try:
        await _stream_agent_events(
            agent=agent,
            graph_input={"messages": [{"role": "user", "content": task_query + path_instruction}]},
            config=config,
            context=context,
        )

    except asyncio.CancelledError:
        monitor.report_task_cancelled()
        raise

    except Exception as e:
        # 异步执行异常也走 monitor，保证前端能收到明确错误事件
        monitor._emit("error", f"执行主智能发生异常信息：{str(e)}")
    finally:
        # 任务结束后恢复 ContextVar，避免后续请求复用到本次会话目录或 thread_id
        reset_session_context(session_dir_token, session_id_token)

async def get_pending_interrupts(
        *,
        agent:CompiledStateGraph,
        context:WorkingMemoryContext,
)->list[dict]:
    config = {"configurable": {"thread_id": context.thread_id}}
    state = await agent.aget_state(config=config)

    assert_checkpoint_scope(values=state.values,context=context) #检查快照归属

    return [
        {"id": item.id, "value": item.value}
        for item in state.interrupts
    ]


def validate_resume_target(
        *,
        snapshot:StateSnapshot,
        context:WorkingMemoryContext,
        checkpoint_id:str,
        interrupt_id:str,
)->Interrupt:
    '''校验归属、检查点版本和中断标识，返回待恢复的中断'''

    assert_checkpoint_scope(values=snapshot.values,context=context)



    '''
    snapshot.config = {
        "configurable": {
            "thread_id": "会话ID",
            "checkpoint_ns": "",
            "checkpoint_id": "检查点ID",
        }
    }
    '''

    current_checkpoint_id = (
        snapshot.config.get("configurable", {}).get("checkpoint_id")
    )

    if current_checkpoint_id is None:
        raise ValueError("当前会话没有可恢复的检查点")

    if current_checkpoint_id != checkpoint_id:
        raise ValueError("检查点已变化，请刷新待处理中断")


    for interu in snapshot.interrupts:
        if interu.id == interrupt_id:
            return interu

    raise ValueError("指定中断不存在或已处理")


async def prepare_resume_command(
        *,
        agent:CompiledStateGraph,
        context:WorkingMemoryContext,
        checkpoint_id:str,
        interrupt_id:str,
        value:JsonValue
)->Command:
    """读取最新快照，校验恢复目标，并构造恢复指令。"""

    state = await agent.aget_state(config={"configurable":{"thread_id":context.thread_id}})

    resume_inter = validate_resume_target(
        snapshot=state,
        context=context,
        checkpoint_id=checkpoint_id,
        interrupt_id=interrupt_id
    )


    pending_value = resume_inter.value
    if isinstance(pending_value,dict) and ('action_requests' in pending_value or 'review_configs' in pending_value):
        value = validate_approval_response(
            pending=resume_inter,
            value=value
        )

    return Command(
        resume={resume_inter.id:value}
    )



async def _stream_agent_events(
    *,
    agent: CompiledStateGraph,
    graph_input: dict | Command,
    config: dict,
    context: WorkingMemoryContext,
) -> None:
    """新任务与恢复任务共用事件转换；流结束后再读取稳定的检查点版本。"""
    pending = []
    async for chunk in agent.astream(graph_input, config=config, context=context):
        for node_name, state in chunk.items():
            if node_name == "__interrupt__":
                pending = [{"id": item.id, "value": item.value} for item in state]
                continue
            if not isinstance(state, dict) or "messages" not in state:
                continue
            messages = state["messages"]
            if node_name != "model" or not isinstance(messages, list) or not messages:
                continue
            last_msg = messages[-1]
            if getattr(last_msg, "tool_calls", None):
                for tool_call in last_msg.tool_calls:
                    if tool_call["name"] == "task":
                        monitor.report_assistant(
                            tool_call["args"]["subagent_type"],
                            {"description": tool_call["args"]["description"]},
                        )
            elif last_msg.content:
                monitor.report_task_result(last_msg.content)
    if pending:
        snapshot = await agent.aget_state(config)
        monitor._emit(
            "task_interrupted",
            "任务已暂停，等待人工处理",
            {
                "interrupts": pending,
                "checkpoint_id": snapshot.config.get("configurable", {}).get("checkpoint_id"),
            },
        )


async def resume_deep_agent(
    *,
    agent: CompiledStateGraph,
    context: WorkingMemoryContext,
    checkpoint_id: str,
    interrupt_id: str,
    value: JsonValue,
) -> None:
    """由持有会话锁的调用方恢复执行，不追加用户消息或重新复制上传文件。"""
    session_dir = project_root_path / "output" / f"session_{context.thread_id}"
    session_token = set_session_context(str(session_dir))
    thread_token = set_thread_context(context.thread_id)
    try:
        config = {"configurable": {"thread_id": context.thread_id}}
        snapshot = await agent.aget_state(config)
        assert_checkpoint_scope(snapshot.values, context)
        # 恢复时复用已保存的原始目标，不把审核回复当作新的任务目标。
        memory = WorkingMemory.model_validate(snapshot.values["working_memory"])
        context = context.model_copy(update={"initial_goal": memory.goal})
        command = await prepare_resume_command(
            agent=agent,
            context=context,
            checkpoint_id=checkpoint_id,
            interrupt_id=interrupt_id,
            value=value,
        )
        session_dir.mkdir(parents=True, exist_ok=True)
        monitor.report_session_dir(str(session_dir))
        await _stream_agent_events(
            agent=agent, graph_input=command, config=config, context=context,
        )
    except asyncio.CancelledError:
        monitor.report_task_cancelled()
        raise
    except Exception as exc:
        monitor._emit("error", f"恢复任务失败：{exc}")
    finally:
        reset_session_context(session_token, thread_token)
