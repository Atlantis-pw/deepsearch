"""
RAGFlow 知识库工具模块

封装两个给 RAGFlow 子智能体使用的 LangChain 工具：
get_assistant_list 用于发现可用聊天助手及其绑定知识库，
create_ask_delete 用于创建临时会话、发起一次问题查询，并在查询后删除会话。
"""

import json

from langchain_core.tools import tool
from ragflow_sdk import RAGFlow

from app.api.monitor import monitor
from app.ragflow.rag_config import _load_ragflow_env

api_key,base_url = _load_ragflow_env()
ragflow_client = RAGFlow(api_key=api_key,base_url=base_url)

@tool
def get_assistant_list()->str:
    """
    查询 RAGFlow 中有哪些聊天助手，以及每个助手关联了哪些知识库

    作用：让模型先了解“哪个助手能回答哪类内部文档问题”，再决定后续要向哪个助手提问。
    调用 create_ask_delete 之前，应先调用本工具确认助手名称。
    :return: 有助手时返回助手名称、功能介绍、关联知识库；无助手或异常时返回中文提示
    """
    monitor.report_tool(
        tool_name="ragflow聊天助手查询工具:get_assistant_list()",
    )

    try:
        chat_list = ragflow_client.list_chats()
        if not chat_list:
            return "没有任何可用助手"

        #把每个助手的名称、描述和绑定知识库拼成模型容易阅读的路由信息
        count_chat_info = ""
        for chat in chat_list:
            dataset_names = getattr(chat,"kb_names",[]) or []
            description = getattr(chat, "description", "") or ""

            count_chat_info+=f"助手名称：{chat.name};功能介绍:{description};关联的知识库:{','.join(dataset_names)}\n"
        return count_chat_info

    except Exception as e:
        return f"查询助手信息异常，无可用助手,异常信息:{str(e)}"




@tool
def create_ask_delete(chat_name: str, question: str) -> str:
    """
    向某个 RAGFlow 聊天助手创建临时会话并完成一次提问

    注意：调用此工具之前，必须先调用 get_assistant_list，明确可用助手名称和助手能力边界。
    :param chat_name: 助手名称，必须来自 get_assistant_list 返回结果
    :param question: 本次提问的问题
    :return: RAGFlow 返回的回答文本；异常时返回中文错误提示
    """
    monitor.report_tool(
        tool_name="ragflow提问助手工具：create_ask_delete",
        args={"chat_name":chat_name,"question":question}
    )

    use_chat = None
    session = None
    try:
        chats = ragflow_client.list_chats(name=chat_name)
        if not chats:
            return f"未找到名称为【{chat_name}】的助手，请先调用 get_assistant_list 核对正确的助手名称"
        use_chat = chats[0]

        #每次工具调用只创建一个临时会话；真正提问还需要在chat 下创建Session
        session = use_chat.create_session(name="temp_session_ask")

        response = ragflow_client.post(
            f"/chats/{use_chat.id}/completions",
            {
                "messages":[{"role":"user","content":question}],
                "stream":True,
                "session_id":session.id
            },
            stream= True
        )

        result = ""
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            line = line.removeprefix("data:").strip()
            if line == "[DONE]":
                break

            # 单行不是合法 JSON（心跳行、event: 行等）时跳过，不能让整次提问失败
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            chunk_data = data.get("data")
            if not isinstance(chunk_data,dict):
                continue

            answer = chunk_data.get("answer")
            if answer:
                # 部分流式片段会返回“截至当前的完整答案”，部分会返回增量内容
                # 这里兼容两种情况，尽量避免重复拼接
                if answer.startswith(result):
                    result = answer
                elif not result.startswith(answer):
                    result += answer

        return result
    except Exception as e:
        return f"提问失败，错误原因：{str(e)}"
    finally:
        #临时会话只用于本次工具调用，无论成功失败都要删除，避免 RAGFlow 页面堆积无用会话
        if session is not None:
            try:
                use_chat.delete_sessions(ids=[session.id])
            except Exception as cleanup_error:
                print(f"[RAGFlow] 删除临时会话失败: {cleanup_error}")


if __name__ == "__main__":
    # 本地调试入口：直接运行本文件可验证 RAGFlow API Key、服务地址和助手名称是否可用
    # print(get_assistant_list.invoke({}))
    print(
        create_ask_delete.invoke(
            {
                "chat_name": "test",
                "question": "如果我是一个电商平台运营负责人，应该怎样制定 2026 年 AI 应用路线图？",
            }
        )
    )
