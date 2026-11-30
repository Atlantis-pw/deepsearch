from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from app.memory.state import WorkingMemoryContext, WorkingMemoryState,assert_memory_scope
from app.memory.updates import apply_working_memory_update
from app.memory.working_memory import WorkingMemory


@tool
def update_working_memory(
    updates: dict[str, object],
    runtime: ToolRuntime[WorkingMemoryContext, WorkingMemoryState],
) -> Command | ToolMessage:
    """更新当前任务的摘要、约束、待解决问题和证据引用。"""
    # 在这里实现


    data = runtime.state["working_memory"] #字典
    data = WorkingMemory.model_validate(data)

    assert_memory_scope(data,runtime.context)##补充的归属校验


    try:
        new_data = apply_working_memory_update(current=data, updates=updates)

    except ValueError as e:
        return ToolMessage(
            content=(
                "当前需要update的字段非法，只能更新"
                "['summary','constraints','open_questions','evidence_refs']。"
                f"错误详情：{e}"
            ),
            tool_call_id=runtime.tool_call_id,  # 如果框架要求
            status = "error"
        )


    return Command(
        update={
            "working_memory":new_data.model_dump(mode='json'),
            "messages":[
                ToolMessage(
                    content="当前任务工作记忆已更新。",
                    tool_call_id=runtime.tool_call_id,
                )
            ]
        }
    )
