"""注册持久化状态，以及由服务侧提供的单次运行上下文。"""

from typing import Annotated, Any, NotRequired

from langchain.agents import AgentState
from langchain.agents.middleware.types import OmitFromInput
from pydantic import BaseModel, ConfigDict, Field

from app.memory.working_memory import WorkingMemory


class WorkingMemoryContext(BaseModel):
    """身份来自服务端，项目是当前选择；不从模型生成的参数中读取身份。"""

    model_config = ConfigDict(frozen=True, extra='forbid', str_strip_whitespace=True)
    user_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    thread_id: str = Field(min_length=1)
    initial_goal: str = Field(min_length=1)


class WorkingMemoryState(AgentState):
    """新增一个检查点字段，不替换原有 messages、todos 和文件状态。"""

    # 普通输入只能传消息，不能直接塞入 working_memory 覆盖已保存的归属。
    working_memory: NotRequired[Annotated[dict[str, Any], OmitFromInput]]


def assert_memory_scope(memory: WorkingMemory, context: WorkingMemoryContext) -> None:
    """阻止同一检查点被用于另一个用户、项目或会话；不是登录鉴权实现。"""
    if (memory.user_id, memory.project_id, memory.thread_id) != (
        context.user_id, context.project_id, context.thread_id,
    ):
        raise ValueError('工作记忆归属与当前会话不一致，请使用对应项目的会话 ID')


def assert_checkpoint_scope(values: dict, context: WorkingMemoryContext) -> None:
    """在提交新消息前检查，避免错误项目的消息先被写入旧会话。

    旧版检查点没有归属信息，不能静默认领；保留原数据，要求新建会话。
    """
    raw = values.get('working_memory')
    if raw is not None:
        assert_memory_scope(WorkingMemory.model_validate(raw), context)
    elif values:
        raise ValueError('旧会话尚未绑定工作记忆归属，请新建会话；原检查点不会删除')
