
from pydantic import BaseModel, ConfigDict, Field


class WorkingMemory(BaseModel):

    # 拒绝未声明的字段；字符串先去掉首尾空白，再执行最小长度校验。
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    user_id : str = Field(min_length= 1)
    project_id : str = Field(min_length= 1)
    thread_id : str = Field(min_length= 1)

    goal : str = Field(min_length= 1)
    summary : str = Field(default="")

    constraints:list[str] = Field(default_factory=list)
    open_questions:list[str] = Field(default_factory=list)
    evidence_refs:list[str] = Field(default_factory=list)
