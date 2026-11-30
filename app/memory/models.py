from datetime import datetime,timezone
from uuid import uuid4
from typing import Literal
from pydantic import BaseModel,Field,ConfigDict

class MemoryItem(BaseModel):
    model_config = ConfigDict(
    extra="forbid",
    str_strip_whitespace=True,
)

    updated_at: datetime | None = None

    updated_from_thread_id: str | None = Field(
        default=None,
        min_length=1,
        )

    memory_id : str = Field(default_factory=lambda:uuid4().hex)
    user_id : str = Field(min_length=1)
    project_id : str|None = Field(default=None,min_length=1)
    kind :  Literal["preference", "fact", "decision"]
    content:str = Field(min_length=1)
    source_thread_id:str =Field(min_length=1)
    created_at:datetime = Field(
        default_factory=lambda:
        datetime.now(timezone.utc)
    )
