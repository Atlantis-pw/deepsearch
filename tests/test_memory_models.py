"""当前长期记忆模型的字段约束与序列化验证。"""

import pytest
from pydantic import ValidationError

from app.memory.models import MemoryItem


def sample(**overrides):
    fields = dict(user_id="demo", kind="preference", content="默认用中文回答",
                  source_thread_id="conversation-a")
    fields.update(overrides)
    return MemoryItem(**fields)


def test_defaults_and_json_roundtrip_preserve_source_and_identity():
    first = sample()
    second = sample()
    assert first.memory_id != second.memory_id
    assert first.created_at.utcoffset().total_seconds() == 0
    assert MemoryItem.model_validate_json(first.model_dump_json()) == first
    assert first.source_thread_id == "conversation-a"
    assert first.project_id is None


@pytest.mark.parametrize("fields", [
    {"user_id": " "}, {"content": " "}, {"kind": "unknown"},
    {"source_thread_id": " "}, {"project_id": " "},
    {"source_refs": (" ",)}, {"unexpected": "不允许的字段"},
    {"schema_version": 2},
])
def test_invalid_records_are_rejected(fields):
    with pytest.raises(ValidationError):
        sample(**fields)


def test_project_scope_and_whitespace_normalization():
    item = sample(project_id=" deepsearch ", content=" 中文注释 ")
    assert item.project_id == "deepsearch"
    assert item.content == "中文注释"


def test_kind_is_required():
    with pytest.raises(ValidationError):
        MemoryItem(user_id="demo", content="中文回答", source_thread_id="conversation-a")
