"""验证写入决策的优先级、记录归属和理由完整性，不调用模型。"""

import pytest

from app.memory.decision import MemoryComparison, MemoryWriteDecision, decide_memory_action
from app.memory.models import MemoryItem


@pytest.mark.parametrize(("relations", "action", "indices"), [
    ([], "add", []),
    (["unrelated", "complementary"], "add", []),
    (["duplicate", "complementary", "duplicate"], "skip", [0, 2]),
    (["duplicate", "conflict", "uncertain", "complementary"], "review", [1, 2]),
    (["uncertain", "duplicate", "conflict"], "review", [0, 2]),
    (["conflict", "conflict"], "review", [0, 1]),
])
def test_action_matches_related_records_and_preserves_inputs(relations, action, indices):
    comparisons = [
        (MemoryItem(memory_id=f"memory-{index}", user_id="demo", kind="fact",
                    content=f"候选 {index}", source_thread_id="source"),
         MemoryComparison(relation=relation, reason=f"判断依据 {index}"))
        for index, relation in enumerate(relations)
    ]
    before = [(memory.model_dump(), result.model_dump()) for memory, result in comparisons]
    decision = decide_memory_action(comparisons)
    assert isinstance(decision, MemoryWriteDecision)
    assert decision.action == action
    assert decision.related_memory_ids == [f"memory-{index}" for index in indices]
    assert decision.reason.strip()
    if action == "review":
        for index in indices:
            assert f"memory-{index}" in decision.reason
            assert f"判断依据 {index}" in decision.reason
    assert before == [(memory.model_dump(), result.model_dump()) for memory, result in comparisons]
