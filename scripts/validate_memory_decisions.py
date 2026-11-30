"""用五组人工编写样例验证真实 LLM 的记忆比较和写入决策，不连接数据库。"""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from app.agent.llm import memory_judge_model as model
from app.memory.decision import compare_memories, decide_memory_action
from app.memory.models import MemoryItem


CASES = [
    {
        "id": "duplicate", "kind": "preference", "action": "skip",
        "existing": "用户希望代码注释使用中文。",
        "incoming": "编写代码时，注释应采用中文。",
    },
    {
        "id": "complementary", "kind": "preference", "action": "add",
        "existing": "讲解代码时先解释组件职责。",
        "incoming": "讲解代码时先解释组件职责，再给出使用示例。",
    },
    {
        "id": "conflict", "kind": "preference", "action": "review",
        "existing": "本项目所有 Python 文件的注释必须只使用中文，不使用英文。",
        "incoming": "本项目所有 Python 文件的注释必须只使用英文，不使用中文。",
    },
    {
        "id": "unrelated", "kind": "fact", "action": "add",
        "existing": "用户居住在上海。",
        "incoming": "用户在周末参加游泳活动。",
    },
    {
        "id": "uncertain", "kind": "preference", "action": "review",
        "existing": "用户希望默认使用中文回答。",
        "incoming": "用户说以后改成之前另一种语言设置，但未明确指哪种语言，也未明确原偏好是否被替代。",
    },
]


async def main():
    records = []
    for case in CASES:
        existing = MemoryItem(memory_id="existing-" + case["id"], user_id="validation-user",
            project_id="validation-project", kind=case["kind"], content=case["existing"],
            source_thread_id="previous-thread")
        incoming = MemoryItem(user_id="validation-user", project_id="validation-project",
            kind=case["kind"], content=case["incoming"], source_thread_id="current-thread")
        started = perf_counter()
        record = {"case_id": case["id"], "kind": case["kind"], "existing": existing.content,
                  "incoming": incoming.content, "expected_relation": case["id"],
                  "expected_action": case["action"]}
        try:
            # 每组最多等待一分钟；不自动改写提示词或反复调用直到命中答案。
            comparison = await asyncio.wait_for(compare_memories(model, existing, incoming), timeout=60)
            decision = decide_memory_action([(existing, comparison)])
            expected_ids = [] if case["action"] == "add" else [existing.memory_id]
            passed = (comparison.relation == case["id"] and decision.action == case["action"]
                      and decision.related_memory_ids == expected_ids)
            record.update(comparison=comparison.model_dump(mode="json"),
                          decision=decision.model_dump(mode="json"), passed=passed)
            print(f"{case['id']}: 预期 {case['id']}/{case['action']}，实际 {comparison.relation}/{decision.action}，"
                  + ("通过" if passed else "需要检查"), flush=True)
        except Exception as exc:
            # 验收脚本记录失败并继续收集结果，不输出凭据、连接串或完整服务响应。
            record.update(passed=False, error_type=type(exc).__name__,
                          status_code=getattr(exc, "status_code", None))
            print(f"{case['id']}: 调用失败 {type(exc).__name__}", flush=True)
        record["elapsed_seconds"] = round(perf_counter() - started, 3)
        records.append(record)

    report = {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "model": getattr(model, "model_name", None),
        "case_source": "人工编写的五组连通性样例，不是正式评测集",
        "database_used": False, "memory_written": False,
        "total": len(records), "passed": sum(record["passed"] for record in records),
        "cases": records,
    }
    path = PROJECT / "evals/results/memory_decision_validation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"结果：{report['passed']}/{report['total']}，报告：{path}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
