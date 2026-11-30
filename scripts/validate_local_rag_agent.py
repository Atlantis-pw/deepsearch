"""运行一次真实的知识库 Agent 工具调用与带引用问答。

需先启动已有 Redis。在项目根目录运行：
.venv/bin/python scripts/validate_local_rag_agent.py
"""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage

from app.agent.llm import model
from app.agent.subagents.knowledge_base_agent import knowledge_base_agent


async def main():
    # 使用主 Agent 实际注册的子智能体配置，隔离网络和 SQL 工具，聚焦检索链路。
    agent = create_agent(model=model, tools=knowledge_base_agent['tools'],
                         system_prompt=knowledge_base_agent['system_prompt'])
    question = '请仅查询本地知识库，简要解释“悟以往之不谏，知来者之可追”的意思，给出证据引用及来源。'
    state = await agent.ainvoke({'messages': [{'role': 'user', 'content': question}]},
                               config={'recursion_limit': 12})
    messages = state['messages']
    tool_calls = [call for message in messages if isinstance(message, AIMessage)
                  for call in message.tool_calls if call['name'] == 'search_knowledge']
    if not tool_calls:
        raise RuntimeError('模型没有调用 search_knowledge，不能判定接入成功')
    outputs = [json.loads(message.content) for message in messages
               if isinstance(message, ToolMessage) and message.name == 'search_knowledge']
    if not outputs or any(output['status'] != 'ok' for output in outputs):
        raise RuntimeError('真实知识检索没有成功返回证据')
    final = messages[-1].content
    if not isinstance(final, str):
        raise RuntimeError('最终回答不是文本')
    citations = set(re.findall(r'\[KB:[^\]\s]+\]', final))
    available = {row['citation'] for output in outputs for row in output['evidence']}
    if not citations or not citations <= available:
        raise RuntimeError('最终回答未引用真实证据，或者包含不存在的引用')
    source_files = {row['source_file'] for output in outputs for row in output['evidence']
                    if row['citation'] in citations}
    if not any(source in final for source in source_files):
        raise RuntimeError('最终回答缺少已引用证据的来源说明')
    report = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': '使用实际知识库子智能体配置的真实问答；未验证主智能体的多助手路由',
        'question': question, 'tool_calls': tool_calls,
        'evidence': outputs, 'answer': final,
        'checks': {'模型真实调用本地工具': True, '检索成功': True,
                   '引用均来自工具证据': True, '保留来源': True},
        'limitation': '自动检查确认工具调用和引用存在性，不能证明回答每个陈述都被证据支持。',
    }
    output = PROJECT / 'evals/results/local_rag_agent_validation.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(final)
    print(f'验证通过，报告：{output}')


if __name__ == '__main__':
    asyncio.run(main())
