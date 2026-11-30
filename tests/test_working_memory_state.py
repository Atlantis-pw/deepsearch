"""使用真实 DeepAgents 图和 SQLite 检查点，模型输出由本地测试替身提供。"""

from copy import deepcopy

from deepagents import create_deep_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import Field
import pytest

from app.memory.checkpointer import open_checkpointer
from app.memory.middleware import WorkingMemoryMiddleware
from app.memory.state import WorkingMemoryContext, assert_checkpoint_scope
from app.memory.working_memory import WorkingMemory


class RecordingModel(FakeMessagesListChatModel):
    seen: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(deepcopy(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop=stop, **kwargs)


def context(**overrides):
    values = dict(user_id='trusted-user-X8', project_id='deepsearch',
                  thread_id='working-demo-a', initial_goal='完成本地知识库集成')
    values.update(overrides)
    return WorkingMemoryContext(**values)


def build(saver):
    model = RecordingModel(responses=[AIMessage(content='收到，继续处理任务。')])
    graph = create_deep_agent(model=model, system_prompt='按当前任务工作。',
                              middleware=[WorkingMemoryMiddleware()],
                              context_schema=WorkingMemoryContext, checkpointer=saver)
    return graph, model


@pytest.mark.asyncio
async def test_initialization_restore_and_prompt_without_persistent_system_messages(tmp_path):
    path = tmp_path / 'state.sqlite'
    config = {'configurable': {'thread_id': 'working-demo-a'}}
    async with open_checkpointer(path) as saver:
        graph, model = build(saver)
        # 测试普通输入无法覆盖归属字段；实际身份由 context 初始化。
        result = await graph.ainvoke({
            'messages': [HumanMessage(content='开始任务')],
            'working_memory': {'user_id': 'untrusted'},
        }, config, context=context())
        memory = WorkingMemory.model_validate(result['working_memory'])
        assert memory.user_id == 'trusted-user-X8'
        assert memory.goal == '完成本地知识库集成'
        assert not any(isinstance(message, SystemMessage) for message in result['messages'])
        assert any('当前任务工作记忆' in str(message.content) for message in model.seen[-1])
        assert 'trusted-user-X8' not in str(model.seen[-1])
        # 通过服务端状态 API 模拟未来的合法更新工具；本阶段不允许模型自己更新。
        updated = {**memory.model_dump(), 'summary': 'RAG 链路已接通', 'evidence_refs': ['chunk:123']}
        await graph.aupdate_state(config, {'working_memory': updated,
                                          'todos': [{'content': '验收来源引用', 'status': 'in_progress'}]})

    async with open_checkpointer(path) as saver:
        graph, model = build(saver)
        restored = await graph.aget_state(config)
        assert_checkpoint_scope(restored.values, context())
        assert restored.values['working_memory']['summary'] == 'RAG 链路已接通'
        result = await graph.ainvoke({'messages': [HumanMessage(content='继续上一项任务')]},
                                     config, context=context(initial_goal='本轮的新提问'))
        assert result['working_memory']['goal'] == '完成本地知识库集成'
        assert result['working_memory']['evidence_refs'] == ['chunk:123']
        assert result['todos'][0]['status'] == 'in_progress'
        assert 'RAG 链路已接通' in str(model.seen[-1])
        assert not any(isinstance(message, SystemMessage) for message in result['messages'])
        assert (await graph.aget_state({'configurable': {'thread_id': 'working-demo-b'}})).values == {}


@pytest.mark.parametrize('overrides', [
    {'user_id': 'other-user'}, {'project_id': 'other-project'}, {'thread_id': 'other-thread'},
])
def test_scope_mismatch_is_rejected(overrides):
    memory = WorkingMemory(**context().model_dump(exclude={'initial_goal'}), goal='目标')
    with pytest.raises(ValueError, match='归属'):
        assert_checkpoint_scope({'working_memory': memory.model_dump()}, context(**overrides))


def test_legacy_checkpoint_requires_explicit_migration():
    with pytest.raises(ValueError, match='旧会话'):
        assert_checkpoint_scope({'messages': [HumanMessage(content='旧内容')]}, context())


@pytest.mark.asyncio
async def test_wrong_project_is_rejected_before_writing_new_messages(tmp_path, monkeypatch):
    from app.agent import main_agent
    config = {'configurable': {'thread_id': 'working-demo-a'}}
    monkeypatch.setenv('MEMORY_USER_ID', 'trusted-user-X8')
    emitted = []
    monkeypatch.setattr(main_agent.monitor, '_emit', lambda *args: emitted.append(args))
    monkeypatch.setattr(main_agent, 'project_root_path', tmp_path / 'no_output_expected')
    async with open_checkpointer(tmp_path / 'state.sqlite') as saver:
        graph, model = build(saver)
        await graph.ainvoke({'messages': [HumanMessage(content='开始')]}, config, context=context())
        before = (await graph.aget_state(config)).values
        await main_agent.run_deep_agent('不应写入的新消息', 'working-demo-a',
                                        agent=graph, project_id='other-project')
        after = (await graph.aget_state(config)).values
        assert after == before
        assert emitted and emitted[0][0] == 'error'
        assert not (tmp_path / 'no_output_expected').exists()


@pytest.mark.asyncio
async def test_http_project_selection_reaches_trusted_context(tmp_path, monkeypatch):
    from httpx import ASGITransport, AsyncClient
    from app.api import server
    from app.agent import main_agent
    monkeypatch.setenv('MEMORY_USER_ID', 'server-user-8')
    monkeypatch.setattr(main_agent, 'project_root_path', tmp_path)
    async with open_checkpointer(tmp_path / 'state.sqlite') as saver:
        graph, model = build(saver)
        monkeypatch.setattr(server.app.state, 'agent', graph, raising=False)
        async with AsyncClient(transport=ASGITransport(app=server.app), base_url='http://test') as client:
            response = await client.post('/api/task', json={
                'query': '分析已有文档', 'thread_id': 'http-demo', 'project_id': 'research-project',
            })
            assert response.status_code == 200
            # 等待后台执行结束，确保退出 saver 之前已经没有任务使用数据库。
            import asyncio
            pending = list(server.running_tasks)
            if pending:
                await asyncio.gather(*pending)
            snapshot = await graph.aget_state({'configurable': {'thread_id': 'http-demo'}})
            memory = snapshot.values['working_memory']
            assert memory['user_id'] == 'server-user-8'
            assert memory['project_id'] == 'research-project'
            assert memory['thread_id'] == 'http-demo'
            assert memory['goal'] == '分析已有文档'
            invalid = await client.post('/api/task', json={'query': '任务', 'project_id': ' '})
            assert invalid.status_code == 422
