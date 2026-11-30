"""统一组装主智能体，由调用方注入仍然有效的检查点连接。"""

from deepagents import HarnessProfile, create_deep_agent, register_harness_profile
from deepagents.backends import StateBackend
from deepagents.middleware.summarization import create_summarization_middleware
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langchain.agents.middleware import ModelCallLimitMiddleware,ToolCallLimitMiddleware

from app.agent.llm import model, memory_judge_model
from app.agent.context_management import (
    CONTEXT_ARCHIVE_INSTRUCTIONS, PROGRESS_NOTE_INSTRUCTIONS,
    StructuredSummaryMiddleware, ToolResultCleanupMiddleware,
)
from app.agent.prompts import main_agent_content
from app.agent.subagents.database_query import database_query_agent
from app.agent.subagents.knowledge_base_agent import knowledge_base_agent
from app.agent.subagents.network_search_agent import network_search_agent
from app.tools.markdown_tools import generate_markdown
from app.tools.pdf_tools import convert_md_to_pdf
from app.tools.upload_file_read_tool import read_file_content
from app.memory.middleware import (
    WorkingMemoryMiddleware, LongTermMemoryMiddleware, LONG_TERM_MEMORY_INSTRUCTIONS,
)
from app.memory.state import WorkingMemoryContext


def _context_summary_middleware():
    """每次构建图时创建独立组件，主 Agent 和子 Agent 各自保存摘要状态。"""
    backend = StateBackend()
    return [StructuredSummaryMiddleware(
        # 复用已关闭 thinking 的结构化输出模型及其客户端。
        model=memory_judge_model,
        backend=backend,
        fallback=create_summarization_middleware(model, backend),
    )]


_CONTEXT_PROFILE_MODEL_NAME = model.model_name

# 配置在模块加载时注册一次。相同模型的各个 Agent 都通过工厂取得独立中间件。
# 字符串名称只排除官方默认摘要组件，保留我们的子类及其他内置中间件。
register_harness_profile(
    f"deepseek:{_CONTEXT_PROFILE_MODEL_NAME}",
    HarnessProfile(
        excluded_middleware={"SummarizationMiddleware"},
        extra_middleware=_context_summary_middleware,
    ),
)


def create_main_agent(
    checkpointer: BaseCheckpointSaver,
    *,
    store: BaseStore | None = None,
) -> CompiledStateGraph:
    """由服务注入检查点和共享 Store；未提供 Store 时不启用长期记忆工具。"""
    # 已注册的摘要链在切分后注入动态消息；其他模型沿用工作记忆原有入口。
    defer_context = (
        getattr(model, "model_name", None) == _CONTEXT_PROFILE_MODEL_NAME
        and model._get_ls_params().get("ls_provider") == "deepseek"
    )
    middleware = [
        WorkingMemoryMiddleware(defer_context=defer_context),
        ModelCallLimitMiddleware(
            run_limit=8,
            exit_behavior='end',
        ),
        ToolCallLimitMiddleware(
            tool_name='task',
            run_limit=4,
            exit_behavior='continue'
        ),
        ToolResultCleanupMiddleware(),
    ]




    system_prompt = (
        main_agent_content["system_prompt"]
        + CONTEXT_ARCHIVE_INSTRUCTIONS
        + PROGRESS_NOTE_INSTRUCTIONS
    )
    if store is not None:
        middleware.append(LongTermMemoryMiddleware())
        system_prompt += LONG_TERM_MEMORY_INSTRUCTIONS
    return create_deep_agent(
        model=model,
        system_prompt=system_prompt,
        tools=[generate_markdown, convert_md_to_pdf, read_file_content],
        checkpointer=checkpointer,
        store=store,
        middleware=middleware,
        context_schema=WorkingMemoryContext,
        # 修改和删除长期记忆前，等待人工批准或拒绝。
        interrupt_on={
            "revise_memory": {"allowed_decisions": ["approve", "reject"]},
            "forget_memory": {"allowed_decisions": ["approve", "reject"]},
        },
        subagents=[database_query_agent, network_search_agent, knowledge_base_agent],
    )
