"""
网络搜索子智能体配置模块

将 app/prompt/prompts.yml 中的 tavily 配置与 internet_search 工具组装成
DeepAgents 可识别的 CompiledSubAgent 子智能体。主智能体后续会根据 description
决定是否把公开网络信息查询任务分派给它。
"""

from app.agent.prompts import sub_agents_content
from app.agent.recovery import format_search_failure, should_retry_search_error
from app.tools.tavily_tool import internet_search

from langchain.agents import create_agent
from langchain.agents.middleware import ToolRetryMiddleware,ToolCallLimitMiddleware,ModelCallLimitMiddleware
from deepagents import CompiledSubAgent
from app.agent.llm import model


# 首次调用之外最多重试两次；仅对网络搜索工具应用这份策略。
search_retry_middleware = ToolRetryMiddleware(
    tools=["internet_search"],
    max_retries=2,
    retry_on=should_retry_search_error,
    on_failure=format_search_failure,
    initial_delay=1.0,
    backoff_factor=2.0,
    max_delay=4.0,
    jitter=True,
)
search_call_limit = ToolCallLimitMiddleware(
    tool_name='internet_search',
    run_limit=3,
    exit_behavior='continue'
)

#模型最多运行五次
search_model_limit = ModelCallLimitMiddleware(
    run_limit=5,
    exit_behavior='end'
)

network_search_agent_ = create_agent(
    model= model,
    tools=[internet_search],
    system_prompt= sub_agents_content['tavily']['system_prompt'],
    middleware=[search_retry_middleware,search_model_limit,search_call_limit],
)

# 2. 再包成 DeepAgents 能调度的子智能体
network_search_agent = CompiledSubAgent(
    name=sub_agents_content["tavily"]["name"],
    description=sub_agents_content["tavily"]["description"],
    runnable=network_search_agent_,
)
