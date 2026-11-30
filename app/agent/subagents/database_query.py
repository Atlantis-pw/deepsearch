"""
数据库查询子智能体配置模块

将 app/prompt/prompts.yml 中的 db 配置与 MySQL 查询工具组装成
DeepAgents 可识别的 CompiledSubAgent 子智能体。主智能体后续会根据 description
决定是否把企业内部结构化数据查询任务分派给它。
"""



from app.agent.prompts import sub_agents_content
from app.agent.llm import model

from langchain.agents import create_agent
from deepagents import CompiledSubAgent
from app.tools.db_tools import list_sql_tables,execute_sql_query,get_table_data

database_query_agent_ = create_agent(
    model= model,
    system_prompt= sub_agents_content['db']['system_prompt'],
    tools= [list_sql_tables,execute_sql_query,get_table_data]
)

database_query_agent = CompiledSubAgent(
    description= sub_agents_content['db']['description'],
    name= sub_agents_content['db']['name'],
    runnable= database_query_agent_
)