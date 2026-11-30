from app.agent.prompts import sub_agents_content

from app.tools.local_rag_tools import search_knowledge


knowledge_base_agent = {
    "name":sub_agents_content["knowledge_base"]["name"],
    "description":sub_agents_content["knowledge_base"]["description"],
    "system_prompt": sub_agents_content["knowledge_base"]["system_prompt"],
    "tools": [search_knowledge],
}
