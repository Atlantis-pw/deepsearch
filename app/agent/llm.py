"""
大模型初始化模块

负责从 .env 中读取模型配置，并创建项目统一复用的模型对象
后续主智能体和子智能体都从这里导入 model，避免在多个文件里重复加载环境变量
"""

import os

from dotenv import find_dotenv,load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv(find_dotenv())

model = init_chat_model(
    model = "deepseek-v4-flash",
    model_provider="deepseek",
    api_key = os.getenv("deepseek-api"),
    base_url = os.getenv("deepseek-url")
)

# print(model.invoke("hello").content)

# 结构化比较会强制指定工具调用，当前接口不支持与 thinking 模式同时使用。
# 只调整记忆判断的请求配置；主 Agent 保留原模型配置，两者复用已有客户端。
memory_judge_model = model.model_copy(update={
    "extra_body": {
        **(model.extra_body or {}),
        "thinking": {"type": "disabled"},
    },
})
