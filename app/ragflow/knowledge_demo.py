"""
RAGFlow 知识库 Dataset 操作示例

演示如何通过 RAGFlow SDK 创建知识库 Dataset、上传本地文档。
本文件用于理解 RAGFlow 页面背后的 API 调用流程：知识库负责存文档，
聊天助手负责对外问答，会话负责承接一次具体提问。这里不会直接注册为 Agent 工具。
"""

import os.path

from ragflow_sdk import RAGFlow
from app.ragflow.rag_config import _load_ragflow_env

api_key,base_url = _load_ragflow_env()
ragflow_client = RAGFlow(api_key=api_key,base_url=base_url)


def create_knowledge_base(knowledge_base_name,description):
    """
    通过代码创建 RAGFlow 知识库

    知识库名称和描述要写准确：后续聊天助手会绑定知识库，
    Agent 又会根据助手描述和关联知识库来判断该问哪个助手。
    :param knowledge_base_name: 知识库名称
    :param description: 知识库描述
    """

    ds = ragflow_client.create_dataset(
        name= knowledge_base_name,
        description=description,
        embedding_model="text-embedding-v3@Tongyi-Qianwen",
    )
    print(f"创建知识库成功：{ds},{ds.id}")

if __name__ == "__main__":
    # 本地调试入口：实际使用时换成“电商行业”“金融行业”等有语义的名称和描述
    create_knowledge_base(
        "电商行业助手",
        "提供电商行业、AI 应用、数字人直播、直播带货相关资料查询，适合回答电商行业趋势、数字人直播应用、AI 电商场景等问题。",
    )



def upload_file_to_knowledge_base(kb_id,file_paths):
    """
    向指定知识库上传一个或多个本地文件

    注意：此函数只负责把文件送进 Dataset。上传后仍需要在 RAGFlow 页面或任务中完成解析，
    否则文档还没有切片、向量化，后续聊天助手可能检索不到内容。
    :param kb_id: RAGFlow 知识库 ID，也就是 Dataset ID
    :param file_paths: 本地文件路径列表
    """
    datasets = ragflow_client.list_datasets(id = kb_id,page = 1,page_size= 10)
    dataset = datasets[0]

    #RAGFlow upload_documents 接受的是文档字典列表

    document_list =[]
    for file_path in file_paths:
        file_name = os.path.basename(file_path)

        with open(file_path,"rb") as f:
            blob = f.read()
            document_list.append(
                {"display_name":file_name,"name":file_name,"blob":blob}
            )

    dataset.upload_documents(document_list)