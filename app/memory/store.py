from langgraph.store.base import BaseStore

from app.memory.models import MemoryItem
from datetime import datetime,timezone
from typing import Literal
'''
save_memory     保存记忆
get_memory      按 ID 读取
list_memories   列出指定范围的记忆
search_memories 按查询检索记忆
find_duplicate_memory 查找是否有重复记忆
'''



async def save_memory(
        store:BaseStore,
        item:MemoryItem
)->None:
    '''
    await store.aput(
    namespace,
    key,
    value
    )
    '''
    namespace_ = ("users",item.user_id,"memories") if item.project_id is None else ("users",item.user_id,"projects",item.project_id,"memories")


    await store.aput(
        namespace=namespace_,
        key = item.memory_id,
        value= item.model_dump(mode='json')
    )

async def get_memory(
        store:BaseStore,
        user_id:str,
        memory_id:str,
        project_id:str|None = None,
)->MemoryItem | None:

    if project_id is None:
        namespace_ = ("users",user_id,"memories")
    else:
        namespace_ = ("users",user_id,"projects",project_id,"memories")

    result  = await store.aget(namespace=namespace_,
                              key=memory_id)

    if result is None:
        return None

    return MemoryItem.model_validate(result.value)

###新会话不知道已有记忆的 ID(memory_id不知道）：
async def list_memories(
        store:BaseStore,
        user_id:str,
        project_id:str | None = None,
        limit: int = 10
)->list[MemoryItem]:

    if project_id is None:
        namespace_ = ("users",user_id,"memories")
    else:
        namespace_ = ("users",user_id,"projects",project_id,"memories")

    results = await store.asearch(
        namespace_,
        limit=limit
    )

    return [MemoryItem.model_validate(v.value )
            for v in results]


async def search_memories(
    store:BaseStore,
    user_id:str,
    query:str,
    project_id:str | None = None,
    limit: int = 5,
    kind:Literal["preference", "fact", "decision"] | None = None,
)->list[MemoryItem]:
    if project_id is None:
        namespace_ = ("users",user_id,"memories")
    else:
        namespace_ = ("users",user_id,"projects",project_id,"memories")

    results = await store.asearch(
        namespace_,
        filter={'kind':kind} if kind is not None else None,
        query=query,
        limit=limit
    )

    return [MemoryItem.model_validate(result.value )
            for result in results]


async def find_duplicate_memory(
        store:BaseStore,
        item:MemoryItem,
)->MemoryItem | None:
    #item：准备保存的新记忆

    project_id = item.project_id
    user_id = item.user_id
    if project_id is None:
        namespace_ = ("users",user_id,"memories")
    else:
        namespace_ = ("users",user_id,"projects",project_id,"memories")

    results = await store.asearch(
        namespace_,
        filter={
            "kind" : item.kind,
            "content" : item.content
        },
        limit  = 1
    )

    if not results:
        return None

    return MemoryItem.model_validate(results[0].value) #results 还是列表，即使只有一个元素 还是列表



async def update_memory(
        store:BaseStore,
        user_id : str,
        memory_id : str,
        new_content : str,
        updated_from_thread_id:str,
        project_id : str | None = None,
)-> MemoryItem | None:
    """更新指定范围内的记忆正文，保留原始身份和创建信息。"""
    exist = await get_memory(store=store,user_id=user_id,memory_id=memory_id,project_id=project_id)

    if exist is None:
        return None

    exist  = exist.model_dump()

    exist['content'] = new_content
    exist['updated_at'] = datetime.now(timezone.utc)
    exist['updated_from_thread_id'] = updated_from_thread_id

    result = MemoryItem.model_validate(exist)
    await save_memory(store=store,item=result)
    return result

async def delete_memory(
    store:BaseStore,
    user_id:str,
    memory_id:str,
    project_id:str | None = None,
)->bool:
    """删除指定范围内的一条长期记忆。"""
    get_ = await get_memory(store=store,user_id=user_id,memory_id=memory_id,project_id=project_id)

    if get_ is None:
        return False

    if project_id is None:
        namespace_ = ("users",user_id,"memories")
    else:
        namespace_ = ("users",user_id,"projects",project_id,"memories")

    await store.adelete(namespace=namespace_,key=memory_id)
    return True
