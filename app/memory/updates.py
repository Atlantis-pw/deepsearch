from app.memory.working_memory import WorkingMemory

def apply_working_memory_update(
    current: WorkingMemory,
    updates: dict[str, object],
) -> WorkingMemory:

    
    data = current.model_dump()#转成字典

    permission = ['summary','constraints','open_questions','evidence_refs']
    for k,v in updates.items():
        if k not in permission:
            raise ValueError(f"更新的字段{k}不合法")

        data[k] = v

    new_memory = WorkingMemory.model_validate(data)
    return new_memory

