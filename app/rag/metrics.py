


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    *,
    k: int = 5,
) -> float:

    if k<=0:
        raise ValueError("非法参数k")
    if not relevant_ids:
        raise ValueError("非法证据数")
    
    top_ids = set(retrieved_ids[:k])
    matched_ids = top_ids & relevant_ids


    return len(matched_ids) / len(relevant_ids)



def hit_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    *,
    k: int = 5,   
)->float:
    if k<=0:
        raise ValueError("非法参数k")
    if not relevant_ids:
        raise ValueError("非法证据数")
    
    top_ids = set(retrieved_ids[:k])
    matched_ids = top_ids & relevant_ids

    if not matched_ids:
        return 0.0
    return 1.0


def reciprocal_rank_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    *,
    k: int = 5,
) -> float:

    res = 0.0
    ## 第一条正确的结果排在命中的第几位
    if k<=0:
        raise ValueError("非法参数k")
    if not relevant_ids:
        raise ValueError("非法证据数")
        
    top_ids = set(retrieved_ids[:k])
    matched_ids = top_ids & relevant_ids

    for i,v in enumerate(retrieved_ids):
        if v not in matched_ids:
            continue
        res = 1.0/(i+1)
        break

    return res