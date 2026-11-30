# DeepSearch

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.1.10-1C3C3C)
![DeepAgents](https://img.shields.io/badge/DeepAgents-0.5.7-4B5563)
![Redis](https://img.shields.io/badge/Redis-HNSW%20%2B%20BM25-DC382D?logo=redis&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-290%20passed-22C55E)

一个基于 **DeepAgents**、**LangChain** 与 **LangGraph** 构建的研究型多 Agent 系统。主 Agent 负责任务规划与子 Agent 调度，协同完成**本地混合检索 RAG**、**公开网络搜索**与 **MySQL 业务数据查询**；工程上重点实现了**双层记忆架构**、**原生图中断人工审批（Human-in-the-Loop）**、**长任务上下文治理**以及**受控执行与失败降级**。

> 项目聚焦于将检索、记忆生命周期、状态检查点、受控执行与上下文管理完整串联到可解释、可回归测试的 Agent 核心执行链中。

![DeepSearch 运行效果预览](docs/assets/demo-workspace.jpg)

*本地演示界面：直观观测多 Agent 执行轨迹、上下文 Token 分布（系统规则 / 工具定义 / 摘要 / 近期原文 / 工作记忆）、会话检查点与记忆状态。*

---

## 核心特性一览

| 模块 | 核心实现 |
| --- | --- |
| **多 Agent 编排** | 主 Agent 通过 `task` 动态调度网络搜索、知识库检索、MySQL 查询三类子 Agent，支持文档生成（Markdown / PDF）与附件读取 |
| **混合检索 RAG** | 中文递归分块 → Redis HNSW 向量召回 + Redis `BM25STD` 全文召回 → RRF 排名融合 → 专用 `qwen3-rerank` 重排 → `[KB:chunk_id]` 稳定证据引用 |
| **工作记忆（会话级）** | Pydantic 强校验 + `AgentState`（`OmitFromInput` 防外部覆盖）+ `Command` 受控更新 + SQLite Checkpointer 按 `thread_id` 持久化 |
| **长期记忆（跨会话）** | LangGraph `AsyncPostgresStore`（PostgreSQL + `pgvector`），用户/项目命名空间隔离；精确查重 + 语义召回 + 结构化关系判定 + 确定性写入决策 |
| **人工审批（HITL）** | 修改/删除长期记忆前触发 LangGraph 原生 `interrupt_on`；校验归属、`checkpoint_id` 与 `interrupt_id` 后通过 `Command(resume=...)` 原地恢复 |
| **上下文治理** | 稳定前缀 + 原始目标锚点 + 延迟动态记忆注入；超阈值工具结果原子归档并替换为引用；75% 预算触发结构化渐进摘要；`/progress.md` 会话进度笔记 |
| **可靠性与安全** | 模型/工具调用次数硬预算、网络搜索分类退避重试与安全失败反馈、SQL 只读基础防护、上传白名单与路径逃逸校验 |

---

## 系统架构

```mermaid
flowchart TD
    IN["任务入口 / 运行时上下文<br/>WorkingMemoryContext (user · project · thread)"] --> MAIN["DeepAgents 主 Agent<br/>Middleware: 工作记忆 · 调用预算 · 上下文清理 · 结构化摘要"]

    MAIN -->|task| WEB["网络搜索子 Agent<br/>Tavily + 分类重试 + 预算"]
    MAIN -->|task| KB["知识库子 Agent"]
    MAIN -->|task| SQL["数据库子 Agent<br/>MySQL 只读防护"]

    KB --> RAG["本地混合检索管线<br/>Vector(HNSW) + BM25STD → RRF → qwen3-rerank"]
    RAG --> REDIS[("Redis<br/>向量与全文索引")]

    MAIN --> WM["工作记忆 & /progress.md"]
    MAIN --> LTM["长期记忆工具<br/>查重 · 关系判定 · 审批拦截"]
    WM <--> CP[("SQLite Checkpointer<br/>按 thread_id 恢复图状态")]
    LTM <--> PG[("PostgreSQL + pgvector<br/>LangGraph Store")]
```

### 核心执行链路

1. **上下文构造与归属校验**：调用入口注入 `WorkingMemoryContext`（`user_id`、`project_id`、`thread_id`、`initial_goal`），读取已有检查点并核验归属；若当前会话存在待处理中断，阻止普通新消息绕过审批。
2. **图执行与中间件协作**：`agent.astream(...)` 驱动模型—工具循环。`WorkingMemoryMiddleware` 初始化/校验工作记忆，`ToolResultCleanupMiddleware` 归档过长的历史工具正文，`StructuredSummaryMiddleware` 在达到上下文预算阈值时执行结构化压缩。
3. **多源检索与工具调用**：主 Agent 按需分派知识库、网络搜索或数据库子 Agent；知识库子 Agent 执行混合召回、RRF 融合与专用重排，返回带 `[KB:chunk_id]` 的结构化证据。
4. **受控记忆写入与中断恢复**：新增长期记忆走“精确查重 → 语义召回 → 结构化比较 → 确定性规则决策”；修改/删除长期记忆触发 LangGraph 原生 `Interrupt` 暂停图执行，校验审批载荷与检查点版本后通过 `Command(resume=...)` 原地恢复。

---

## 核心工程设计

### 1. 本地混合检索 RAG（`app/rag/`、`app/tools/local_rag_tools.py`）

```text
Query
  ├─ DashScopeEmbedder (text-embedding-v4, 1024d) ──▶ Redis HNSW 向量召回 (Top-20)
  └─ jieba 中文分词 + 小写归一化 ────────────────────▶ Redis BM25STD 全文召回 (Top-20)
                                                                │
                                                                ▼
                                               RRF 去重融合: Σ 1 / (60 + rank) (Top-20)
                                                                │
                                                                ▼
                                               qwen3-rerank 专用重排服务 (Top-5)
                                                                │
                                                                ▼
                                               结构化证据 JSON ([KB:chunk_id], 页号, 来源)
```

- **统一数据模型**：向量、BM25、RRF、Rerank 均输出统一的不可变 `RetrievedChunk(chunk, score, retrieval)`，隔离各阶段不同尺度的分值语义（COSINE 距离越小越近，BM25/RRF/Rerank 分数越大越相关）。
- **跨尺度融合取舍**：向量距离与 BM25 分数不在同一量纲，采用 RRF（Reciprocal Rank Fusion）按名次融合，并对同分使用 `chunk_id` 保证排序确定性。
- **严格的服务响应校验**：封装 `DashScopeEmbedder` 与 `RerankClient`，对返回条数、index 越界/重复、向量维度、分数范围（0~1）做强校验，防止上游异常响应污染索引或错配候选原文。
- **结构化状态反馈**：`search_knowledge` 明确区分 `ok`、`empty`、`error`、`invalid_input` 四种状态，防止模型把检索服务故障误判为“知识库无相关资料”。

### 2. 双层记忆架构与确定性写入决策（`app/memory/`）

系统显式拆分**会话级工作记忆**与**跨会话长期记忆**，避免“把所有聊天记录塞进向量库”导致的检索噪声与状态漂移：

- **工作记忆（Working Memory）**
  - 存储当前任务的 `goal`、`summary`、`constraints`、`open_questions`、`evidence_refs`。
  - 通过 `Annotated[..., OmitFromInput]` 防止外部请求直接覆写图状态；工具层仅允许更新允许字段，禁止模型篡改身份字段或原始 `goal`，并通过 LangGraph `Command(update=...)` 原子写回状态。
- **长期记忆（Long-Term Memory）**
  - 按 `("users", user_id, "memories")` 与 `("users", user_id, "projects", project_id, "memories")` 双命名空间隔离，基于 `AsyncPostgresStore` + `pgvector`（HNSW + COSINE）支持跨会话语义召回。
  - **新增记忆决策链（模型判断 + 代码决策分离）**：
    1. 同范围、同类型（`preference` / `fact` / `decision`）精确查重；
    2. 语义召回 Top-3 候选记忆；
    3. 使用关闭 thinking 的结构化输出模型（`memory_judge_model` + Pydantic `MemoryComparison`）判定每对关系（`duplicate` / `complementary` / `conflict` / `unrelated` / `uncertain`）；
    4. **由确定性代码规则全量汇总后决定动作**：任一候选为 `conflict` 或 `uncertain` → `review`（拒绝静默覆盖）；否则存在 `duplicate` → `skip`；仅在无冲突且无重复时执行 `add`。

### 3. 原生图中断与防重放人工审批（`app/agent/factory.py`、`app/agent/main_agent.py`）

- **框架原生中断**：在 `create_deep_agent` 中对 `revise_memory` 和 `forget_memory` 配置 `interrupt_on`（仅允许 `approve` / `reject`，关闭 `edit` 以防止任意改写工具参数）。
- **防重放与载荷校验**：
  - 恢复前通过 `validate_resume_target()` 核对 `user_id` / `project_id` 归属、`checkpoint_id` 与 `interrupt_id`，防止旧检查点版本重放或重复批准；
  - 通过 `validate_approval_response()` 使用 Pydantic 判别联合校验审批载荷（`reject` 必须附带非空原因），合法后以 `Command(resume=...)` 原地恢复原图，保持原始任务目标不变。

### 4. 长任务上下文治理与前缀稳定性（`app/agent/context_management.py`）

为解决长研究链路中工具正文膨胀、关键约束丢失与前缀缓存失效问题，设计了四层上下文治理机制：

| 机制 | 策略与实现 |
| --- | --- |
| **原始目标锚点 & 前缀稳定** | 系统提示与工具定义保持稳定前缀；原始 `goal` 来自不可覆盖的 `working_memory.goal`；动态工作记忆延后至摘要切分后注入，避免每轮改写 `SystemMessage` |
| **工具结果原子归档** | `ToolResultCleanupMiddleware` 保留最近 6 个用户轮次；对较早的白名单工具成功结果（单条 > 500 tokens，累计待清理 > 20,000 tokens）先原子写入 `output/session_.../context_history/*.json`，再替换为含 `archive_ref` 的摘要占位，模型可通过 `read_file_content` 按需回读 |
| **结构化渐进摘要** | `StructuredSummaryMiddleware` 在达到可用上下文预算 **75%** 时触发，保留最近 4 个完整用户轮次；强制输出 8 个 Pydantic 校验栏目（`original_goal`、`decisions`、`completed_work`、`in_progress`、`next_steps`、`references`、`errors_and_fixes`、`user_preferences`），合并旧摘要并将结构化 JSON 存入消息 metadata |
| **会话进度笔记** | 通过 DeepAgents `StateBackend` 维护虚拟文件 `/progress.md`，随 SQLite Checkpointer 持久化当前阶段结论与下一步计划 |

### 5. 受控执行与安全边界（`app/agent/recovery.py`、`app/tools/db_tools.py`、`app/utils/`）

- **执行预算**：主 Agent 单次运行模型调用上限 `8` 次、`task` 分派上限 `4` 次；网络搜索子 Agent 模型调用上限 `5` 次、`internet_search` 上限 `3` 次。
- **分类重试与安全降级**：网络搜索仅对瞬态故障（超时、连接错误、HTTP 408/429/5xx）执行指数退避 + jitter 重试（最多 2 次重试），不重试认证/SSL/参数错误；失败后返回脱敏 JSON 反馈，由模型基于已有证据作答并说明信息缺口。
- **输入与查询防护**：MySQL 工具限制单条只读语句、过滤危险关键字并补齐默认 `LIMIT`；附件读取与文件操作校验白名单扩展名、20 MiB 大小限制及路径逃逸。

---

## 验证与测试

### 自动化回归测试

本地全量回归测试通过（**290 passed**，不依赖外部付费 API）：

```bash
uv run pytest -q
```

核心测试覆盖：

| 测试模块 | 验证内容 |
| --- | --- |
| `tests/test_rag_chunking.py` / `test_rag_rrf.py` / `test_rag_rerank_client.py` / `test_local_rag_tools.py` | 中文切分、RRF 去重排序、Rerank 响应校验、证据引用格式与故障状态 |
| `tests/test_working_memory_state.py` / `test_checkpoint_persistence.py` / `test_checkpointer_lifecycle.py` | 工作记忆初始化、归属核验、受控更新、SQLite 检查点跨重启恢复 |
| `tests/test_memory_models.py` / `test_memory_decision.py` / `test_long_term_memory_integration.py` | 长期记忆 Schema、关系判定到 `add/skip/review` 规则、命名空间隔离 |
| `tests/test_agent_interrupts.py` | 原生中断持久化、审批载荷校验、防重放与口令鉴权 |
| `tests/test_search_recovery.py` | 同步/异步分类退避重试、失败脱敏反馈与调用预算 |
| `tests/test_context_management.py` | 工具归档与回读、75% 阈值结构化摘要、轮次切分与用量统计 |
| `tests/test_task_state.py` / `test_task_security.py` / `test_sql_guard.py` / `test_upload_security.py` | 状态快照、并发防混淆、SQL 只读限制与上传安全 |

### 真实服务与检索链路验证

仓库在 [`scripts/`](scripts/) 中保留了面向真实模型与存储的验证脚本（联网/产生调用费用，不随 `pytest` 自动运行）：

- **RAG 小样本标注验证**：基于 T2Retrieval 中文官方标注构造的验证子集（300 条 passage，10 条开发查询，保留正例与随机干扰文本），验证 Redis HNSW + BM25STD + RRF 端到端召回链路：

  | 检索路径 | 平均 Recall@5 | Hit@5 | MRR@5 |
  | --- | ---: | ---: | ---: |
  | Vector (HNSW) | 0.8329 | 1.0000 | 1.0000 |
  | BM25STD | 0.7796 | 1.0000 | 0.8833 |
  | Hybrid (RRF) | 0.7996 | 1.0000 | 1.0000 |

  > 注：该组数据用于验证双路召回、融合排序与指标计算链路正确性；小样本不代表大规模生产基准结论，也不构成 RRF/Rerank 必然优于单路的统计学证明。
- **记忆与上下文真实验证**：已完成 PostgreSQL + pgvector 跨进程持久化验证、真实模型结构化记忆关系判定验证，以及受控 4096 token 测试 profile 下的首次压缩、连续压缩、检查点重开与归档回读四阶段验收。

---

## 项目结构

```text
deepsearch/
├── app/
│   ├── agent/                    # 主 Agent 组装、运行入口、上下文治理、重试与预算
│   │   ├── factory.py            # 注册 HarnessProfile、Middleware、Subagents 与 interrupt_on
│   │   ├── main_agent.py         # 运行上下文、归属校验、图执行/恢复、审批校验
│   │   ├── context_management.py # 工具结果归档、结构化摘要、用量监控
│   │   ├── recovery.py           # 搜索分类退避重试与安全失败反馈
│   │   └── subagents/            # 网络搜索、本地知识库、MySQL 查询子 Agent
│   ├── rag/                      # 离线切分/入库、DashScopeEmbedder、Redis 混合检索、RRF、Rerank
│   ├── memory/                   # WorkingMemory 模型、State、Middleware、Checkpointer、PG Store、写入决策
│   ├── tools/                    # 本地 RAG、工作/长期记忆、Tavily、MySQL、文档生成与附件读取工具
│   ├── api/                      # 演示服务接入层与事件监控
│   └── utils/                    # 路径安全校验、上传防护、文档转换
├── docker/                       # PostgreSQL(pgvector) 与 MySQL Compose 配置
├── scripts/                      # T2Retrieval 语料拉取与真实服务端到端验证脚本
├── tests/                        # 290 项本地单元与集成回归测试
└── frontend/                     # 本地演示页面（可选）
```

---

## 快速开始

### 环境要求

- Python 3.12（使用 `uv` 管理依赖）
- Redis（需支持 RediSearch `FT.INFO`、HNSW 向量索引与 `BM25STD` 全文检索，如 Redis Stack）
- PostgreSQL + `pgvector`（仓库已提供 Docker Compose 配置）
- MySQL（可选，仅在使用数据库查询子 Agent 时需要，配置见 `docker/docker-compose.yaml`）

### 安装与运行

```bash
# 1. 安装依赖并配置环境变量
uv sync --frozen
cp .env.example .env

# 2. 启动 PostgreSQL + pgvector（长期记忆存储）
docker compose --env-file .env -f docker/compose.memory.yaml up -d --wait

# 3. 运行本地回归测试
uv run pytest -q
```

在 `.env` 中填入 DeepSeek 兼容模型接口、百炼 Embedding / Rerank Key、Tavily Key、Redis 地址、PostgreSQL 密码以及 `AGENT_REVIEW_TOKEN`（审批口令）。

如需通过本地演示界面交互体验，可按需启动服务与前端：

```bash
# 启动后端服务
uv run uvicorn app.api.server:app --host 127.0.0.1 --port 8000

# 启动演示页面（另一个终端）
cd frontend && pnpm install --frozen-lockfile && pnpm dev --host 127.0.0.1
```

---

## 当前边界与已知限制

为保持文档与实现严格一致，明确当前版本的设计边界：

- **部署形态**：面向本地单用户研究场景，采用单进程会话锁与共享审核口令，暂未实现多租户 RBAC、审计日志与分布式锁。
- **检索与语料**：PDF 解析未集成 OCR（扫描件无法提取正文）；当前 `HybridRetriever` 顺序调用向量与 BM25 召回，尚未并行化；现有知识库索引需预先离线构建，查询时不自动入库。
- **预算与回收**：调用预算目前覆盖主 Agent 与网络搜索子 Agent，尚未对数据库/知识库子 Agent 及整次任务增加全局费用/时长上限；SQLite 检查点与物理归档文件暂未实现自动 TTL 回收。
