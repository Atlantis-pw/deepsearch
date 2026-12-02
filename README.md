<div align="center">

# DeepSearch

**面向复杂研究任务的多智能体编排引擎：混合检索 RAG · 双层记忆治理 · 图级人工审批 · 长程上下文管理**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.1.10-1C3C3C?style=flat-square)
![DeepAgents](https://img.shields.io/badge/DeepAgents-0.5.7-4B5563?style=flat-square)
![Redis](https://img.shields.io/badge/Redis-HNSW%20%2B%20BM25STD-DC382D?style=flat-square&logo=redis&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Regression Tests](https://img.shields.io/badge/Pytest-302%20Passed-22C55E?style=flat-square)

</div>

<p align="center">
  <img src="docs/assets/demo-workspace.jpg" alt="DeepSearch Execution & Context Observability" width="92%" />
</p>

---

## Why DeepSearch?

在多步骤深度研究场景下，传统的 Prompt-Chaining 或基础 ReAct Agent 通常会面临四类典型的工程瓶颈：**单路检索召回盲区与证据幻觉**、**长程推理导致的上下文膨胀与目标漂移（Context Rot）**、**跨会话记忆写入污染与冲突覆盖**，以及**高危写操作缺乏执行级拦截**。

**DeepSearch** 基于 **DeepAgents** 与 **LangGraph** 构建了一套完整的 **Agent Execution Harness**，将混合检索、双层记忆状态机、原生图级中断审批（HITL）与四层上下文治理深度集成到同一执行管线中，并通过 **302 项自动化回归测试**保障核心契约的确定性与可观测性。

| 工程痛点 | DeepSearch 架构解法 |
| --- | --- |
| **检索召回盲区 & 证据漂移** | Redis HNSW 语义召回 + `BM25STD` 词法召回 → 支持可配权重的 RRF 跨尺度融合 → 专用 Rerank 精排（超时自动回退至 RRF Top-K 并标记 `degraded`）→ 强制 `[KB:chunk_id]` 溯源与故障态隔离 |
| **记忆污染 & 静默覆盖** | 拆分会话工作记忆（SQLite Checkpointer）与跨会话长期记忆（PostgreSQL + `pgvector`）；**语义关系判定与写入决策状态机解耦**，冲突优先拦截 |
| **高危动作仅靠 Prompt 约束** | 基于 LangGraph 原生 `interrupt_on` 在执行前挂起计算图；禁止参数篡改，结合 `checkpoint_id` + `interrupt_id` 实现防重放恢复 |
| **长任务上下文腐烂 & 缓存失效** | 稳定前缀 + 延迟动态记忆注入；超阈值工具原文原子落盘归档（按需回读）；75% 预算触发 8 维结构化渐进摘要；`/progress.md` 进度锚定 |
| **外部工具雪崩 & 无限循环** | 主/子 Agent 分级调用预算熔断 + 瞬态错误分类指数退避（Exponential Backoff + Jitter）+ 脱敏降级反馈 |

---

## System Architecture

![DeepSearch 架构图：React 工作台、FastAPI、主 Agent、子 Agent 与双层记忆](docs/assets/deepsearch-architecture.svg)

---

## Core Engineering Highlights

### 1. Hybrid Retrieval & Grounded Evidence Pipeline
> 模块：`app/rag/` · `app/tools/local_rag_tools.py`

```text
Query
  ├─ Embedding Client (1024d) ──────────────────────▶ Redis HNSW Semantic Search (Top-20)
  └─ jieba Tokenization + Normalization ────────────▶ Redis BM25STD Lexical Search (Top-20)
                                                                 │
                                                                 ▼
                                               Weighted / Equal RRF: Σ w / (60 + rank) (Top-10 / Top-20)
                                                                 │
                                                                 ▼
                                               Dedicated Cross-Encoder Rerank (Top-5)
                                                 └─ Timeout / 5xx ─▶ Graceful Fallback (rrf_fallback, degraded=true)
                                                                 │
                                                                 ▼
                                               Grounded Evidence JSON ([KB:chunk_id], source, page, degraded)
```

- **异构召回与可配权重融合**：针对向量 COSINE 距离与 `BM25STD` 分值量纲不可直接加权的问题，采用基于排名的 RRF（`k=60`）融合，支持通过 `RAG_RRF_WEIGHTS` 配置双路权重（默认等权），并以 `chunk_id` 作为同分决胜键保证排序的完全确定性。
- **重排故障优雅降级**：`RerankingRetriever` 在远程重排超时、限流或响应异常（`RuntimeError`）时自动回退至已算出的 RRF Top-K，将结果显式标记为 `retrieval="rrf_fallback"`，并在工具响应中透传 `degraded=true`，兼顾线上可用性与可观测性。
- **统一数据契约与强边界校验**：全链路输出不可变 `RetrievedChunk(chunk, score, retrieval)` 抽象；自封装 Embedder 与 RerankClient 对向量维度、候选索引越界/重复、分值区间 `[0, 1]` 做严格断言；工具严格区分 `ok` / `empty` / `error` / `invalid_input` 四态，避免模型将底层故障幻觉为“知识库中无相关结论”。

---

### 2. Dual-Tier Memory Architecture & Deterministic Write Governance
> 模块：`app/memory/` · `app/tools/memory_tools.py` · `app/tools/long_term_memory_tools.py`

系统严格解耦**短期任务态**与**长期知识态**，从数据结构和状态流转上消除记忆污染：

- **Tier 1 — 会话工作记忆（Working Memory）**
  - 结构化维护 `goal`、`summary`、`constraints`、`open_questions`、`evidence_refs`。
  - 在 `WorkingMemoryState` 中通过 `Annotated[..., OmitFromInput]` 阻断外部请求直接覆写状态；工具更新走白名单字段过滤，禁止模型篡改归属身份与原始 `goal`，并通过 LangGraph `Command(update=...)` 原子提交至 SQLite Checkpointer。
- **Tier 2 — 跨会话长期记忆（Long-Term Memory）**
  - 基于 LangGraph `AsyncPostgresStore` + `pgvector`（HNSW + COSINE），按用户级 `("users", uid, "memories")` 与项目级 `("users", uid, "projects", pid, "memories")` 双命名空间硬隔离。
  - **判定与决策解耦的写入状态机**：
    1. **精确去重**：同命名空间、同类型（`preference` / `fact` / `decision`）正文比对；
    2. **语义召回**：检索 Top-3 最相关历史记忆；
    3. **结构化关系判定**：独立配置关闭 thinking 的 `memory_judge_model`，结合 Pydantic `MemoryComparison` 强制输出 `{duplicate | complementary | conflict | unrelated | uncertain}` 及推理依据；
    4. **确定性策略裁决**：全量汇总候选关系后由代码规则裁决——存在任意 `conflict` / `uncertain` 立即触发 `review` 拦截；无冲突但存在 `duplicate` 则 `skip`；仅确认无冲突且无重复时执行 `add`，彻底避免 LLM 越权覆盖历史事实。

---

### 3. Graph-Native Human-in-the-Loop (HITL) & Replay Protection
> 模块：`app/agent/factory.py` · `app/agent/main_agent.py`

- **执行级中断拦截**：在图编译期通过 `interrupt_on` 对 `revise_memory` / `forget_memory` 挂载原生断点，**仅开放 `approve` / `reject` 策略并禁用 `edit`**，防止审批链路被用于篡改工具入参。
- **防重放与强契约恢复**：
  - 恢复执行前通过 `validate_resume_target()` 强制校验 `user_id` / `project_id` 归属、`checkpoint_id` 版本号与 `interrupt_id` 唯一性，杜绝过期快照重放与并发重复审批；
  - 通过 Pydantic 判别联合模型校验审批响应（`reject` 强制要求非空拒绝理由），校验通过后由 `Command(resume=...)` 在挂起节点原地续跑，严格保持原始任务上下文不偏移。

---

### 4. Long-Horizon Context Governance & Prefix-Cache Optimization
> 模块：`app/agent/context_management.py`

针对长程研究链路中工具输出动辄数万 Token、频繁压缩导致指令漂移和 Prompt Prefix Cache 击穿的难题，设计了四层上下文治理机制：

| 治理层 | 核心策略 | 工程收益 |
| --- | --- | --- |
| **前缀稳定性 & 目标锚定** | 系统指令与 Tool Schema 保持稳定前缀；原始 `goal` 锚定于不可变 `working_memory.goal`；动态工作记忆通过 `defer_context` 延后至摘要切分后注入 | 避免每轮改写 `SystemMessage` 击穿前缀缓存，防止多轮压缩后任务偏航 |
| **工具正文原子归档** | `ToolResultCleanupMiddleware` 保留最近 6 个用户轮次；超出阈值（单条 > 500 tokens，累计待清理 > 20,000 tokens）的白名单工具原文先原子写入 `context_history/*.json`，原位替换为含 `archive_ref` 的指针 | 大幅削减冗余输入 Token，同时保留随时通过 `read_file_content` 精准回读原文的能力 |
| **8 维结构化渐进摘要** | `StructuredSummaryMiddleware` 在达到可用预算 **75%** 时触发，保留最近 4 轮完整交互；Pydantic 强约束 8 个核心字段（`original_goal`、`decisions`、`completed_work`、`in_progress`、`next_steps`、`references`、`errors_and_fixes`、`user_preferences`），并持久化至消息 metadata 供下轮增量合并 | 告别自由文本摘要的信息熵增，确保多轮连续压缩仍保留关键决策与引用 |
| **虚拟进度工作笔记** | 基于 DeepAgents `StateBackend` 维护 `/progress.md` 虚拟文件，随 Checkpointer 持久化 | 跨轮次、跨恢复点维持清晰的阶段性研究脉络 |

---

### 5. Resilient Execution Harness & Guardrails
> 模块：`app/agent/recovery.py` · `app/tools/db_tools.py` · `app/utils/`

- **分级执行预算熔断**：通过 LangChain Middleware 硬限制主 Agent 单次模型调用（`run_limit=8`）与 `task` 子任务分派（`run_limit=4`），网络搜索子 Agent 独立限制模型调用（`run_limit=5`）与搜索次数（`run_limit=3`），从根源阻断 Agent 死循环与费用失控。
- **故障分类重试与安全降级**：`should_retry_search_error()` 精确区分瞬态网络故障（超时、连接中断、HTTP `408/429/5xx`）与不可恢复错误（认证/SSL/参数异常），对瞬态错误执行指数退避 + Jitter（最多 2 次重试）；耗尽后通过 `format_search_failure()` 返回脱敏 JSON 反馈，引导模型基于已有证据诚实降级输出。
- **数据与文件边界防护**：MySQL 工具内置单条只读语句校验、危险关键字拦截与缺省 `LIMIT` 注入；文件读取与附件操作强制扩展名白名单、20 MiB 体积上限及规范化路径逃逸校验。

---

## Verification & Evaluation

### 全链路自动化回归测试

项目构建了覆盖核心状态机、检索算法、中间件协作与安全边界的 **302 项自动化回归测试**（全量离线可跑，零外部 API 依赖）：

```bash
uv run pytest -q
# 302 passed
```

| 测试套件 | 核心验证维度 |
| --- | --- |
| `test_rag_chunking` · `test_rag_rrf` · `test_rag_rerank_client` · `test_local_rag_tools` | 中文递归切分、等权/加权 RRF 确定性融合、Rerank 契约校验、超时回退与 `degraded` 标记、证据四态隔离 |
| `test_working_memory_state` · `test_checkpoint_persistence` · `test_checkpointer_lifecycle` | 工作记忆 `OmitFromInput` 保护、归属核验、SQLite 跨进程检查点恢复 |
| `test_memory_models` · `test_memory_decision` · `test_long_term_memory_integration` | 长期记忆 Schema、`conflict/duplicate` 优先级决策树、双命名空间隔离 |
| `test_agent_interrupts` | 原生 `Interrupt` 持久化、审批载荷判别联合校验、版本防重放与鉴权 |
| `test_search_recovery` | 同步/异步瞬态错误退避重试、脱敏失败反馈与硬预算熔断 |
| `test_context_management` | 工具正文原子归档与回读、75% 阈值连续结构化摘要、前缀 Hash 稳定性与用量统计 |
| `test_task_state` · `test_task_security` · `test_sql_guard` · `test_upload_security` | 会话快照恢复、并发防串态、SQL 只读拦截与上传路径安全 |

### 端到端真实服务验证（[`scripts/`](scripts/)）

- **FinCPRG 中文金融研报留出集四路对比与窗口消融**（2,973 个正文 ≤ 3,500 字研报段落 / **164 道留出题**，含句子级 56、段落级 55、主题级 53，243 条正向标注；模型 `BAAI/bge-m3` 1024d + `BAAI/bge-reranker-v2-m3`，Redis HNSW + `BM25STD`，等权 RRF `k=60`）：

  **1）四路总体与分层对比（主推窗口 `20 → 10`）**

  | 检索路线 | 候选 Recall | 总体 Recall@5 | 总体 Hit@5 | 总体 MRR@5 | 句子级 R@5 (56) | 段落级 R@5 (55) | 主题级 R@5 (53) | 平均耗时 (ms) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 纯向量 (`k=20`) | 0.8505 | 0.7698 | 0.7988 | 0.6558 | 0.8393 | 0.9455 | 0.5142 | 167.4 |
  | BM25 (`k=20`) | 0.8043 | 0.7510 | 0.7744 | 0.7093 | 0.9286 | 0.9636 | 0.3428 | 6.3 |
  | 等权 RRF (`top=10`) | 0.8636 | 0.7875 | 0.8171 | 0.7099 | 0.9107 | 0.9818 | 0.4558 | 173.9 |
  | **RRF + Rerank (`top=5`)** | - | **0.8416** | **0.8780** | **0.8151** | **0.9643** | **1.0000** | **0.5476** | **417.0** |

  **2）候选窗口消融（精度 vs 延迟）**

  | 窗口配置 (`每路 → 送排`) | 送排候选 Recall | 最终 Recall@5 | 最终 Hit@5 | 最终 MRR@5 | 端到端均值 (ms) | 端到端 P95 (ms) | 重排均值 (ms) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | **`20 → 10`（推荐）** | 0.8636 | **0.8416** | **0.8780** | **0.8151** | **417.0** | **668.6** | **243.1** |
  | `20 → 20` | 0.8861 | 0.8367 | 0.8780 | 0.8151 | 617.2 | 917.3 | 390.9 |
  | `30 → 30` | 0.8912 | 0.8367 | 0.8780 | 0.8143 | 712.8 | 986.6 | 521.5 |

  - **双路互补显著**：句子/段落级含大量指标与专名，BM25 显著领先纯向量；主题级偏宏观语义，纯向量大幅领先 BM25（`0.5142` vs `0.3428`）。组合 `RRF + Rerank` 在全部层级胜出，总体 Recall@5 较纯向量提升 **+7.18%**、MRR@5 提升 **+15.93%**，段落级达 **1.0000**。
  - **窗口取舍**：放大至 `30 → 30` 虽小幅抬高候选 Recall，但会触发 RRF 长尾双路累加反超（RRF@5 由 `0.7875` 降至 `0.7585`），且端到端均值延迟增加近 **300 ms**，精排 Top-5 已饱和，因此默认选用性价比最优的 `20 → 10`。
  - **评测边界**：人工抽查主题级错题（如 `Q55482` 非农与美联储、`Q55427` 生成式 AI）可见，重排前排包含高度相关但未在原始 `qrels` 中标注的研报段落，主题级绝对分数受不完整标注下界影响。

- **真实模型与持久化验收**：已完成 `T2Retrieval` 冒烟验证、PostgreSQL + `pgvector` 跨进程记忆读写验证、真实 LLM 结构化记忆冲突判定验证，以及受控 4096 Token 预算下的四阶段上下文压测（首次触发压缩 → 连续增量压缩 → 检查点重开恢复 → 归档文件精准回读，全链路验证系统与工具定义前缀 Hash 一致）。

---

## Repository Structure

```text
deepsearch/
├── app/
│   ├── agent/                    # Orchestrator 组装、运行入口、四层上下文治理、重试熔断
│   │   ├── factory.py            # HarnessProfile 注册、Middleware 链、Subagents 与 interrupt_on
│   │   ├── main_agent.py         # 运行上下文注入、归属校验、图执行与防重放恢复
│   │   ├── context_management.py # 工具原子归档、8 维结构化摘要、前缀监控与 Token 统计
│   │   ├── recovery.py           # 分类指数退避重试与脱敏降级
│   │   └── subagents/            # Web Research / Knowledge Base / SQL Analytics 子 Agent
│   ├── rag/                      # 离线切分、DashScopeEmbedder、Redis 混合索引、RRF、Rerank
│   ├── memory/                   # WorkingMemory、OmitFromInput State、PG Store、确定性写入决策
│   ├── tools/                    # RAG、双层记忆、Tavily、MySQL、文档交付与文件回读工具
│   ├── api/                      # 本地演示服务与事件观测层
│   └── utils/                    # 路径逃逸防护、上传守卫与格式转换
├── docker/                       # PostgreSQL (pgvector) & MySQL Compose 编排
├── scripts/                      # FinCPRG / EcomRetrieval 语料拉取、四路评测与端到端验收脚本
├── tests/                        # 302 项单元与集成回归测试
└── frontend/                     # 本地交互演示界面（可选）
```

---

## Quick Start

### 前置依赖
- Python 3.12 + `uv`
- Redis（支持 RediSearch `FT.INFO`、HNSW 与 `BM25STD`，推荐使用 Redis Stack）
- PostgreSQL + `pgvector`（仓库已内置 Compose 编排）
- MySQL（可选，用于 SQL 子 Agent，配置见 `docker/docker-compose.yaml`）

### 安装与运行

```bash
# 1. 同步依赖并初始化环境配置
uv sync --frozen
cp .env.example .env

# 2. 启动 PostgreSQL + pgvector（长期记忆存储）
docker compose --env-file .env -f docker/compose.memory.yaml up -d --wait

# 3. 运行全量本地回归测试
uv run pytest -q
```

在 `.env` 中配置 DeepSeek 兼容模型接口、百炼 Embedding / Rerank Key、Tavily Key、Redis 连接串、PostgreSQL 密码与 `AGENT_REVIEW_TOKEN`。

如需启动本地演示服务与界面交互体验：

```bash
# 启动后端服务
uv run uvicorn app.api.server:app --host 127.0.0.1 --port 8000

# 另一终端启动演示界面
cd frontend && pnpm install --frozen-lockfile && pnpm dev --host 127.0.0.1
```
