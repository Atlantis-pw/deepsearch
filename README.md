# DeepSearch

一个基于 DeepAgents 和 LangGraph 搭建的研究型多智能体应用，用来跑通并验证本地混合检索、双层记忆、人工审批和长上下文压缩这几条核心链路，配了一个 React 演示界面方便观察执行过程。

- **技术栈**：Python 3.12 · LangGraph 1.1.10 · DeepAgents 0.5.7 · Redis (HNSW + BM25STD) · PostgreSQL (`pgvector`) · SQLite · FastAPI · React
- **测试**：302 项离线回归测试（`uv run pytest -q`）

<p align="center">
  <img src="docs/assets/demo-workspace.png" alt="DeepSearch 演示界面" width="96%" />
</p>

---

## 整体架构

主 Agent 负责拆解任务，按需调用三个子 Agent（本地知识库、Tavily 网络搜索、MySQL 只读查询）。单次会话的状态和进度落到 SQLite Checkpointer，跨会话的偏好和项目决策落到 PostgreSQL；修改或删除长期记忆前会挂起图执行，等人工确认后再恢复。

![DeepSearch 系统总体架构](docs/assets/deepsearch-architecture.svg)

---

## 核心实现

### 1. 本地混合检索（`app/rag/`、`app/tools/local_rag_tools.py`）

![本地 RAG 混合检索与降级流程](docs/assets/rag-pipeline.svg)

- **双路召回 + RRF 融合**：同一份语料在 Redis 里同时存向量（HNSW，COSINE 距离）和 `jieba` 分词后的 `bm25_text`（`BM25STD`）。因为两路分数尺度不同，默认用等权 RRF（`k=60`）融合，也支持通过 `RAG_RRF_WEIGHTS` 调整权重，同分按 `chunk_id` 排序保证结果稳定。
- **重排与超时回退**：送入专用 Cross-Encoder 重排取 Top-5，客户端会校验返回条数、索引不越界不重复以及分值在 `[0, 1]` 之间。如果远程重排超时或返回 5xx/429，不直接报错中断，而是自动回退到已经算好的 RRF Top-5，把每条结果标成 `rrf_fallback`，并在工具返回里带上 `degraded: true`。
- **结果边界**：`search_knowledge` 返回 `ok` / `empty` / `error` / `invalid_input` 四种状态，每条证据带稳定的 `[KB:chunk_id]` 引用和截断标记，避免把 Redis 或模型报错说成“知识库里没查到”。

### 2. 双层记忆与人工审批（`app/memory/`、`app/agent/factory.py`、`app/agent/main_agent.py`）

![长期记忆写入决策与图级人工审批流程](docs/assets/memory-hitl-flow.svg)

- **会话工作记忆（SQLite）**：维护当前任务的 `goal`、`summary`、`constraints`、`open_questions`、`evidence_refs`。状态字段用 `OmitFromInput` 拦住外部直接覆盖，工具只能按白名单更新，不能改原始目标和归属信息。
- **跨会话长期记忆（PostgreSQL + `pgvector`）**：按用户级和项目级两个命名空间隔离。写入前先做精确去重，再用 `pgvector` 召回 Top-3 历史记忆，交给关闭 thinking 的独立 Judge 模型输出关系（`duplicate` / `conflict` / `complementary` / `unrelated` / `uncertain`），最后由纯代码规则裁决——只要出现 `conflict` 或 `uncertain` 就拦截待审，不让模型自己覆盖旧结论。
- **改删审批与防重放**：`revise_memory` 和 `forget_memory` 通过 LangGraph 原生 `interrupt_on` 挂起，只开放 `approve` / `reject`（禁用 `edit`，防止审批时改参数，`reject` 必须填理由）。恢复执行前校验用户/项目归属、`checkpoint_id` 和 `interrupt_id`，防止旧快照重放。

### 3. 长对话上下文管理（`app/agent/context_management.py`）

- **保持前缀稳定**：系统提示和工具定义不随轮次改写，动态工作记忆延后到摘要切分后再注入，减少前缀缓存失效。
- **工具原文归档**：保留最近 6 轮的完整工具输出；更早且超过阈值（单条 > 500 tokens、累计待清理 > 20,000 tokens）的结果先写入 `context_history/*.json`，消息里只留路径指针，需要时再通过 `read_file_content` 读回。
- **结构化摘要**：上下文用到预算的 75% 时触发，保留最近 4 轮对话，用 Pydantic 约束输出 8 个固定字段（原始目标、已做决定、已完成、进行中、下一步、引用、错误与修复、用户偏好），并带入下一轮增量合并。
- **进度笔记**：通过 DeepAgents `StateBackend` 维护 `/progress.md`，跟着 Checkpointer 一起持久化。

### 4. 预算限制与容错（`app/agent/recovery.py`、`app/tools/db_tools.py`、`app/utils/`）

- 主 Agent 限制单次模型调用最多 8 次、子任务分派最多 4 次；网络搜索子 Agent 限制模型调用 5 次、搜索 3 次，防止死循环。
- 网络搜索只对超时、断连、HTTP 408/429/5xx 做指数退避重试（最多 2 次），认证或参数错误直接失败；重试耗尽后返回脱敏错误提示，不暴露密钥或原始栈信息。
- MySQL 工具只允许单条只读查询并自动补 `LIMIT`；上传文件限制扩展名白名单、20 MiB 大小以及路径逃逸检查。

---

## 评测与测试

### 检索实测（FinCPRG 中文金融研报留出集）

语料来自 `FinCPRG` 本地子集，过滤掉超过 3,500 字符的极端长文本后保留 **2,973 个段落**；剔除开发调参用的 30 题和 6 道缺正例的题，在剩余 **164 道留出题**（句子级 56、段落级 55、主题级 53，共 243 条正向标注）上做四路对比。模型为 `BAAI/bge-m3`（1024 维）和 `BAAI/bge-reranker-v2-m3`，RRF 常数 `k=60`，两路等权。

**四路对比（窗口 `20 → 10`）**

| 路线 | 候选 Recall | 总体 Recall@5 | Hit@5 | MRR@5 | 句子级 R@5 | 段落级 R@5 | 主题级 R@5 | 均值 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯向量 (`k=20`) | 0.8505 | 0.7698 | 0.7988 | 0.6558 | 0.8393 | 0.9455 | 0.5142 | 167.4 |
| BM25 (`k=20`) | 0.8043 | 0.7510 | 0.7744 | 0.7093 | 0.9286 | 0.9636 | 0.3428 | 6.3 |
| 等权 RRF (`top=10`) | 0.8636 | 0.7875 | 0.8171 | 0.7099 | 0.9107 | 0.9818 | 0.4558 | 173.9 |
| RRF + Rerank (`top=5`) | - | 0.8416 | 0.8780 | 0.8151 | 0.9643 | 1.0000 | 0.5476 | 417.0 |

**候选窗口对比（每路召回 → 送入重排）**

| 窗口配置 | 送排候选 Recall | 最终 Recall@5 | Hit@5 | MRR@5 | 均值 (ms) | P95 (ms) | 重排均值 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `20 → 10` | 0.8636 | 0.8416 | 0.8780 | 0.8151 | 417.0 | 668.6 | 243.1 |
| `20 → 20` | 0.8861 | 0.8367 | 0.8780 | 0.8151 | 617.2 | 917.3 | 390.9 |
| `30 → 30` | 0.8912 | 0.8367 | 0.8780 | 0.8143 | 712.8 | 986.6 | 521.5 |

几点实测观察：
- **两路在不同题型上互补很明显**：句子和段落题带大量数字和实体名，BM25 明显强于纯向量；主题题偏宏观概括，BM25 掉到 `0.3428`，靠向量撑住。合起来加重排后，三层指标全部超过单路，总体 Recall@5 比纯向量高 `7.2%`，MRR@5 高 `15.9%`。
- **默认用 `20 → 10`**：把窗口扩到 `30 → 30` 后，延迟多了近 `300 ms`，等权 RRF@5 反而因为长尾文档双路累加反超掉了将近 3 个点，最终重排前 5 也没有再涨。
- **主题级绝对分数偏低的原因**：抽查了 `Q55482`（非农与美联储）、`Q55427`（生成式 AI）等错题，重排排在最前面的几段内容其实高度相关，只是不在原数据集的 `qrels` 标注里（不完整标注下的假负例）。

### 离线回归测试

所有核心逻辑都有不依赖外网和真实数据库的单元测试（涵盖 RAG 分块/RRF/重排降级、双层记忆状态机、原生中断防重放、上下文归档与摘要、搜索重试、SQL 与上传安全）：

```bash
uv run pytest -q
# 302 passed
```

另外 `scripts/` 下保留了真机验收脚本，覆盖 PostgreSQL + `pgvector` 跨进程读写、真实模型冲突判定、4096 Token 预算下的四阶段上下文压缩与回读，以及 `FinCPRG` / `T2Retrieval` 检索评测。

---

## 目录结构

```text
deepsearch/
├── app/
│   ├── agent/          # 主 Agent 组装、运行入口、上下文管理、重试与子 Agent
│   ├── rag/            # 分块、Embedding、Redis 混合检索、RRF、Rerank
│   ├── memory/         # 工作记忆、长期记忆存储与写入决策
│   ├── tools/          # 知识库、记忆、Tavily、MySQL 与文档工具
│   ├── api/            # FastAPI 服务与 WebSocket 事件推送
│   └── utils/          # 路径检查、上传校验与格式转换
├── docker/             # PostgreSQL (pgvector) 和 MySQL 的 Compose 配置
├── scripts/            # 语料拉取、四路检索评测与端到端验证脚本
├── tests/              # 302 项离线单元与集成测试
└── frontend/           # React 本地演示界面
```

---

## 快速开始

前置依赖：Python 3.12 + `uv`，Redis Stack（支持 RediSearch `HNSW` 与 `BM25STD`），PostgreSQL + `pgvector`（仓库已带 Compose），MySQL（可选）。

```bash
# 1. 安装依赖并准备环境变量
uv sync --frozen
cp .env.example .env

# 2. 启动 PostgreSQL + pgvector
docker compose --env-file .env -f docker/compose.memory.yaml up -d --wait

# 3. 跑一遍本地离线测试
uv run pytest -q
```

在 `.env` 里填好模型接口、Embedding/Rerank Key、Tavily Key、Redis 地址、PostgreSQL 密码和 `AGENT_REVIEW_TOKEN` 后，可以启动本地前后端演示：

```bash
# 后端
uv run uvicorn app.api.server:app --host 127.0.0.1 --port 8000

# 前端（另开终端）
cd frontend && pnpm install --frozen-lockfile && pnpm dev --host 127.0.0.1
```
