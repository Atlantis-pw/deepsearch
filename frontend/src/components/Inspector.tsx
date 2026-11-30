import {
  CheckCircleOutlined,
  ClockCircleOutlined,
  CopyOutlined,
  LoadingOutlined,
  ReloadOutlined,
  SafetyCertificateOutlined,
  ToolOutlined,
} from "@ant-design/icons";
import { useMemo, useState } from "react";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { FileDock } from "./FileDock";
import { ReviewPanel } from "./ReviewPanel";
import { isRecord } from "../types";
import type {
  MonitorMessage,
  OutputFile,
  PendingReview,
  RunStatus,
  TaskState,
} from "../types";
const number = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) && value >= 0
    ? value
    : null;
const fmt = (value: number | null) =>
  value === null ? "—" : value.toLocaleString("zh-CN");
const statusLabels: Record<RunStatus, string> = {
  idle: "就绪",
  running: "执行中",
  cancelling: "停止中",
  review: "等待审查",
  completed: "已完成",
  cancelled: "已停止",
  error: "执行异常",
};
function UsagePanel({ events }: { events: MonitorMessage[] }) {
  const stats = useMemo(() => {
    const calls = new Map<string, Record<string, unknown>>();
    let context: Record<string, unknown> | null = null;
    events.forEach((event, index) => {
      if (event.event === "model_usage" && isRecord(event.data.actual))
        calls.set(
          typeof event.data.call_id === "string"
            ? event.data.call_id
            : String(index),
          event.data.actual,
        );
      if (
        event.event === "context_usage" &&
        isRecord(event.data.estimated_input)
      )
        context = event.data.estimated_input;
    });
    const values = [...calls.values()];
    const sumKnown = (key: string) => {
      const counts = values
        .map((value) => number(value[key]))
        .filter((value): value is number => value !== null);
      return counts.length ? counts.reduce((a, b) => a + b, 0) : null;
    };
    const cached = values.filter(
      (value) =>
        number(value.input_tokens) !== null &&
        number(value.cached_input_tokens) !== null &&
        Number(value.input_tokens) > 0,
    );
    const input = cached.reduce(
      (sum, value) => sum + Number(value.input_tokens),
      0,
    );
    const hit = cached.reduce(
      (sum, value) => sum + Number(value.cached_input_tokens),
      0,
    );
    return {
      input: sumKnown("input_tokens"),
      output: sumKnown("output_tokens"),
      calls: values.length,
      cacheRatio: input ? hit / input : null,
      context: context as Record<string, unknown> | null,
    };
  }, [events]);
  const fields: [string, string][] = [
    ["system_tokens", "系统规则"],
    ["tool_schema_tokens", "工具定义"],
    ["summary_tokens", "对话摘要"],
    ["older_tokens", "较早对话"],
    ["recent_tokens", "近期原文"],
    ["working_memory_tokens", "工作记忆"],
  ];
  const total = stats.context ? number(stats.context.total_tokens) : null;
  return (
    <section className="usage-panel">
      <div className="section-heading">
        <h3>上下文与用量</h3>
        <span>已记录调用</span>
      </div>
      <div className="usage-grid">
        <div>
          <span>输入 tokens</span>
          <strong>{fmt(stats.input)}</strong>
        </div>
        <div>
          <span>输出 tokens</span>
          <strong>{fmt(stats.output)}</strong>
        </div>
        <div>
          <span title="按服务商已返回缓存数据的调用计算">缓存命中率</span>
          <strong>
            {stats.cacheRatio === null
              ? "—"
              : `${(stats.cacheRatio * 100).toFixed(1)}%`}
          </strong>
        </div>
        <div>
          <span>模型调用</span>
          <strong>
            {stats.calls}
            <small> 次</small>
          </strong>
        </div>
      </div>
      <div className="token-heading">
        <span>最近一次输入估算</span>
        <strong>
          {fmt(total)} <small>tokens</small>
        </strong>
      </div>
      <div className="token-bars">
        {fields.map(([key, label], index) => {
          const count = stats.context ? number(stats.context[key]) : null;
          return (
            <div className="token-row" key={key}>
              <div>
                <span>
                  <i style={{ background: `var(--token-${index})` }} />
                  {label}
                </span>
                <span>{fmt(count)}</span>
              </div>
              <div className="token-track">
                <span
                  style={{
                    width: `${total && count !== null ? Math.min(100, (count / total) * 100) : 0}%`,
                    background: `var(--token-${index})`,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
      <p className="micro-copy">
        估算用于观察上下文分布，实际用量由模型服务返回。
      </p>
    </section>
  );
}
export function Inspector({
  status,
  events,
  state,
  files,
  pending,
  reviewToken,
  setReviewToken,
  reviewError,
  resuming,
  onRefresh,
  onRefreshFiles,
  onRefreshReview,
  onReview,
  tab,
  setTab,
}: {
  status: RunStatus;
  events: MonitorMessage[];
  state: TaskState | null;
  files: OutputFile[];
  pending: PendingReview | null;
  reviewToken: string;
  setReviewToken: (value: string) => void;
  reviewError: string;
  resuming: boolean;
  onRefresh: () => void;
  onRefreshFiles: () => void;
  onRefreshReview: () => void;
  onReview: (id: string, value: unknown) => void;
  tab: string;
  setTab: (value: string) => void;
}) {
  const [selectedInterrupt, setSelectedInterrupt] = useState(0);
  const index = Math.min(
    selectedInterrupt,
    Math.max(0, (pending?.interrupts.length ?? 1) - 1),
  );
  const interrupt = pending?.interrupts[index];
  const timeline = events
    .filter(
      (event) =>
        !["context_usage", "model_usage", "session_created"].includes(
          event.event,
        ),
    )
    .slice(-16);
  const memory = state?.working_memory;
  return (
    <aside className="inspector" aria-label="研究工作区">
      <div className="inspector-heading">
        <div>
          <span className="panel-eyebrow">WORKSPACE</span>
          <h2>研究工作区</h2>
        </div>
        <button
          className="icon-button"
          aria-label="刷新工作区"
          title="刷新工作区"
          onClick={onRefresh}
        >
          <ReloadOutlined />
        </button>
      </div>
      <div className="inspector-status">
        <span
          className={`status-dot ${status === "review" ? "status-dot--amber" : status === "running" ? "status-dot--pulse" : ""}`}
        />
        <span>{statusLabels[status]}</span>
        <span className="checkpoint-label">会话检查点</span>
      </div>
      {status === "review" ? (
        <div className="review-container">
          {(pending?.interrupts.length ?? 0) > 1 ? (
            <label className="field-label">
              待处理中断
              <select
                value={index}
                onChange={(event) =>
                  setSelectedInterrupt(Number(event.target.value))
                }
              >
                {pending?.interrupts.map((item, position) => (
                  <option value={position} key={item.id}>
                    操作组 {position + 1}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
          <ReviewPanel
            key={`${interrupt?.id}-${pending?.checkpoint_id}`}
            interrupt={interrupt}
            hasCheckpoint={Boolean(pending?.checkpoint_id)}
            token={reviewToken}
            setToken={setReviewToken}
            error={reviewError}
            busy={resuming}
            onRefresh={onRefreshReview}
            onSubmit={onReview}
          />
        </div>
      ) : null}
      <div className="inspector-tabs" role="tablist" aria-label="工作区内容">
        {[
          ["activity", "执行"],
          ["memory", "记忆"],
          ["files", "文件"],
        ].map(([id, label]) => (
          <button
            role="tab"
            aria-selected={tab === id}
            className={tab === id ? "active" : ""}
            onClick={() => setTab(id)}
            key={id}
          >
            {label}
            {id === "files" && files.length ? (
              <span>{files.length}</span>
            ) : null}
          </button>
        ))}
      </div>
      <div className="inspector-content" role="tabpanel">
        {tab === "activity" ? (
          <>
            <UsagePanel events={events} />
            <section className="timeline-panel">
              <div className="section-heading">
                <h3>执行轨迹</h3>
                <span>
                  {timeline.length ? `${timeline.length} 条记录` : "等待任务"}
                </span>
              </div>
              {timeline.length ? (
                <ol className="timeline">
                  {timeline.map((event, position) => (
                    <li key={`${event.timestamp}-${position}`}>
                      <span
                        className={`timeline-icon ${event.event === "error" ? "timeline-icon--error" : ""}`}
                      >
                        {event.event === "tool_start" ? (
                          <ToolOutlined />
                        ) : event.event === "task_result" ? (
                          <CheckCircleOutlined />
                        ) : event.event === "task_interrupted" ? (
                          <SafetyCertificateOutlined />
                        ) : (
                          <ClockCircleOutlined />
                        )}
                      </span>
                      <div>
                        <strong>{event.message}</strong>
                        <time>
                          {new Date(event.timestamp).toLocaleTimeString(
                            "zh-CN",
                            {
                              hour: "2-digit",
                              minute: "2-digit",
                              second: "2-digit",
                            },
                          )}
                        </time>
                      </div>
                    </li>
                  ))}
                </ol>
              ) : (
                <div className="panel-empty">
                  <div className="empty-orbit">
                    <ClockCircleOutlined />
                  </div>
                  <p>每一步研究，都有迹可循</p>
                  <span>工具调用与执行结果会显示在这里</span>
                </div>
              )}
            </section>
          </>
        ) : null}
        {tab === "memory" ? (
          <div className="memory-panel">
            <div className="section-heading">
              <h3>工作记忆</h3>
              {status === "running" ? (
                <LoadingOutlined spin />
              ) : (
                <span>检查点快照</span>
              )}
            </div>
            {memory ? (
              <>
                <div className="memory-goal">
                  <span>原始任务</span>
                  <p>{memory.goal}</p>
                </div>
                {memory.summary ? (
                  <div className="memory-block">
                    <h4>当前摘要</h4>
                    <p>{memory.summary}</p>
                  </div>
                ) : null}
                {[
                  ["已确认约束", memory.constraints],
                  ["待解决问题", memory.open_questions],
                  ["证据引用", memory.evidence_refs],
                ].map(([title, values]) =>
                  (values as string[]).length ? (
                    <div className="memory-block" key={title as string}>
                      <h4>{title as string}</h4>
                      <ul>
                        {(values as string[]).map((value, i) => (
                          <li key={i}>{value}</li>
                        ))}
                      </ul>
                    </div>
                  ) : null,
                )}
                {state?.todos.length ? (
                  <div className="memory-block">
                    <h4>任务进度</h4>
                    <ul className="todo-list">
                      {state.todos.map((todo, i) => (
                        <li key={i}>
                          <span
                            className={
                              todo.status === "completed" ? "todo-done" : ""
                            }
                          >
                            {todo.status === "completed" ? (
                              <CheckCircleOutlined />
                            ) : (
                              <ClockCircleOutlined />
                            )}
                          </span>
                          {todo.content}
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : null}
              </>
            ) : (
              <p className="panel-help">
                运行任务后，这里会显示保存的目标、约束与进展。
              </p>
            )}
            <div className="note-heading">
              <div>
                <h3>会话进度笔记</h3>
                <code>progress.md</code>
              </div>
              {state?.progress_note ? (
                <button
                  className="icon-button"
                  title="复制进度笔记"
                  aria-label="复制进度笔记"
                  onClick={() =>
                    void navigator.clipboard
                      .writeText(state.progress_note ?? "")
                      .catch(() => {})
                  }
                >
                  <CopyOutlined />
                </button>
              ) : null}
            </div>
            {state?.progress_note ? (
              <MarkdownRenderer content={state.progress_note} />
            ) : (
              <p className="panel-help">
                让 Agent“记录当前进度”，关键决策和下一步会随会话保存。
              </p>
            )}
          </div>
        ) : null}
        {tab === "files" ? (
          <FileDock files={files} onRefresh={onRefreshFiles} />
        ) : null}
      </div>
    </aside>
  );
}
