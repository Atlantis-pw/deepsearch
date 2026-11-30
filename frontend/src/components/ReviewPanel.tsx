import { SafetyCertificateOutlined } from "@ant-design/icons";
import { useState } from "react";
import { isApprovalPayload } from "../types";
import type { PendingInterrupt, ReviewDecision } from "../types";
const toolLabels: Record<string, string> = {
  revise_memory: "修改长期记忆",
  forget_memory: "删除长期记忆",
};
export function ReviewPanel({
  interrupt,
  hasCheckpoint,
  token,
  setToken,
  error,
  busy,
  onRefresh,
  onSubmit,
}: {
  interrupt: PendingInterrupt | undefined;
  hasCheckpoint: boolean;
  token: string;
  setToken: (value: string) => void;
  error: string;
  busy: boolean;
  onRefresh: () => void;
  onSubmit: (id: string, value: unknown) => void;
}) {
  const payload = interrupt?.value;
  const approval = isApprovalPayload(payload) ? payload : null;
  const [choices, setChoices] = useState<Record<number, "approve" | "reject">>(
    {},
  );
  const [reasons, setReasons] = useState<Record<number, string>>({});
  const [reply, setReply] = useState("");
  const [localError, setLocalError] = useState("");
  const choiceFor = (index: number): "approve" | "reject" =>
    choices[index] ??
    (approval?.review_configs[index].allowed_decisions.includes("approve")
      ? "approve"
      : "reject");
  function submit() {
    if (!interrupt) return;
    setLocalError("");
    if (approval) {
      const decisions: ReviewDecision[] = [];
      for (let index = 0; index < approval.action_requests.length; index += 1) {
        const decision = choiceFor(index);
        if (
          !approval.review_configs[index].allowed_decisions.includes(decision)
        ) {
          setLocalError("当前操作不支持所选决定，请刷新后查看。");
          return;
        }
        if (decision === "reject" && !reasons[index]?.trim()) {
          setLocalError("请填写拒绝原因。");
          return;
        }
        decisions.push(
          decision === "approve"
            ? { type: "approve" }
            : { type: "reject", message: reasons[index].trim() },
        );
      }
      onSubmit(interrupt.id, { decisions });
    } else {
      try {
        onSubmit(interrupt.id, JSON.parse(reply));
      } catch {
        setLocalError('请输入有效 JSON，例如 "继续执行"。');
      }
    }
  }
  const aligned =
    !approval ||
    approval.action_requests.every(
      (action, index) =>
        action.name === approval.review_configs[index].action_name,
    );
  return (
    <section className="review-panel" aria-label="人工审查">
      <div className="review-heading">
        <SafetyCertificateOutlined />
        <div>
          <strong>需要你的确认</strong>
          <span>任务已暂停，审查后继续执行</span>
        </div>
      </div>
      {!interrupt ? (
        <p>填写审核口令，读取当前会话的待审操作。</p>
      ) : approval ? (
        approval.action_requests.map((action, index) => (
          <div className="review-action" key={`${action.name}-${index}`}>
            <div className="review-action-name">
              <span>{String(index + 1).padStart(2, "0")}</span>
              <strong>{toolLabels[action.name] ?? action.name}</strong>
            </div>
            {action.description ? <p>{action.description}</p> : null}
            <pre>{JSON.stringify(action.args, null, 2)}</pre>
            <label className="field-label">
              审查决定
              <select
                aria-label={`操作 ${index + 1} 的审查决定`}
                value={choiceFor(index)}
                onChange={(event) =>
                  setChoices((previous) => ({
                    ...previous,
                    [index]: event.target.value as "approve" | "reject",
                  }))
                }
              >
                {approval.review_configs[index].allowed_decisions.includes(
                  "approve",
                ) ? (
                  <option value="approve">批准这项操作</option>
                ) : null}
                {approval.review_configs[index].allowed_decisions.includes(
                  "reject",
                ) ? (
                  <option value="reject">拒绝这项操作</option>
                ) : null}
              </select>
            </label>
            {choiceFor(index) === "reject" ? (
              <label className="field-label">
                拒绝原因
                <textarea
                  aria-label={`操作 ${index + 1} 的拒绝原因`}
                  value={reasons[index] ?? ""}
                  onChange={(event) =>
                    setReasons((previous) => ({
                      ...previous,
                      [index]: event.target.value,
                    }))
                  }
                  placeholder="说明需要修改的地方"
                />
              </label>
            ) : null}
          </div>
        ))
      ) : (
        <>
          <pre className="interrupt-value">
            {JSON.stringify(payload, null, 2)}
          </pre>
          <label className="field-label">
            继续执行所需的输入
            <textarea
              aria-label="中断回复 JSON"
              value={reply}
              onChange={(event) => setReply(event.target.value)}
              placeholder={'例如 "继续执行"'}
            />
          </label>
        </>
      )}
      <label className="field-label">
        审核口令
        <input
          type="password"
          autoComplete="off"
          aria-label="审核口令"
          value={token}
          onChange={(event) => setToken(event.target.value)}
          placeholder="输入服务端配置的审核口令"
        />
      </label>
      {error || localError || !aligned ? (
        <p className="error-text" role="alert">
          {localError || error || "审查操作与配置不一致，请刷新。"}
        </p>
      ) : null}
      <div className="review-buttons">
        <button className="secondary-button" onClick={onRefresh}>
          刷新待审操作
        </button>
        <button
          className="primary-button"
          disabled={
            !token.trim() || !interrupt || !hasCheckpoint || busy || !aligned
          }
          onClick={submit}
        >
          {busy ? "正在提交…" : "提交审查并继续"}
        </button>
      </div>
    </section>
  );
}
