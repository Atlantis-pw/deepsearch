import {
  BulbOutlined,
  DatabaseOutlined,
  FileSearchOutlined,
  GlobalOutlined,
  SafetyCertificateOutlined,
} from "@ant-design/icons";
import { useEffect, useRef } from "react";
import type { ChatTurn } from "../types";
import { MarkdownRenderer } from "./MarkdownRenderer";
const examples = [
  {
    icon: <FileSearchOutlined />,
    title: "向知识库提问",
    detail: "检索已有资料，让每个结论有据可查",
    prompt:
      "请从本地知识库检索有关人工智能的资料，总结主要观点，并附上支持结论的证据引用。",
  },
  {
    icon: <GlobalOutlined />,
    title: "展开一次调研",
    detail: "搜索、比较，将多方信息串联成答案",
    prompt:
      "请研究 AI Agent 在企业知识管理中的应用进展，比较几种做法，并给出可靠的来源链接。",
  },
  {
    icon: <DatabaseOutlined />,
    title: "接着上次的进度",
    detail: "回顾当前项目的偏好、事实与决策",
    prompt: "请回顾当前项目已保存的长期记忆，整理已确认的偏好、事实和决策。",
  },
  {
    icon: <BulbOutlined />,
    title: "读懂一份文件",
    detail: "上传文档，梳理结论与待确认的问题",
    prompt: "请分析我上传的文件，提炼核心结论、关键数据和待确认的问题。",
  },
];
export function ConversationThread({
  turns,
  onUseExample,
  onOpenReview,
}: {
  turns: ChatTurn[];
  onUseExample: (value: string) => void;
  onOpenReview: () => void;
}) {
  const bottom = useRef<HTMLDivElement>(null);
  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns]);
  if (!turns.length)
    return (
      <div className="welcome">
        <div className="welcome-eyebrow">
          <span className="tiny-line" /> 为每一次探索，留下依据
        </div>
        <h1>
          开始你的下一次研究<span>。</span>
        </h1>
        <p className="welcome-description">
          从知识库到公开网络，从一个问题到一份结论。
          <br />
          让资料、思路和项目记忆在这里连起来。
        </p>
        <div className="example-grid">
          {examples.map((example) => (
            <button
              className="example-card"
              key={example.title}
              onClick={() => onUseExample(example.prompt)}
            >
              <span className="example-icon">{example.icon}</span>
              <strong>
                {example.title}
                <span className="example-arrow">↗</span>
              </strong>
              <span>{example.detail}</span>
            </button>
          ))}
        </div>
        <div className="welcome-footnote">
          <span /> 混合检索 <i /> 项目记忆 <i /> 可审查执行
        </div>
      </div>
    );
  return (
    <div className="conversation" aria-label="研究对话" aria-live="polite">
      {turns.map((turn) => (
        <article className="turn" key={turn.id}>
          <div className="user-message">
            <div>{turn.content}</div>
            <span>你</span>
          </div>
          <div className="assistant-message">
            <div className="assistant-avatar">
              D<span />
            </div>
            <div className="assistant-body">
              <div className="message-author">
                DeepSearch{" "}
                <span>
                  {new Date(turn.timestamp).toLocaleTimeString("zh-CN", {
                    hour: "2-digit",
                    minute: "2-digit",
                  })}
                </span>
              </div>
              {turn.result ? <MarkdownRenderer content={turn.result} /> : null}
              {["running", "cancelling"].includes(turn.status) &&
              !turn.result ? (
                <div className="thinking">
                  <span>
                    <i />
                    <i />
                    <i />
                  </span>
                  {turn.status === "cancelling"
                    ? "正在结束当前执行"
                    : "正在处理你的任务"}
                </div>
              ) : null}
              {turn.status === "review" ? (
                <button className="review-inline" onClick={onOpenReview}>
                  <SafetyCertificateOutlined /> 有操作需要你审查{" "}
                  <span>查看操作 →</span>
                </button>
              ) : null}
              {turn.status === "cancelled" ? (
                <p className="message-status">任务已停止</p>
              ) : null}
              {turn.status === "idle" && !turn.result ? (
                <p className="message-status">当前执行已结束，可继续提问。</p>
              ) : null}
              {turn.status === "error" && !turn.result ? (
                <p className="message-status error-text">
                  执行遇到问题，请查看提示后重试。
                </p>
              ) : null}
            </div>
          </div>
        </article>
      ))}
      <div ref={bottom} />
    </div>
  );
}
