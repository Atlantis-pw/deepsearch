import {
  ArrowUpOutlined,
  CheckOutlined,
  LoadingOutlined,
  PaperClipOutlined,
  StopOutlined,
} from "@ant-design/icons";
import { useRef } from "react";
import type { ConnectionState, RunStatus, UploadedItem } from "../types";
export function ChatComposer({
  query,
  setQuery,
  status,
  connection,
  uploading,
  uploaded,
  onUpload,
  onSubmit,
  onCancel,
}: {
  query: string;
  setQuery: (value: string) => void;
  status: RunStatus;
  connection: ConnectionState;
  uploading: boolean;
  uploaded: UploadedItem[];
  onUpload: (files: File[]) => void;
  onSubmit: () => void;
  onCancel: () => void;
}) {
  const fileInput = useRef<HTMLInputElement>(null);
  const busy = status === "running" || status === "cancelling";
  const blocked = busy || status === "review";
  const canSubmit =
    Boolean(query.trim()) &&
    !blocked &&
    !uploading &&
    connection === "connected";
  return (
    <div className="composer-region">
      <div className={`composer-box ${blocked ? "composer-box--busy" : ""}`}>
        {uploaded.length ? (
          <div className="attachment-strip">
            {uploaded.map((item) => (
              <span className="attachment-pill" key={item.uid}>
                <PaperClipOutlined />
                {item.name}
                <CheckOutlined />
              </span>
            ))}
          </div>
        ) : null}
        <textarea
          id="research-query"
          aria-label="研究任务"
          value={query}
          disabled={blocked}
          placeholder={
            status === "review"
              ? "完成右侧的人工审查后，即可继续对话"
              : "提出你的问题，或从一份资料开始…"
          }
          onChange={(event) => {
            setQuery(event.target.value);
            event.target.style.height = "auto";
            event.target.style.height = `${Math.min(event.target.scrollHeight, 190)}px`;
          }}
          onKeyDown={(event) => {
            if (
              event.key === "Enter" &&
              !event.shiftKey &&
              !event.nativeEvent.isComposing
            ) {
              event.preventDefault();
              if (canSubmit) onSubmit();
            }
          }}
        />
        <div className="composer-toolbar">
          <div className="composer-tools">
            <input
              ref={fileInput}
              type="file"
              multiple
              hidden
              accept=".pdf,.md,.txt,.docx,.xlsx,.csv,.json"
              onChange={(event) => {
                onUpload(Array.from(event.target.files ?? []));
                event.target.value = "";
              }}
            />
            <button
              className="attach-button"
              aria-label="上传附件"
              title="上传附件"
              disabled={blocked || uploading}
              onClick={() => fileInput.current?.click()}
            >
              {uploading ? <LoadingOutlined spin /> : <PaperClipOutlined />}
            </button>
            <span className="composer-divider" />
            <span className="composer-mode">
              <span className="status-dot" /> 深度研究
            </span>
          </div>
          <div className="composer-send">
            <span>{busy ? "任务执行中" : "Enter 发送"}</span>
            <button
              className={`send-button ${busy ? "send-button--stop" : ""}`}
              aria-label={busy ? "停止任务" : "发送任务"}
              disabled={busy ? status === "cancelling" : !canSubmit}
              onClick={busy ? onCancel : onSubmit}
            >
              {status === "cancelling" ? (
                <LoadingOutlined spin />
              ) : busy ? (
                <StopOutlined />
              ) : (
                <ArrowUpOutlined />
              )}
            </button>
          </div>
        </div>
      </div>
      <p className="composer-caption">
        重要结论请核对引用来源<span>Shift + Enter 换行</span>
      </p>
    </div>
  );
}
