// 基于原项目的会话 Hook 扩展项目隔离、检查点恢复和人工审查。
import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "../lib/api";
import { WS_BASE_URL } from "../lib/config";
import { createSession, readWorkspace, saveWorkspace } from "../lib/thread";
import { isRecord } from "../types";
import type {
  ChatTurn,
  ConnectionState,
  MonitorMessage,
  OutputFile,
  PendingReview,
  RunStatus,
  SessionRecord,
  TaskState,
} from "../types";
const errorText = (error: unknown) =>
  error instanceof Error ? error.message : "请求失败，请稍后重试";
export function useDeepAgentSession() {
  const [workspace, setWorkspace] = useState(readWorkspace);
  const session =
    workspace.sessions.find((item) => item.id === workspace.activeId) ??
    workspace.sessions[0];
  const [connectionState, setConnectionState] =
    useState<ConnectionState>("connecting");
  const [taskState, setTaskState] = useState<TaskState | null>(null);
  const [files, setFiles] = useState<OutputFile[]>([]);
  const [pending, setPending] = useState<PendingReview | null>(null);
  const [reviewToken, setReviewToken] = useState("");
  const [reviewError, setReviewError] = useState("");
  const [error, setError] = useState("");
  const [isUploading, setUploading] = useState(false);
  const [isResuming, setResuming] = useState(false);
  const activeId = useRef(session.id);
  const socketRef = useRef<WebSocket | null>(null);
  const revisionRef = useRef(0);
  const tokenRef = useRef(reviewToken);
  const pendingRef = useRef(pending);
  const refreshRef = useRef<() => Promise<void>>(async () => {});
  const reviewRef = useRef<() => Promise<void>>(async () => {});
  activeId.current = session.id;
  tokenRef.current = reviewToken;
  pendingRef.current = pending;
  const patchSession = useCallback(
    (id: string, update: (record: SessionRecord) => SessionRecord) => {
      setWorkspace((previous) => ({
        ...previous,
        sessions: previous.sessions.map((item) =>
          item.id === id ? update(item) : item,
        ),
      }));
    },
    [],
  );
  const finishTurn = useCallback(
    (id: string, status: RunStatus, result?: string) => {
      patchSession(id, (record) => ({
        ...record,
        status,
        updatedAt: new Date().toISOString(),
        turns: record.turns.map((turn, index) =>
          index === record.turns.length - 1
            ? { ...turn, status, result: result ?? turn.result }
            : turn,
        ),
      }));
    },
    [patchSession],
  );
  const refreshFiles = useCallback(async () => {
    if (!session.sessionPath) return;
    const id = session.id;
    const result = await api.listSessionFiles(session.sessionPath);
    if (activeId.current === id) setFiles(result);
  }, [session.id, session.sessionPath]);
  const refreshReview = useCallback(async () => {
    if (!reviewToken.trim()) {
      setReviewError("请输入审核口令，再读取待审操作。");
      return;
    }
    const id = session.id;
    const revision = revisionRef.current;
    try {
      const result = await api.readInterrupts(
        id,
        session.projectId,
        reviewToken.trim(),
      );
      if (activeId.current !== id || revision !== revisionRef.current) return;
      setPending(result);
      setReviewError("");
      if (result.interrupts.length) finishTurn(id, "review");
    } catch (cause) {
      if (activeId.current === id && revision === revisionRef.current)
        setReviewError(errorText(cause));
    }
  }, [reviewToken, session.id, session.projectId, finishTurn]);
  reviewRef.current = refreshReview;
  const refreshState = useCallback(async () => {
    const id = session.id;
    const revision = revisionRef.current;
    try {
      const result = await api.readTaskState(id, session.projectId);
      if (activeId.current !== id || revision !== revisionRef.current) return;
      setTaskState(result);
      patchSession(id, (record) => {
        const status: RunStatus =
          result.status === "idle" &&
          ["cancelled", "error"].includes(record.status)
            ? record.status
            : result.status;
        const turns = [...record.turns];
        if (turns.length === 0 && result.answer) {
          turns.push({
            id: crypto.randomUUID(),
            content: result.working_memory.goal,
            result: result.answer,
            status: "completed",
            timestamp: record.updatedAt,
          });
        } else if (turns.length) {
          const last = turns[turns.length - 1];
          if (
            result.answer &&
            (!last.result ||
              ["running", "cancelling", "review"].includes(last.status))
          ) {
            turns[turns.length - 1] = {
              ...last,
              status: "completed",
              result: result.answer,
            };
          }
        }
        if (
          turns.length &&
          ["running", "cancelling", "review"].includes(
            turns[turns.length - 1].status,
          )
        ) {
          turns[turns.length - 1] = { ...turns[turns.length - 1], status };
        }
        return {
          ...record,
          status,
          turns,
          sessionPath: result.session_path ?? record.sessionPath,
        };
      });
      if (
        result.status === "review" &&
        tokenRef.current &&
        pendingRef.current?.checkpoint_id !== result.checkpoint_id
      ) {
        void reviewRef.current();
      }
    } catch (cause) {
      if (activeId.current !== id || revision !== revisionRef.current) return;
      if (cause instanceof api.ApiError && cause.status === 409) {
        patchSession(id, (record) => ({
          ...record,
          status: record.status === "cancelling" ? "cancelling" : "running",
        }));
      } else if (cause instanceof api.ApiError && cause.status === 404) {
        setTaskState(null);
        patchSession(id, (record) => ({
          ...record,
          status: ["error", "cancelled"].includes(record.status)
            ? record.status
            : "idle",
          turns: record.turns.map((turn) =>
            ["running", "cancelling", "review"].includes(turn.status)
              ? { ...turn, status: "idle" }
              : turn,
          ),
        }));
      } else setError(errorText(cause));
    }
  }, [session.id, session.projectId, patchSession]);
  refreshRef.current = refreshState;
  useEffect(() => {
    saveWorkspace(workspace.sessions, workspace.activeId);
  }, [workspace]);
  useEffect(() => {
    const id = session.id;
    let disposed = false;
    let socket: WebSocket | null = null;
    let reconnect: number | undefined;
    let heartbeat: number | undefined;
    let attempts = 0;
    setTaskState(null);
    setFiles([]);
    setPending(null);
    setError("");
    setReviewError("");
    setUploading(false);
    setResuming(false);
    function connect() {
      if (disposed) return;
      setConnectionState(attempts ? "reconnecting" : "connecting");
      socket = new WebSocket(`${WS_BASE_URL}/ws/${encodeURIComponent(id)}`);
      socketRef.current = socket;
      const current = socket;
      current.onopen = () => {
        if (disposed || socketRef.current !== current) return;
        attempts = 0;
        setConnectionState("connected");
        setError("");
        void refreshRef.current();
        heartbeat = window.setInterval(() => {
          if (current.readyState === WebSocket.OPEN) current.send("ping");
        }, 25000);
      };
      current.onmessage = (event) => {
        if (
          disposed ||
          activeId.current !== id ||
          socketRef.current !== current
        )
          return;
        try {
          const value: unknown = JSON.parse(event.data);
          if (
            !isRecord(value) ||
            value.type !== "monitor_event" ||
            typeof value.event !== "string"
          )
            return;
          const payload: MonitorMessage = {
            type: "monitor_event",
            event: value.event,
            message: typeof value.message === "string" ? value.message : "",
            data: isRecord(value.data) ? value.data : {},
            timestamp:
              typeof value.timestamp === "string"
                ? value.timestamp
                : new Date().toISOString(),
          };
          patchSession(id, (record) => ({
            ...record,
            events: [...record.events, payload].slice(-160),
          }));
          if (
            payload.event === "session_created" &&
            typeof payload.data.path === "string"
          ) {
            patchSession(id, (record) => ({
              ...record,
              sessionPath: payload.data.path as string,
            }));
          }
          if (payload.event === "task_result") {
            revisionRef.current += 1;
            finishTurn(
              id,
              "completed",
              typeof payload.data.result === "string"
                ? payload.data.result
                : payload.message,
            );
            void refreshRef.current();
          }
          if (payload.event === "task_cancelled") finishTurn(id, "cancelled");
          if (payload.event === "error") {
            setError(payload.message);
            finishTurn(id, "error");
          }
          if (payload.event === "task_interrupted") {
            revisionRef.current += 1;
            finishTurn(id, "review");
            if (Array.isArray(payload.data.interrupts)) {
              const interrupts = payload.data.interrupts
                .filter(
                  (
                    item,
                  ): item is {
                    id: string;
                    value: unknown;
                  } => isRecord(item) && typeof item.id === "string",
                )
                .map((item) => ({ id: item.id, value: item.value }));
              setPending({
                thread_id: id,
                checkpoint_id:
                  typeof payload.data.checkpoint_id === "string"
                    ? payload.data.checkpoint_id
                    : null,
                interrupts,
              });
            }
            if (tokenRef.current)
              window.setTimeout(() => {
                if (!disposed) void reviewRef.current();
              }, 700);
          }
        } catch {
          setError("收到无法识别的执行消息，请刷新会话状态。");
        }
      };
      current.onerror = () => {
        if (!disposed) setError("暂时无法连接后端，请确认服务已启动。");
      };
      current.onclose = () => {
        window.clearInterval(heartbeat);
        if (disposed) return;
        setConnectionState("reconnecting");
        attempts += 1;
        reconnect = window.setTimeout(
          connect,
          Math.min(1000 * 2 ** (attempts - 1), 10000),
        );
      };
    }
    connect();
    return () => {
      disposed = true;
      window.clearTimeout(reconnect);
      window.clearInterval(heartbeat);
      socket?.close();
    };
  }, [session.id, patchSession, finishTurn]);
  useEffect(() => {
    if (!["running", "cancelling", "review"].includes(session.status)) return;
    const timer = window.setInterval(() => void refreshRef.current(), 1800);
    return () => window.clearInterval(timer);
  }, [session.status, session.id]);
  useEffect(() => {
    void refreshFiles().catch((cause) => setError(errorText(cause)));
  }, [refreshFiles, session.status]);
  function newSession(projectId = session.projectId) {
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(projectId))
      throw new Error("项目标识使用 1–64 位英文、数字、下划线或连字符。");
    const next = createSession(projectId);
    setWorkspace((previous) => ({
      sessions: [next, ...previous.sessions],
      activeId: next.id,
    }));
  }
  async function submitTask(query: string) {
    const clean = query.trim();
    if (!clean) return;
    if (["running", "cancelling", "review"].includes(session.status))
      throw new Error("请先完成或停止当前任务。");
    if (socketRef.current?.readyState !== WebSocket.OPEN)
      throw new Error("等待实时连接建立后再发送。");
    const id = session.id;
    revisionRef.current += 1;
    const turn: ChatTurn = {
      id: crypto.randomUUID(),
      content: clean,
      result: "",
      status: "running",
      timestamp: new Date().toISOString(),
    };
    patchSession(id, (record) => ({
      ...record,
      status: "running",
      turns: [...record.turns, turn],
      title: record.turns.length ? record.title : clean.slice(0, 28),
      updatedAt: turn.timestamp,
    }));
    setError("");
    try {
      await api.startTask(clean, id, session.projectId);
    } catch (cause) {
      finishTurn(id, "error", errorText(cause));
      throw cause;
    }
  }
  async function cancelCurrentTask() {
    const id = session.id;
    patchSession(id, (record) => ({ ...record, status: "cancelling" }));
    try {
      const result = await api.cancelTask(id);
      if (result.status === "cancelled") finishTurn(id, "cancelled");
    } catch (cause) {
      if (cause instanceof api.ApiError && cause.status === 404) {
        void refreshRef.current();
        return;
      }
      patchSession(id, (record) => ({ ...record, status: "running" }));
      throw cause;
    }
  }
  async function uploadFiles(items: File[]) {
    if (!items.length) return;
    const id = session.id;
    setUploading(true);
    try {
      const result = await api.uploadSessionFiles(items, id);
      patchSession(id, (record) => ({
        ...record,
        uploaded: [
          ...record.uploaded.filter(
            (item) => !result.files.includes(item.name),
          ),
          ...items
            .filter((item) => result.files.includes(item.name))
            .map((item) => ({
              uid: crypto.randomUUID(),
              name: item.name,
              size: item.size,
            })),
        ],
      }));
    } finally {
      if (activeId.current === id) setUploading(false);
    }
  }
  async function submitReview(interruptId: string, value: unknown) {
    if (!reviewToken.trim()) throw new Error("请先填写审核口令。");
    if (!pending?.checkpoint_id)
      throw new Error("请刷新待审操作，取得最新检查点。");
    const id = session.id;
    revisionRef.current += 1;
    setResuming(true);
    setReviewError("");
    try {
      await api.resumeTask(
        id,
        session.projectId,
        reviewToken.trim(),
        pending.checkpoint_id,
        interruptId,
        value,
      );
      if (activeId.current === id) {
        setPending(null);
        patchSession(id, (record) => ({
          ...record,
          status: record.status === "review" ? "running" : record.status,
          turns: record.turns.map((turn, index) =>
            index === record.turns.length - 1 && turn.status === "review"
              ? { ...turn, status: "running" }
              : turn,
          ),
        }));
      }
    } catch (cause) {
      if (activeId.current === id) {
        setReviewError(errorText(cause));
      }
      throw cause;
    } finally {
      if (activeId.current === id) setResuming(false);
    }
  }
  return {
    session,
    sessions: workspace.sessions,
    connectionState,
    taskState,
    files,
    pending,
    reviewToken,
    setReviewToken,
    reviewError,
    error,
    isUploading,
    isResuming,
    newSession,
    selectSession: (id: string) =>
      setWorkspace((previous) => ({ ...previous, activeId: id })),
    submitTask,
    cancelCurrentTask,
    uploadFiles,
    refreshFiles,
    refreshState,
    refreshReview,
    submitReview,
    dismissError: () => setError(""),
  };
}
