import { isRecord } from "../types";
import type { SessionRecord } from "../types";
const STORAGE_KEY = "deepsearch.workspace.v1";
export function createSession(projectId: string): SessionRecord {
  return {
    id: crypto.randomUUID(),
    projectId,
    title: "新的研究",
    updatedAt: new Date().toISOString(),
    status: "idle",
    turns: [],
    events: [],
    sessionPath: "",
    uploaded: [],
  };
}
export function readWorkspace(): {
  sessions: SessionRecord[];
  activeId: string;
} {
  try {
    const value = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null");
    if (value && Array.isArray(value.sessions)) {
      const statuses = [
        "idle",
        "running",
        "cancelling",
        "review",
        "completed",
        "cancelled",
        "error",
      ];
      const sessions: SessionRecord[] = value.sessions
        .filter(
          (item: unknown) =>
            isRecord(item) &&
            typeof item.id === "string" &&
            /^[A-Za-z0-9_-]{1,128}$/.test(item.id) &&
            typeof item.projectId === "string" &&
            /^[A-Za-z0-9_-]{1,64}$/.test(item.projectId) &&
            Array.isArray(item.turns) &&
            Array.isArray(item.events),
        )
        .map((item: SessionRecord) => ({
          ...item,
          title: typeof item.title === "string" ? item.title : "新的研究",
          updatedAt:
            typeof item.updatedAt === "string"
              ? item.updatedAt
              : new Date().toISOString(),
          status: statuses.includes(item.status) ? item.status : "idle",
          sessionPath:
            typeof item.sessionPath === "string" ? item.sessionPath : "",
          uploaded: Array.isArray(item.uploaded)
            ? item.uploaded.filter(
                (value) => isRecord(value) && typeof value.name === "string",
              )
            : [],
          turns: item.turns.filter(
            (turn) =>
              isRecord(turn) &&
              typeof turn.id === "string" &&
              typeof turn.content === "string" &&
              typeof turn.result === "string" &&
              statuses.includes(turn.status),
          ),
          events: item.events.filter(
            (event) =>
              isRecord(event) &&
              typeof event.event === "string" &&
              typeof event.message === "string" &&
              typeof event.timestamp === "string" &&
              isRecord(event.data),
          ),
        }));
      if (sessions.length)
        return {
          sessions,
          activeId: sessions.some(
            (item: SessionRecord) => item.id === value.activeId,
          )
            ? value.activeId
            : sessions[0].id,
        };
    }
  } catch {
    /* 浏览器存储不可用时，使用当前页面中的会话。 */
  }
  const session = createSession("deepsearch");
  return { sessions: [session], activeId: session.id };
}
export function saveWorkspace(sessions: SessionRecord[], activeId: string) {
  try {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        activeId,
        sessions: sessions.slice(0, 30).map((session) => ({
          ...session,
          turns: session.turns.slice(-40),
          events: session.events.slice(-100),
        })),
      }),
    );
  } catch {
    /* 存储配额不足时，继续保留当前页面中的数据。 */
  }
}
