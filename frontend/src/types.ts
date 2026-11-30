export type ConnectionState =
  | "connecting"
  | "connected"
  | "reconnecting"
  | "closed";
export type RunStatus =
  | "idle"
  | "running"
  | "cancelling"
  | "review"
  | "completed"
  | "cancelled"
  | "error";
export interface MonitorMessage {
  type: "monitor_event";
  event: string;
  message: string;
  data: Record<string, unknown>;
  timestamp: string;
}
export interface OutputFile {
  name: string;
  type: string;
  path: string;
  size: number;
  mtime: number;
}
export interface UploadedItem {
  uid: string;
  name: string;
  size: number;
}
export interface ChatTurn {
  id: string;
  content: string;
  result: string;
  status: RunStatus;
  timestamp: string;
}
export interface SessionRecord {
  id: string;
  projectId: string;
  title: string;
  updatedAt: string;
  status: RunStatus;
  turns: ChatTurn[];
  events: MonitorMessage[];
  sessionPath: string;
  uploaded: UploadedItem[];
}
export interface WorkingMemory {
  goal: string;
  summary: string;
  constraints: string[];
  open_questions: string[];
  evidence_refs: string[];
}
export interface TaskState {
  thread_id: string;
  status: "idle" | "review" | "completed";
  checkpoint_id: string | null;
  working_memory: WorkingMemory;
  progress_note: string | null;
  todos: {
    content: string;
    status: string;
  }[];
  answer: string | null;
  session_path: string | null;
}
export interface PendingInterrupt {
  id: string;
  value: unknown;
}
export interface PendingReview {
  thread_id: string;
  checkpoint_id: string | null;
  interrupts: PendingInterrupt[];
}
export type ReviewDecision =
  | {
      type: "approve";
    }
  | {
      type: "reject";
      message: string;
    };
export interface ApprovalAction {
  name: string;
  args: Record<string, unknown>;
  description?: string;
}
export interface ApprovalConfig {
  action_name: string;
  allowed_decisions: string[];
}
export interface ApprovalPayload {
  action_requests: ApprovalAction[];
  review_configs: ApprovalConfig[];
}
export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
export function isApprovalPayload(value: unknown): value is ApprovalPayload {
  if (
    !isRecord(value) ||
    !Array.isArray(value.action_requests) ||
    !Array.isArray(value.review_configs)
  )
    return false;
  return (
    value.action_requests.length > 0 &&
    value.action_requests.length === value.review_configs.length &&
    value.action_requests.every(
      (action) =>
        isRecord(action) &&
        typeof action.name === "string" &&
        isRecord(action.args),
    ) &&
    value.review_configs.every(
      (config) =>
        isRecord(config) &&
        typeof config.action_name === "string" &&
        Array.isArray(config.allowed_decisions) &&
        config.allowed_decisions.every((item) => typeof item === "string"),
    )
  );
}
