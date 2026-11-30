import { API_BASE_URL } from "./config";
import type { OutputFile, PendingReview, TaskState } from "../types";
export class ApiError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
  }
}
function apiUrl(path: string): URL {
  return new URL(`${API_BASE_URL}${path}`, window.location.origin);
}
async function requestJson<T>(url: URL, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    signal: init?.signal ?? AbortSignal.timeout(20000),
  });
  const payload: unknown = response.headers
    .get("content-type")
    ?.includes("application/json")
    ? await response.json()
    : await response.text();
  if (!response.ok) {
    const detail =
      typeof payload === "object" && payload !== null && "detail" in payload
        ? payload.detail
        : null;
    throw new ApiError(
      response.status,
      typeof detail === "string" ? detail : `请求失败（${response.status}）`,
    );
  }
  return payload as T;
}
function projectUrl(path: string, projectId: string): URL {
  const url = apiUrl(path);
  url.searchParams.set("project_id", projectId);
  return url;
}
export async function startTask(
  query: string,
  threadId: string,
  projectId: string,
) {
  return requestJson<{
    status: string;
    thread_id: string;
  }>(apiUrl("/api/task"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, thread_id: threadId, project_id: projectId }),
  });
}
export async function cancelTask(threadId: string) {
  return requestJson<{
    status: string;
    thread_id: string;
  }>(apiUrl(`/api/task/${encodeURIComponent(threadId)}/cancel`), {
    method: "POST",
  });
}
export async function uploadSessionFiles(files: File[], threadId: string) {
  const form = new FormData();
  form.append("thread_id", threadId);
  files.forEach((file) => form.append("files", file));
  return requestJson<{
    status: string;
    files: string[];
  }>(apiUrl("/api/upload"), { method: "POST", body: form });
}
export async function listSessionFiles(path: string) {
  const url = apiUrl("/api/files");
  url.searchParams.set("path", path);
  const payload = await requestJson<{
    files?: OutputFile[];
    error?: string;
  }>(url);
  if (payload.error) throw new Error(payload.error);
  return payload.files ?? [];
}
export function getDownloadUrl(path: string): string {
  const url = apiUrl("/api/download");
  url.searchParams.set("path", path);
  return url.toString();
}
export async function readTaskState(threadId: string, projectId: string) {
  return requestJson<TaskState>(
    projectUrl(`/api/task/${encodeURIComponent(threadId)}/state`, projectId),
  );
}
export async function readInterrupts(
  threadId: string,
  projectId: string,
  token: string,
) {
  return requestJson<PendingReview>(
    projectUrl(
      `/api/task/${encodeURIComponent(threadId)}/interrupts`,
      projectId,
    ),
    {
      headers: { Authorization: `Bearer ${token}` },
    },
  );
}
export async function resumeTask(
  threadId: string,
  projectId: string,
  token: string,
  checkpointId: string,
  interruptId: string,
  value: unknown,
) {
  return requestJson<{
    status: string;
    thread_id: string;
  }>(
    projectUrl(`/api/task/${encodeURIComponent(threadId)}/resume`, projectId),
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({
        checkpoint_id: checkpointId,
        interrupt_id: interruptId,
        value,
      }),
    },
  );
}
