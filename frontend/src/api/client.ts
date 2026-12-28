import type { FilePreviewResponse } from "./types";

export class ApiError extends Error {
  status: number;
  kind: string;

  constructor(status: number, kind: string, message: string) {
    super(message);
    this.status = status;
    this.kind = kind;
  }
}

export async function postOp<T>(
  op: string,
  args: Record<string, unknown> = {},
  signal?: AbortSignal
): Promise<T> {
  const response = await fetch("/ui/op", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ op, args }),
    signal,
  });
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const err = (payload as { error?: { kind?: string; message?: string } } | null)?.error;
    throw new ApiError(
      response.status,
      err?.kind ?? "http_error",
      err?.message ?? `Request failed (${response.status})`
    );
  }
  return (payload as { value: T }).value;
}

export async function fetchFilePreview(
  runId: string,
  sha256: string,
  signal?: AbortSignal
): Promise<FilePreviewResponse> {
  const url = `/ui/file/${encodeURIComponent(runId)}/${encodeURIComponent(sha256)}?preview=1`;
  const response = await fetch(url, { credentials: "same-origin", signal });
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const err = (payload as { error?: { kind?: string; message?: string } } | null)?.error;
    throw new ApiError(
      response.status,
      err?.kind ?? "http_error",
      err?.message ?? `Preview failed (${response.status})`
    );
  }
  return payload as FilePreviewResponse;
}

export function fileDownloadUrl(runId: string, sha256: string): string {
  return `/ui/file/${encodeURIComponent(runId)}/${encodeURIComponent(sha256)}?download=1`;
}

export function logDownloadUrl(runId: string, jobKey: string): string {
  return `/ui/log/${encodeURIComponent(runId)}/${encodeURIComponent(jobKey)}`;
}
