import type {
  ApiErrorPayload,
  DocumentsResponse,
  HealthResponse,
  QueryRequestPayload,
  QueryResponse,
  UserRole,
} from "./types";

const RAW_API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "";
const API_BASE = RAW_API_BASE.trim().replace(/\/+$/, "");

function buildUrl(path: string): string {
  return API_BASE ? `${API_BASE}${path}` : path;
}

export class ApiRequestError extends Error {
  readonly status: number;
  readonly requestId: string | null;
  readonly errorCode: string | null;

  constructor(
    message: string,
    status: number,
    requestId: string | null = null,
    errorCode: string | null = null,
  ) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
    this.requestId = requestId;
    this.errorCode = errorCode;
  }
}

async function parseError(response: Response): Promise<ApiRequestError> {
  const headerRequestId = response.headers.get("X-Request-ID");
  try {
    const body = (await response.json()) as ApiErrorPayload;
    const detail =
      typeof body.detail === "string" && body.detail.trim()
        ? body.detail
        : `Request failed with HTTP ${response.status}.`;
    return new ApiRequestError(
      detail,
      response.status,
      body.request_id ?? headerRequestId,
      body.error ?? null,
    );
  } catch {
    return new ApiRequestError(
      `Request failed with HTTP ${response.status}.`,
      response.status,
      headerRequestId,
      null,
    );
  }
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(buildUrl("/health"), {
    method: "GET",
    headers: { Accept: "application/json" },
    cache: "no-store",
    signal,
  });
  if (!response.ok) {
    throw await parseError(response);
  }
  return (await response.json()) as HealthResponse;
}

export async function fetchAuthorizedDocuments(
  role: UserRole,
  signal?: AbortSignal,
): Promise<DocumentsResponse> {
  const response = await fetch(buildUrl("/api/documents"), {
    method: "GET",
    headers: {
      Accept: "application/json",
      "X-User-Role": role,
    },
    cache: "no-store",
    signal,
  });
  if (!response.ok) {
    throw await parseError(response);
  }
  return (await response.json()) as DocumentsResponse;
}

export interface QueryExecutionResult {
  data: QueryResponse;
  headerRequestId: string | null;
}

export async function executeComplianceQuery(
  payload: QueryRequestPayload,
  role: UserRole,
  signal?: AbortSignal,
): Promise<QueryExecutionResult> {
  const response = await fetch(buildUrl("/api/query"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
      "X-User-Role": role,
    },
    body: JSON.stringify({
      query: payload.query,
      mode: payload.mode,
      top_k: payload.top_k ?? 5,
    }),
    cache: "no-store",
    signal,
  });

  if (!response.ok) {
    throw await parseError(response);
  }

  const data = (await response.json()) as QueryResponse;
  return {
    data,
    headerRequestId: response.headers.get("X-Request-ID") ?? data.request_id,
  };
}
