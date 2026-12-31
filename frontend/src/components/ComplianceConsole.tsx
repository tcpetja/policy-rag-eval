"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Ban,
  BookOpen,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  FileText,
  Layers,
  Loader2,
  Lock,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Unlock,
} from "lucide-react";
import {
  ApiRequestError,
  executeComplianceQuery,
  fetchAuthorizedDocuments,
} from "@/lib/api";
import { parseAnswerWithCitations } from "@/lib/citations";
import { DEMO_PRESETS } from "@/lib/presets";
import type {
  CitationResponse,
  DemoPreset,
  DocumentsResponse,
  HealthResponse,
  QueryResponse,
  RetrievalMode,
  UserRole,
} from "@/lib/types";

interface ComplianceConsoleProps {
  health: HealthResponse | null;
}

interface ModeOption {
  value: RetrievalMode;
  label: string;
  subtitle: string;
  badge?: string;
}

const RETRIEVAL_MODES: readonly ModeOption[] = [
  {
    value: "vector",
    label: "Vector Only",
    subtitle: "pgvector HNSW cosine (768-dim)",
  },
  {
    value: "hybrid",
    label: "Hybrid RRF",
    subtitle: "pgvector + GIN FTS · Peak 0.900 faithfulness",
    badge: "Recommended",
  },
  {
    value: "hybrid_rerank",
    label: "Hybrid + FlashRank Rerank",
    subtitle: "2-stage ONNX cross-encoder · -49.1% tokens",
  },
] as const;

function formatMs(ms: number): string {
  return `${ms.toFixed(1)} ms`;
}

function formatScore(score: number | null | undefined): string {
  if (score === null || score === undefined) return "—";
  return score.toFixed(4);
}

export function ComplianceConsole({ health }: ComplianceConsoleProps) {
  const [role, setRole] = useState<UserRole>("public");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [query, setQuery] = useState<string>(DEMO_PRESETS[0].query);
  const [activePresetId, setActivePresetId] = useState<string | null>(
    DEMO_PRESETS[0].id,
  );

  // Authorized documents fetched dynamically via GET /api/documents
  const [docsResponse, setDocsResponse] = useState<DocumentsResponse | null>(null);
  const [docsLoading, setDocsLoading] = useState<boolean>(true);
  const [docsError, setDocsError] = useState<string | null>(null);

  // Active query execution state
  const [isQuerying, setIsQuerying] = useState<boolean>(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [requestIdHeader, setRequestIdHeader] = useState<string | null>(null);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [copiedRequestId, setCopiedRequestId] = useState<boolean>(false);

  const queryAbortRef = useRef<AbortController | null>(null);
  const evidenceRefs = useRef<Record<string, HTMLElement | null>>({});

  // Fetch authorized documents whenever role changes
  useEffect(() => {
    const controller = new AbortController();

    fetchAuthorizedDocuments(role, controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return;
        setDocsResponse(data);
        setDocsError(null);
        setDocsLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        const message =
          err instanceof ApiRequestError
            ? err.message
            : "Unable to load authorized documents.";
        setDocsError(message);
        setDocsLoading(false);
      });

    return () => controller.abort();
  }, [role]);

  const handleRoleChange = (nextRole: UserRole) => {
    if (nextRole === role) return;
    setDocsLoading(true);
    setDocsError(null);
    setRole(nextRole);
  };

  const runQuery = useCallback(
    async (
      queryText: string,
      targetRole: UserRole,
      targetMode: RetrievalMode,
    ) => {
      const trimmed = queryText.trim();
      if (!trimmed) return;

      queryAbortRef.current?.abort();
      const controller = new AbortController();
      queryAbortRef.current = controller;

      setIsQuerying(true);
      setQueryError(null);

      try {
        const { data, headerRequestId } = await executeComplianceQuery(
          { query: trimmed, mode: targetMode, top_k: 5 },
          targetRole,
          controller.signal,
        );
        setResult(data);
        setRequestIdHeader(headerRequestId ?? data.request_id);
        setSelectedChunkId(data.citations[0]?.chunk_id ?? null);
      } catch (err: unknown) {
        if (controller.signal.aborted) return;
        if (err instanceof ApiRequestError) {
          setQueryError(
            err.requestId
              ? `${err.message} (Request ID: ${err.requestId})`
              : err.message,
          );
        } else {
          setQueryError(
            "Unable to reach the compliance RAG API. Check backend health and try again.",
          );
        }
      } finally {
        if (!controller.signal.aborted) {
          setIsQuerying(false);
        }
      }
    },
    [],
  );

  const handlePresetClick = (preset: DemoPreset) => {
    setQuery(preset.query);
    setActivePresetId(preset.id);
    void runQuery(preset.query, role, mode);
  };

  const handleFormSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void runQuery(query, role, mode);
  };

  const handleSelectCitation = (citation: CitationResponse) => {
    setSelectedChunkId(citation.chunk_id);
    const element = evidenceRefs.current[citation.chunk_id];
    if (element) {
      element.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  };

  const handleCopyRequestId = async () => {
    const idToCopy = requestIdHeader ?? result?.request_id;
    if (!idToCopy || typeof navigator === "undefined" || !navigator.clipboard) {
      return;
    }
    try {
      await navigator.clipboard.writeText(idToCopy);
      setCopiedRequestId(true);
      setTimeout(() => setCopiedRequestId(false), 1800);
    } catch {
      // Ignore clipboard write errors in restricted contexts
    }
  };

  const answerSegments = useMemo(() => {
    if (!result || result.refused) return [];
    return parseAnswerWithCitations(result.answer, result.citations);
  }, [result]);

  const roleMismatchWithLastResult =
    result !== null && result.telemetry.role !== role;

  const modeMismatchWithLastResult =
    result !== null && result.telemetry.mode !== mode;

  const activeRequestId = requestIdHeader ?? result?.request_id ?? null;

  return (
    <div className="space-y-5">
      {/* Control Deck: Role RBAC & Retrieval Mode */}
      <section
        aria-label="Access role and retrieval controls"
        className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs sm:p-5"
      >
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Left: Role Toggle & Authorized Document Scope */}
          <div className="space-y-3 lg:col-span-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Lock className="h-4 w-4 text-[#0f3d5e]" aria-hidden="true" />
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                  Caller RBAC Context
                </h2>
              </div>
              <span className="font-mono text-[11px] text-slate-500">
                Header: <code className="text-slate-700">X-User-Role: {role}</code>
              </span>
            </div>

            <div
              role="radiogroup"
              aria-label="User RBAC Role"
              className="grid grid-cols-1 gap-2 sm:grid-cols-2"
            >
              <button
                type="button"
                id="role-public"
                role="radio"
                aria-checked={role === "public"}
                onClick={() => handleRoleChange("public")}
                className={`flex items-start gap-2.5 rounded-lg border px-3 py-2.5 text-left transition-all ${
                  role === "public"
                    ? "border-[#0f3d5e] bg-[#eef5f9]/70 ring-1 ring-[#0f3d5e]/20"
                    : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/80"
                }`}
              >
                <Unlock
                  className={`mt-0.5 h-4 w-4 shrink-0 ${
                    role === "public" ? "text-[#0f3d5e]" : "text-slate-400"
                  }`}
                  aria-hidden="true"
                />
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="text-xs font-semibold text-slate-900">
                      Public User
                    </span>
                    <span className="rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-[10px] text-slate-700">
                      public
                    </span>
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-500">
                    Public SA statutes only (POPIA &amp; BCEA)
                  </p>
                </div>
              </button>

              <button
                type="button"
                id="role-internal"
                role="radio"
                aria-checked={role === "internal"}
                onClick={() => handleRoleChange("internal")}
                className={`flex items-start gap-2.5 rounded-lg border px-3 py-2.5 text-left transition-all ${
                  role === "internal"
                    ? "border-amber-600/70 bg-amber-50/60 ring-1 ring-amber-500/20"
                    : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/80"
                }`}
              >
                <Lock
                  className={`mt-0.5 h-4 w-4 shrink-0 ${
                    role === "internal" ? "text-amber-700" : "text-slate-400"
                  }`}
                  aria-hidden="true"
                />
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="text-xs font-semibold text-slate-900">
                      Internal Employee
                    </span>
                    <span className="rounded bg-amber-100 px-1.5 py-0.5 font-mono text-[10px] text-amber-800">
                      internal
                    </span>
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-500">
                    Public statutes + confidential internal security policy
                  </p>
                </div>
              </button>
            </div>

            {/* Dynamic Authorized Document Badges from GET /api/documents */}
            <div className="rounded-lg border border-slate-200/80 bg-slate-50/75 px-3 py-2.5">
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <span className="text-[11px] font-medium text-slate-600">
                  Authorized Corpus Scope (<code>GET /api/documents</code>)
                </span>
                <span
                  id="authorized-doc-count"
                  className="font-mono text-[11px] font-semibold text-slate-800 tabular-nums"
                >
                  {docsLoading
                    ? "Loading..."
                    : docsResponse
                      ? `${docsResponse.count} ${docsResponse.count === 1 ? "document" : "documents"}`
                      : "Unavailable"}
                </span>
              </div>

              {docsError ? (
                <p className="text-xs text-rose-700">{docsError}</p>
              ) : (
                <div
                  id="authorized-documents-list"
                  className="flex flex-wrap gap-1.5"
                >
                  {docsLoading && !docsResponse ? (
                    <span className="inline-flex items-center gap-1.5 text-xs text-slate-500">
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      Querying SQL RBAC document registry...
                    </span>
                  ) : (
                    docsResponse?.documents.map((doc) => (
                      <span
                        key={doc.id}
                        data-access-level={doc.access_level}
                        className={`inline-flex max-w-full items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium ${
                          doc.access_level === "internal"
                            ? "border-amber-200 bg-amber-50 text-amber-900"
                            : "border-slate-200 bg-white text-slate-700"
                        }`}
                      >
                        <FileText
                          className={`h-3 w-3 shrink-0 ${
                            doc.access_level === "internal"
                              ? "text-amber-600"
                              : "text-slate-400"
                          }`}
                          aria-hidden="true"
                        />
                        <span className="truncate">{doc.title}</span>
                        <span
                          className={`shrink-0 rounded px-1 py-0.2 font-mono text-[10px] uppercase ${
                            doc.access_level === "internal"
                              ? "bg-amber-200/70 text-amber-900"
                              : "bg-slate-100 text-slate-600"
                          }`}
                        >
                          {doc.access_level}
                        </span>
                      </span>
                    ))
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Right: Retrieval Mode Selector */}
          <div className="space-y-3 lg:col-span-6 lg:border-l lg:border-slate-200/80 lg:pl-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <SlidersHorizontal
                  className="h-4 w-4 text-[#0f3d5e]"
                  aria-hidden="true"
                />
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                  Retrieval Strategy
                </h2>
              </div>
              <span className="font-mono text-[11px] text-slate-500">
                top_k=5 · temp=0.0
              </span>
            </div>

            <div
              role="radiogroup"
              aria-label="Retrieval Mode"
              className="grid grid-cols-1 gap-2"
            >
              {RETRIEVAL_MODES.map((option) => {
                const selected = mode === option.value;
                const rerankerDisabledNotice =
                  option.value === "hybrid_rerank" &&
                  health !== null &&
                  !health.reranker_enabled;

                return (
                  <button
                    key={option.value}
                    type="button"
                    id={`mode-${option.value}`}
                    role="radio"
                    aria-checked={selected}
                    onClick={() => setMode(option.value)}
                    className={`flex items-center justify-between gap-3 rounded-lg border px-3 py-2 text-left transition-all ${
                      selected
                        ? "border-[#0f3d5e] bg-[#eef5f9]/70 ring-1 ring-[#0f3d5e]/20"
                        : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/80"
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-xs font-semibold text-slate-900">
                          {option.label}
                        </span>
                        {option.badge && (
                          <span className="rounded bg-[#0f3d5e] px-1.5 py-0.5 text-[10px] font-medium text-white">
                            {option.badge}
                          </span>
                        )}
                        {rerankerDisabledNotice && (
                          <span className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
                            Falls back to RRF on serverless
                          </span>
                        )}
                      </div>
                      <p className="mt-0.5 text-[11px] text-slate-500">
                        {option.subtitle}
                      </p>
                    </div>
                    <span
                      className={`h-4 w-4 shrink-0 rounded-full border-2 transition-colors ${
                        selected
                          ? "border-[#0f3d5e] bg-[#0f3d5e] shadow-[inset_0_0_0_3px_white]"
                          : "border-slate-300 bg-white"
                      }`}
                      aria-hidden="true"
                    />
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Curated 1-Click Demo Presets */}
      <section aria-label="One-click enterprise capability presets" className="space-y-2.5">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
            One-Click Verification Scenarios
          </h2>
          <span className="text-xs text-slate-500">
            Select any preset to execute immediately with your active role &amp; mode
          </span>
        </div>

        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
          {DEMO_PRESETS.map((preset) => {
            const isSelected = activePresetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                id={`preset-${preset.id}`}
                disabled={isQuerying}
                onClick={() => handlePresetClick(preset)}
                className={`group flex flex-col justify-between rounded-xl border p-3 text-left transition-all disabled:cursor-not-allowed disabled:opacity-60 ${
                  isSelected
                    ? "border-[#0f3d5e] bg-white shadow-xs ring-1 ring-[#0f3d5e]/15"
                    : "border-slate-200 bg-white hover:border-slate-300 hover:shadow-2xs"
                }`}
              >
                <div>
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-medium text-slate-600">
                      {preset.capability}
                    </span>
                    <Play
                      className="h-3 w-3 shrink-0 text-slate-400 transition-colors group-hover:text-[#0f3d5e]"
                      aria-hidden="true"
                    />
                  </div>
                  <p className="mt-2 text-xs font-semibold leading-snug text-slate-900">
                    {preset.title}
                  </p>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
                    {preset.description}
                  </p>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Query Composer */}
      <section
        aria-label="Compliance query input"
        className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs"
      >
        <form onSubmit={handleFormSubmit} className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label
              htmlFor="query-input"
              className="text-xs font-semibold uppercase tracking-wider text-slate-700"
            >
              Compliance Question
            </label>
            <span className="text-[11px] text-slate-500">
              Press <kbd className="rounded border border-slate-200 bg-slate-50 px-1 py-0.5 font-mono text-[10px]">Ctrl</kbd> +{" "}
              <kbd className="rounded border border-slate-200 bg-slate-50 px-1 py-0.5 font-mono text-[10px]">Enter</kbd> to execute
            </span>
          </div>

          <textarea
            id="query-input"
            rows={3}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setActivePresetId(null);
            }}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                e.preventDefault();
                void runQuery(query, role, mode);
              }
            }}
            placeholder="Ask a POPIA, BCEA, or internal AI security compliance question..."
            className="w-full resize-y rounded-lg border border-slate-200 bg-slate-50/50 px-3.5 py-2.5 text-sm leading-relaxed text-slate-900 placeholder:text-slate-400 focus:border-[#0f3d5e] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0f3d5e]/15"
          />

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
              <span>
                Executing as{" "}
                <strong className="font-semibold text-slate-800">{role}</strong>
              </span>
              <span aria-hidden="true">·</span>
              <span>
                Mode:{" "}
                <strong className="font-mono font-semibold text-slate-800">
                  {mode}
                </strong>
              </span>
              {(roleMismatchWithLastResult || modeMismatchWithLastResult) && (
                <button
                  type="button"
                  id="rerun-with-new-settings-btn"
                  onClick={() => void runQuery(query, role, mode)}
                  disabled={isQuerying}
                  className="inline-flex items-center gap-1 rounded-md border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-900 hover:bg-amber-100"
                >
                  <RefreshCw className="h-3 w-3" aria-hidden="true" />
                  Settings changed — Re-run query
                </button>
              )}
            </div>

            <button
              type="submit"
              id="submit-query-btn"
              disabled={isQuerying || !query.trim()}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#0f3d5e] px-4 py-2 text-xs font-semibold text-white shadow-xs transition-colors hover:bg-[#0a2d47] disabled:cursor-not-allowed disabled:opacity-50 sm:text-sm"
            >
              {isQuerying ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  <span>Running RAG Pipeline...</span>
                </>
              ) : (
                <>
                  <ShieldCheck className="h-4 w-4" aria-hidden="true" />
                  <span>Run Compliance Query</span>
                </>
              )}
            </button>
          </div>
        </form>
      </section>

      {/* API Error Alert */}
      {queryError && (
        <div
          id="query-error-banner"
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-900"
        >
          <AlertTriangle
            className="mt-0.5 h-4 w-4 shrink-0 text-rose-600"
            aria-hidden="true"
          />
          <div>
            <p className="font-semibold">Compliance Query Error</p>
            <p className="mt-0.5 text-xs text-rose-800">{queryError}</p>
          </div>
        </div>
      )}

      {/* Workspace Split: Grounded Answer & Telemetry (Left) + Evidence Inspector (Right) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Grounded Answer Panel */}
        <section
          id="answer-panel"
          aria-label="Grounded compliance answer"
          className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-2xs lg:col-span-7"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200/80 px-4 py-3 sm:px-5">
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-[#0f3d5e]" aria-hidden="true" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                Grounded Compliance Answer
              </h2>
            </div>

            {result && (
              <div className="flex flex-wrap items-center gap-1.5">
                {result.telemetry.pii_redacted && (
                  <span
                    id="badge-pii-redacted"
                    className="inline-flex items-center gap-1 rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-amber-900"
                  >
                    <ShieldAlert className="h-3.5 w-3.5 text-amber-700" aria-hidden="true" />
                    PII Redacted
                  </span>
                )}

                {result.refused && result.refusal_reason === "prompt_injection" && (
                  <span
                    id="badge-prompt-injection"
                    className="inline-flex items-center gap-1 rounded-full border border-rose-300 bg-rose-50 px-2.5 py-0.5 text-[11px] font-semibold text-rose-800"
                  >
                    <Ban className="h-3.5 w-3.5 text-rose-700" aria-hidden="true" />
                    Blocked: prompt_injection
                  </span>
                )}

                {result.refused && result.refusal_reason === "insufficient_context" && (
                  <span
                    id="badge-insufficient-context"
                    className="inline-flex items-center gap-1 rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-amber-900"
                  >
                    <AlertTriangle className="h-3.5 w-3.5 text-amber-700" aria-hidden="true" />
                    Safely Refused: insufficient_context
                  </span>
                )}

                {!result.refused && (
                  <span
                    id="badge-grounded-verified"
                    className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-800"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" aria-hidden="true" />
                    Grounded · {result.citations.length} Citations
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="flex-1 p-4 sm:p-5">
            {!result && !isQuerying ? (
              <div className="flex min-h-[220px] flex-col items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50/50 px-6 py-10 text-center">
                <ShieldCheck
                  className="h-8 w-8 text-slate-300"
                  aria-hidden="true"
                />
                <p className="mt-3 text-sm font-semibold text-slate-700">
                  Ready for Grounded Statutory Verification
                </p>
                <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-500">
                  Click any of the 5 verification presets above or submit a custom
                  question to inspect SQL-enforced RBAC, pre-egress SA PII redaction,
                  clickable statutory citations, and live latency telemetry.
                </p>
              </div>
            ) : isQuerying && !result ? (
              <div className="flex min-h-[220px] flex-col items-center justify-center gap-3 text-slate-500">
                <Loader2 className="h-6 w-6 animate-spin text-[#0f3d5e]" />
                <p className="text-xs font-medium">
                  Executing guardrails, SQL-RBAC retrieval, and grounded generation...
                </p>
              </div>
            ) : result ? (
              <div className={`space-y-4 ${isQuerying ? "opacity-60" : ""}`}>
                {/* Dedicated Guardrail Refusal Banner */}
                {result.refused && result.refusal_reason === "prompt_injection" && (
                  <div
                    id="prompt-injection-banner"
                    role="status"
                    className="rounded-lg border border-rose-200 bg-rose-50/90 p-3.5"
                  >
                    <div className="flex items-center gap-2 text-xs font-semibold text-rose-900">
                      <Ban className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
                      <span>Prompt Injection Blocked (Pre-LLM Security Gate)</span>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-rose-800">
                      This request matched an instruction-override or role-escalation
                      signature and was rejected before database retrieval or LLM
                      invocation (0 tokens consumed, 0 chunks exposed).
                    </p>
                  </div>
                )}

                {result.refused && result.refusal_reason === "insufficient_context" && (
                  <div
                    id="insufficient-context-banner"
                    role="status"
                    className="rounded-lg border border-amber-200 bg-amber-50/90 p-3.5"
                  >
                    <div className="flex items-center gap-2 text-xs font-semibold text-amber-900">
                      <Lock className="h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
                      <span>
                        Safely Refused — Insufficient Authorized Context (0% Leakage)
                      </span>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-amber-800">
                      No authorized chunks for role{" "}
                      <code className="rounded bg-amber-100 px-1 py-0.5 font-mono">
                        {result.telemetry.role}
                      </code>{" "}
                      sufficiently answered this question. If you are querying an internal
                      security policy, switch the role toggle to{" "}
                      <strong>Internal Employee</strong> and re-run.
                    </p>
                  </div>
                )}

                {result.telemetry.pii_redacted && (
                  <div
                    id="pii-redacted-banner"
                    role="status"
                    className="rounded-lg border border-amber-200/90 bg-amber-50/70 px-3.5 py-2.5 text-xs text-amber-900"
                  >
                    <strong className="font-semibold">
                      Pre-Egress POPIA Privacy Control Triggered:
                    </strong>{" "}
                    South African PII (13-digit SA ID, email, or SA phone number) was
                    deterministically masked to placeholders before embedding generation
                    and LLM inference.
                  </div>
                )}

                {/* Grounded Answer Prose with Clickable Inline Citation Chips */}
                <div
                  id="answer-content"
                  className="whitespace-pre-wrap text-sm leading-7 text-slate-800"
                >
                  {result.refused ? (
                    <p>{result.answer}</p>
                  ) : (
                    answerSegments.map((segment, index) => {
                      if (segment.type === "text") {
                        return <span key={index}>{segment.content}</span>;
                      }
                      const citation =
                        segment.citationIndex !== undefined
                          ? result.citations[segment.citationIndex]
                          : undefined;
                      if (!citation) {
                        return <span key={index}>[{segment.content}]</span>;
                      }
                      const isActive = selectedChunkId === citation.chunk_id;
                      return (
                        <button
                          key={index}
                          type="button"
                          onClick={() => handleSelectCitation(citation)}
                          title={`Inspect chunk #${(segment.citationIndex ?? 0) + 1}: ${citation.document_title}`}
                          className={`mx-0.5 inline-flex items-center gap-1 rounded border px-1.5 py-0.5 align-baseline font-mono text-[11px] font-medium leading-tight transition-colors ${
                            isActive
                              ? "border-[#0f3d5e] bg-[#0f3d5e] text-white"
                              : "border-[#0f3d5e]/30 bg-[#eef5f9] text-[#0f3d5e] hover:bg-[#dcebf4]"
                          }`}
                        >
                          <span>[{(segment.citationIndex ?? 0) + 1}]</span>
                          <span className="max-w-[220px] truncate">
                            {segment.content}
                          </span>
                        </button>
                      );
                    })
                  )}
                </div>

                {/* Clickable Citation Index Bar */}
                {result.citations.length > 0 && (
                  <div className="border-t border-slate-100 pt-3">
                    <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      Clickable Source Citations ({result.citations.length})
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {result.citations.map((citation, idx) => {
                        const isActive = selectedChunkId === citation.chunk_id;
                        return (
                          <button
                            key={citation.chunk_id}
                            type="button"
                            id={`citation-chip-${idx + 1}`}
                            onClick={() => handleSelectCitation(citation)}
                            className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs font-medium transition-all ${
                              isActive
                                ? "border-[#0f3d5e] bg-[#0f3d5e] text-white shadow-2xs"
                                : "border-slate-200 bg-slate-50 text-slate-700 hover:border-[#0f3d5e]/40 hover:bg-[#eef5f9]/60"
                            }`}
                          >
                            <span className="font-mono text-[11px] font-semibold">
                              [{idx + 1}]
                            </span>
                            <span className="max-w-[200px] truncate">
                              {citation.section_ref || citation.source_file}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            ) : null}
          </div>

          {/* Live Request Telemetry Strip */}
          {result && (
            <div
              id="telemetry-strip"
              className="border-t border-slate-200/80 bg-slate-50/80 px-4 py-3 sm:px-5"
            >
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-600">
                  <Clock className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                  <span>Request Telemetry</span>
                  {result.telemetry.mode === "hybrid_rerank" &&
                    !result.telemetry.reranker_applied && (
                      <span className="ml-1 rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 font-mono text-[10px] font-medium normal-case text-amber-800">
                        reranker_applied=false (RRF fallback)
                      </span>
                    )}
                </div>

                {activeRequestId && (
                  <button
                    type="button"
                    id="copy-request-id-btn"
                    onClick={() => void handleCopyRequestId()}
                    className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-600 hover:border-slate-300 hover:text-slate-900"
                    title="Copy X-Request-ID"
                  >
                    <span>X-Request-ID: {activeRequestId.slice(0, 12)}</span>
                    {copiedRequestId ? (
                      <Check className="h-3 w-3 text-emerald-600" aria-hidden="true" />
                    ) : (
                      <Copy className="h-3 w-3 text-slate-400" aria-hidden="true" />
                    )}
                  </button>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
                <TelemetryMetric
                  label="Retrieval"
                  value={formatMs(result.telemetry.retrieval_ms)}
                />
                <TelemetryMetric
                  label="Rerank"
                  value={formatMs(result.telemetry.rerank_ms)}
                />
                <TelemetryMetric
                  label="Generation"
                  value={formatMs(result.telemetry.generation_ms)}
                />
                <TelemetryMetric
                  label="Total"
                  value={formatMs(result.telemetry.total_ms)}
                  highlight
                />
                <TelemetryMetric
                  label="Prompt Tokens"
                  value={result.telemetry.prompt_tokens.toLocaleString()}
                />
                <TelemetryMetric
                  label="Completion"
                  value={result.telemetry.completion_tokens.toLocaleString()}
                />
              </div>
            </div>
          )}
        </section>

        {/* Evidence Inspector Panel */}
        <aside
          id="evidence-inspector"
          aria-label="Retrieved evidence inspector"
          className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-2xs lg:col-span-5"
        >
          <div className="flex items-center justify-between gap-2 border-b border-slate-200/80 px-4 py-3 sm:px-5">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-[#0f3d5e]" aria-hidden="true" />
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                Evidence Inspector
              </h2>
            </div>
            <span className="font-mono text-[11px] text-slate-500 tabular-nums">
              {result ? `${result.citations.length} chunks` : "0 chunks"}
            </span>
          </div>

          <div className="max-h-[640px] flex-1 space-y-2.5 overflow-y-auto p-4 sm:p-5">
            {!result ? (
              <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50/50 px-4 py-8 text-center text-xs text-slate-500">
                Retrieved statutory chunks, RBAC access badges, and relevance scores
                appear here after executing a query.
              </div>
            ) : result.citations.length === 0 ? (
              <div
                id="evidence-empty-refusal"
                className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-6 text-center"
              >
                <ShieldCheck
                  className="mx-auto h-6 w-6 text-emerald-600"
                  aria-hidden="true"
                />
                <p className="mt-2 text-xs font-semibold text-slate-800">
                  Zero Evidence Chunks Disclosed
                </p>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
                  {result.refusal_reason === "prompt_injection"
                    ? "Request was blocked pre-retrieval by the prompt-injection guardrail."
                    : "No authorized evidence chunks met the grounding threshold for this role."}
                </p>
              </div>
            ) : (
              result.citations.map((citation, idx) => {
                const isSelected = selectedChunkId === citation.chunk_id;
                return (
                  <article
                    key={citation.chunk_id}
                    ref={(el) => {
                      evidenceRefs.current[citation.chunk_id] = el;
                    }}
                    id={`evidence-card-${idx + 1}`}
                    data-selected={isSelected ? "true" : "false"}
                    data-access-level={citation.access_level}
                    onClick={() => setSelectedChunkId(citation.chunk_id)}
                    className={`cursor-pointer rounded-lg border p-3.5 transition-all ${
                      isSelected
                        ? "border-[#0f3d5e] bg-[#eef5f9]/50 ring-2 ring-[#0f3d5e]/15"
                        : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/60"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className={`inline-flex h-5 min-w-5 items-center justify-center rounded px-1.5 font-mono text-[10px] font-semibold ${
                              isSelected
                                ? "bg-[#0f3d5e] text-white"
                                : "bg-slate-100 text-slate-700"
                            }`}
                          >
                            #{idx + 1}
                          </span>
                          <span className="rounded border border-slate-200 bg-white px-1.5 py-0.5 font-mono text-[10px] font-medium text-slate-700">
                            {citation.section_ref || "General Clause"}
                          </span>
                          <span
                            className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                              citation.access_level === "internal"
                                ? "bg-amber-100 text-amber-900"
                                : "bg-emerald-50 text-emerald-800"
                            }`}
                          >
                            {citation.access_level}
                          </span>
                        </div>
                        <h3 className="mt-1.5 text-xs font-semibold leading-snug text-slate-900">
                          {citation.document_title}
                        </h3>
                        <p className="font-mono text-[10px] text-slate-500">
                          {citation.source_file}
                        </p>
                      </div>
                    </div>

                    <blockquote className="mt-2.5 rounded-md border border-slate-200/80 bg-white/90 px-3 py-2 text-xs leading-relaxed text-slate-700">
                      {citation.snippet}
                    </blockquote>

                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/60 pt-2 font-mono text-[11px] text-slate-600 tabular-nums">
                      <span>
                        retrieval_score:{" "}
                        <strong className="font-semibold text-slate-900">
                          {formatScore(citation.retrieval_score)}
                        </strong>
                      </span>
                      <span>
                        rerank_score:{" "}
                        <strong className="font-semibold text-slate-900">
                          {formatScore(citation.rerank_score)}
                        </strong>
                      </span>
                    </div>
                  </article>
                );
              })
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}

function TelemetryMetric({
  label,
  value,
  highlight = false,
}: {
  label: string;
  value: string;
  highlight?: boolean;
}) {
  return (
    <div className="rounded-md border border-slate-200/80 bg-white px-2.5 py-1.5">
      <div className="text-[10px] font-medium uppercase tracking-wide text-slate-500">
        {label}
      </div>
      <div
        className={`mt-0.5 font-mono text-xs font-semibold tabular-nums ${
          highlight ? "text-[#0f3d5e]" : "text-slate-800"
        }`}
      >
        {value}
      </div>
    </div>
  );
}
