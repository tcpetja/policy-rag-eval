"use client";

import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  RefreshCw,
  Scale,
  Search,
} from "lucide-react";
import type { HealthResponse } from "@/lib/types";

export type ConsoleTab = "console" | "benchmarks";

interface StatusHeaderProps {
  activeTab: ConsoleTab;
  onTabChange: (tab: ConsoleTab) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  onRefreshHealth: () => void;
}

export function StatusHeader({
  activeTab,
  onTabChange,
  health,
  healthLoading,
  healthError,
  onRefreshHealth,
}: StatusHeaderProps) {
  const isHealthy = health?.status === "ok" && health.db_connected;
  const isDegraded = health !== null && !isHealthy;

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200/90 bg-white/95 backdrop-blur-sm">
      {/* Subtle Live System Telemetry Strip */}
      <div className="border-b border-slate-200/80 bg-slate-50/90">
        <div className="mx-auto flex max-w-[1380px] flex-wrap items-center justify-between gap-x-4 gap-y-1.5 px-4 py-1.5 text-xs text-slate-600 sm:px-6">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span
              id="health-status-pill"
              data-status={
                healthLoading && !health
                  ? "loading"
                  : isHealthy
                    ? "ok"
                    : isDegraded
                      ? "degraded"
                      : "error"
              }
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-medium ${
                healthLoading && !health
                  ? "border-slate-200 bg-white text-slate-500"
                  : isHealthy
                    ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                    : isDegraded
                      ? "border-amber-200 bg-amber-50 text-amber-800"
                      : "border-rose-200 bg-rose-50 text-rose-800"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  healthLoading && !health
                    ? "bg-slate-400"
                    : isHealthy
                      ? "bg-emerald-600"
                      : isDegraded
                        ? "bg-amber-500"
                        : "bg-rose-600"
                }`}
              />
              {healthLoading && !health
                ? "Checking /health..."
                : isHealthy
                  ? "API Healthy · DB Connected"
                  : isDegraded
                    ? "API Degraded · DB Check Failed"
                    : "API Unreachable"}
            </span>

            {health && (
              <>
                <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-slate-600">
                  <Cpu className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                  <span className="text-slate-400">LLM:</span>
                  <span id="health-llm-model" className="font-medium text-slate-800">
                    {health.llm_model}
                  </span>
                </span>

                <span className="hidden items-center gap-1.5 font-mono text-[11px] text-slate-600 sm:inline-flex">
                  <Database className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                  <span className="text-slate-400">Embeddings:</span>
                  <span className="font-medium text-slate-700">
                    {health.embedding_model}
                  </span>
                </span>

                <span
                  id="health-reranker-status"
                  className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[11px] ${
                    health.reranker_enabled
                      ? "border-slate-200 bg-white text-slate-700"
                      : "border-amber-200 bg-amber-50/70 text-amber-800"
                  }`}
                >
                  <Activity className="h-3 w-3 text-slate-400" aria-hidden="true" />
                  Reranker:{" "}
                  <strong className="font-semibold">
                    {health.reranker_enabled ? "FlashRank ONNX" : "Disabled (RRF Fallback)"}
                  </strong>
                </span>
              </>
            )}

            {healthError && !health && (
              <span className="truncate text-[11px] text-rose-700">{healthError}</span>
            )}
          </div>

          <button
            type="button"
            id="refresh-health-btn"
            onClick={onRefreshHealth}
            disabled={healthLoading}
            className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium text-slate-500 transition-colors hover:bg-slate-200/60 hover:text-slate-800 disabled:opacity-50"
            aria-label="Refresh backend health status"
          >
            <RefreshCw
              className={`h-3 w-3 ${healthLoading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {/* Primary Brand & Tab Bar */}
      <div className="mx-auto flex max-w-[1380px] flex-col gap-3 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#0f3d5e] text-white shadow-xs">
            <Scale className="h-4.5 w-4.5" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="truncate text-base font-semibold tracking-tight text-slate-900">
                policy-rag-eval
              </h1>
              <span className="rounded border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-medium text-slate-600">
                v1.0.0
              </span>
            </div>
            <p className="truncate text-xs text-slate-500">
              Enterprise Regulatory Compliance RAG · POPIA · BCEA · Internal Policy RBAC
            </p>
          </div>
        </div>

        <nav
          aria-label="Primary workspace views"
          className="flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-100/80 p-1"
        >
          <button
            type="button"
            id="tab-console"
            role="tab"
            aria-selected={activeTab === "console"}
            onClick={() => onTabChange("console")}
            className={`inline-flex flex-1 items-center justify-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium transition-all sm:flex-initial sm:text-[13px] ${
              activeTab === "console"
                ? "bg-white text-slate-900 shadow-xs ring-1 ring-slate-200/80"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Search className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Compliance Query Console</span>
          </button>

          <button
            type="button"
            id="tab-benchmarks"
            role="tab"
            aria-selected={activeTab === "benchmarks"}
            onClick={() => onTabChange("benchmarks")}
            className={`inline-flex flex-1 items-center justify-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium transition-all sm:flex-initial sm:text-[13px] ${
              activeTab === "benchmarks"
                ? "bg-white text-slate-900 shadow-xs ring-1 ring-slate-200/80"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <BarChart3 className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Benchmarks &amp; Tradeoffs</span>
          </button>
        </nav>
      </div>
    </header>
  );
}
