"use client";

import { useCallback, useEffect, useState } from "react";
import { ApiRequestError, fetchHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";
import { BenchmarksDashboard } from "./BenchmarksDashboard";
import { ComplianceConsole } from "./ComplianceConsole";
import { type ConsoleTab, StatusHeader } from "./StatusHeader";

export function PolicyConsoleApp() {
  const [activeTab, setActiveTab] = useState<ConsoleTab>("console");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(true);
  const [healthError, setHealthError] = useState<string | null>(null);

  const handleRefreshHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err: unknown) {
      const msg =
        err instanceof ApiRequestError
          ? err.message
          : "Health endpoint unreachable";
      setHealthError(msg);
      setHealth(null);
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return;
        setHealth(data);
        setHealthError(null);
        setHealthLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        const msg =
          err instanceof ApiRequestError
            ? err.message
            : "Health endpoint unreachable";
        setHealthError(msg);
        setHealth(null);
        setHealthLoading(false);
      });
    return () => controller.abort();
  }, []);

  return (
    <div className="flex min-h-screen flex-col">
      <StatusHeader
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        healthLoading={healthLoading}
        healthError={healthError}
        onRefreshHealth={() => void handleRefreshHealth()}
      />

      <main className="mx-auto w-full max-w-[1380px] flex-1 px-4 py-6 sm:px-6">
        {activeTab === "console" ? (
          <ComplianceConsole health={health} />
        ) : (
          <BenchmarksDashboard />
        )}
      </main>

      <footer className="border-t border-slate-200/80 bg-white/70">
        <div className="mx-auto flex max-w-[1380px] flex-wrap items-center justify-between gap-2 px-4 py-3 text-[11px] text-slate-500 sm:px-6">
          <span>
            policy-rag-eval · Supabase Postgres (pgvector HNSW + GIN FTS + SQL RBAC) ·
            FastAPI · Ragas CI Gate
          </span>
          <span className="font-mono">
            Corpus: POPIA Act 4/2013 · BCEA Act 75/1997 · POL-SEC-AI-2026-01
          </span>
        </div>
      </footer>
    </div>
  );
}
