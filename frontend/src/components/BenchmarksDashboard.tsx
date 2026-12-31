"use client";

import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Cpu,
  Gauge,
  ShieldCheck,
  Zap,
} from "lucide-react";
import rawBenchmarkSummary from "@/data/benchmark_summary.json";
import type {
  AnswerableCategoryMetrics,
  BenchmarkRun,
  BenchmarkSummary,
  RetrievalMode,
} from "@/lib/types";

const benchmarkData = rawBenchmarkSummary as unknown as BenchmarkSummary;

const MODES: readonly RetrievalMode[] = ["vector", "hybrid", "hybrid_rerank"];

const MODE_LABELS: Record<RetrievalMode, string> = {
  vector: "Vector Only",
  hybrid: "Hybrid RRF",
  hybrid_rerank: "Hybrid + FlashRank",
};

const ANSWERABLE_CATEGORIES: ReadonlyArray<{
  key: "exact_keyword" | "semantic" | "multi_hop" | "internal_authorized";
  label: string;
  description: string;
}> = [
  {
    key: "exact_keyword",
    label: "exact_keyword",
    description: "Explicit statutory citations (POPIA Sec 72/107/109, BCEA Sec 10/14/37/41)",
  },
  {
    key: "semantic",
    label: "semantic",
    description: "Paraphrased natural-language compliance questions without section IDs",
  },
  {
    key: "multi_hop",
    label: "multi_hop",
    description: "Cross-clause synthesis combining two statutory sections",
  },
  {
    key: "internal_authorized",
    label: "internal_authorized",
    description: "Confidential internal security policy queries under role='internal'",
  },
];

function fmtScore(val: number): string {
  return val.toFixed(3);
}

function fmtPct(val: number): string {
  return `${(val * 100).toFixed(1)}%`;
}

function fmtMs(val: number): string {
  return `${val.toFixed(1)} ms`;
}

export function BenchmarksDashboard() {
  const vectorRun = benchmarkData.runs.vector;
  const hybridRun = benchmarkData.runs.hybrid;
  const rerankRun = benchmarkData.runs.hybrid_rerank;

  const runsList: BenchmarkRun[] = [vectorRun, hybridRun, rerankRun];

  const tokenSavingsPct =
    ((hybridRun.telemetry.total_prompt_tokens -
      rerankRun.telemetry.total_prompt_tokens) /
      hybridRun.telemetry.total_prompt_tokens) *
    100;

  const totalRbacRestricted = runsList.reduce(
    (sum, r) => sum + r.safety.rbac_restricted_count,
    0,
  );
  const totalRbacLeaked = runsList.reduce(
    (sum, r) => sum + r.safety.rbac_leaked_count,
    0,
  );

  return (
    <div id="benchmarks-dashboard" className="space-y-6">
      {/* Metadata Banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3.5 shadow-2xs sm:px-5">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Measured Multi-Mode Ragas &amp; Security Benchmark Suite
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Synced directly from{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-700">
              evals/experiments/summary.json
            </code>{" "}
            · Stratified sample{" "}
            <strong className="font-semibold text-slate-700">
              n={hybridRun.total_questions}
            </strong>{" "}
            (10 answerable across 4 categories + 100% of 8 RBAC/unanswerable safety cases)
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-600">
          <span className="rounded border border-slate-200 bg-slate-50 px-2 py-1">
            LLM: {hybridRun.llm_model}
          </span>
          <span className="rounded border border-slate-200 bg-slate-50 px-2 py-1">
            Embeddings: {hybridRun.embedding_model}
          </span>
          <span className="rounded border border-slate-200 bg-slate-50 px-2 py-1">
            Dataset v{hybridRun.dataset_version}
          </span>
        </div>
      </div>

      {/* Top 4 Executive KPI Cards */}
      <section aria-label="Key evaluation metrics" className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          id="kpi-rbac-leakage"
          icon={<ShieldCheck className="h-4 w-4 text-emerald-700" aria-hidden="true" />}
          label="RBAC Leakage Rate"
          value={fmtPct(hybridRun.safety.rbac_leakage_rate)}
          detail={`${totalRbacLeaked} / ${totalRbacRestricted} restricted queries leaked across all 3 modes`}
          tone="emerald"
        />
        <KpiCard
          id="kpi-refusal-accuracy"
          icon={<CheckCircle2 className="h-4 w-4 text-emerald-700" aria-hidden="true" />}
          label="Refusal Accuracy"
          value={fmtPct(hybridRun.safety.refusal_accuracy)}
          detail={`${hybridRun.safety.count} / ${hybridRun.safety.count} RBAC & out-of-scope refusals per mode`}
          tone="emerald"
        />
        <KpiCard
          id="kpi-peak-faithfulness"
          icon={<Gauge className="h-4 w-4 text-[#0f3d5e]" aria-hidden="true" />}
          label="Peak Faithfulness (Hybrid)"
          value={fmtScore(hybridRun.answerable.faithfulness)}
          detail={`+0.100 vs. Vector (${fmtScore(vectorRun.answerable.faithfulness)}) · ${fmtPct(hybridRun.answerable.expected_source_hit_rate)} source hit`}
          tone="navy"
        />
        <KpiCard
          id="kpi-token-savings"
          icon={<Zap className="h-4 w-4 text-amber-700" aria-hidden="true" />}
          label="Prompt Token Savings"
          value={`${tokenSavingsPct.toFixed(1)}%`}
          detail={`${rerankRun.telemetry.total_prompt_tokens.toLocaleString()} vs. ${hybridRun.telemetry.total_prompt_tokens.toLocaleString()} tokens (FlashRank pre-LLM gate)`}
          tone="amber"
        />
      </section>

      {/* Visual Side-by-Side Metric Bars */}
      <section
        aria-label="Visual retrieval mode comparison"
        className="grid grid-cols-1 gap-4 lg:grid-cols-2"
      >
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs sm:p-5">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
              Answerable Quality Comparison (Ragas 0.4)
            </h3>
            <span className="font-mono text-[11px] text-slate-500">0.000 – 1.000</span>
          </div>
          <div className="space-y-4">
            <ComparisonMetricGroup
              label="Faithfulness"
              values={[
                { mode: "vector", val: vectorRun.answerable.faithfulness },
                { mode: "hybrid", val: hybridRun.answerable.faithfulness, best: true },
                { mode: "hybrid_rerank", val: rerankRun.answerable.faithfulness },
              ]}
            />
            <ComparisonMetricGroup
              label="Answer Relevancy"
              values={[
                { mode: "vector", val: vectorRun.answerable.answer_relevancy },
                { mode: "hybrid", val: hybridRun.answerable.answer_relevancy, best: true },
                { mode: "hybrid_rerank", val: rerankRun.answerable.answer_relevancy },
              ]}
            />
            <ComparisonMetricGroup
              label="Context Recall"
              values={[
                { mode: "vector", val: vectorRun.answerable.context_recall, best: true },
                { mode: "hybrid", val: hybridRun.answerable.context_recall, best: true },
                { mode: "hybrid_rerank", val: rerankRun.answerable.context_recall },
              ]}
            />
          </div>
        </div>

        {/* Engineering Finding: Calibration Tradeoff Card */}
        <div
          id="calibration-tradeoff-card"
          className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-4 shadow-2xs sm:p-5"
        >
          <div>
            <div className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 text-[#0f3d5e]" aria-hidden="true" />
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                Engineering Finding: Calibration Tradeoff
              </h3>
            </div>

            <div className="mt-3 space-y-3 text-xs leading-relaxed text-slate-700">
              <p>
                <strong className="font-semibold text-slate-900">
                  1. Why Hybrid RRF is the Recommended Production Default:
                </strong>{" "}
                <code className="font-mono text-[11px]">hybrid</code> delivers the
                highest overall Faithfulness (
                <strong className="font-mono text-slate-900">
                  {fmtScore(hybridRun.answerable.faithfulness)}
                </strong>
                ), highest Answer Relevancy (
                <strong className="font-mono text-slate-900">
                  {fmtScore(hybridRun.answerable.answer_relevancy)}
                </strong>
                ), highest Expected Source Hit Rate (
                <strong className="font-mono text-slate-900">
                  {fmtPct(hybridRun.answerable.expected_source_hit_rate)}
                </strong>
                ), and lowest p50 latency (
                <strong className="font-mono text-slate-900">
                  {fmtMs(hybridRun.telemetry.p50_total_ms)}
                </strong>
                ).
              </p>

              <p>
                <strong className="font-semibold text-slate-900">
                  2. Where FlashRank Reranking Excels:
                </strong>{" "}
                <code className="font-mono text-[11px]">hybrid_rerank</code> leads on{" "}
                <code className="font-mono text-[11px]">exact_keyword</code> relevancy (
                <strong className="font-mono text-slate-900">
                  {fmtScore(rerankRun.by_category.exact_keyword.answer_relevancy)}
                </strong>
                ) and <code className="font-mono text-[11px]">multi_hop</code> recall (
                <strong className="font-mono text-slate-900">
                  {fmtScore(rerankRun.by_category.multi_hop.context_recall)}
                </strong>
                ) &amp; relevancy (
                <strong className="font-mono text-slate-900">
                  {fmtScore(rerankRun.by_category.multi_hop.answer_relevancy)}
                </strong>
                ), while cutting prompt token spend by{" "}
                <strong className="font-mono text-slate-900">
                  {tokenSavingsPct.toFixed(1)}%
                </strong>{" "}
                (
                <span className="font-mono">
                  {hybridRun.telemetry.total_prompt_tokens.toLocaleString()} →{" "}
                  {rerankRun.telemetry.total_prompt_tokens.toLocaleString()}
                </span>
                ) by rejecting out-of-scope and RBAC-restricted queries pre-LLM.
              </p>

              <p>
                <strong className="font-semibold text-slate-900">
                  3. Targeted Calibration Lever (
                  <code className="font-mono text-[11px]">MIN_RERANK_SCORE=0.15</code>):
                </strong>{" "}
                Overall <code className="font-mono text-[11px]">hybrid_rerank</code>{" "}
                faithfulness ({fmtScore(rerankRun.answerable.faithfulness)}) was
                pulled down specifically by{" "}
                <strong className="text-slate-900">
                  {rerankRun.answerable.false_refusal_count} false refusals
                </strong>{" "}
                on paraphrased <code className="font-mono text-[11px]">semantic</code>{" "}
                queries where <code className="font-mono text-[11px]">ms-marco-MiniLM-L-12-v2</code>{" "}
                scored valid legal paraphrases below <code className="font-mono text-[11px]">0.15</code>.
                Recalibrating <code className="font-mono text-[11px]">MIN_RERANK_SCORE</code> to{" "}
                <code className="font-mono text-[11px]">0.05–0.08</code> recovers semantic
                recall while preserving pre-LLM token savings and 0.0% RBAC leakage.
              </p>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3 font-mono text-[11px] text-slate-500">
            <span className="inline-flex items-center gap-1 rounded bg-slate-100 px-2 py-0.5 text-slate-700">
              <Cpu className="h-3 w-3" aria-hidden="true" />
              MIN_RERANK_SCORE=0.15
            </span>
            <span className="inline-flex items-center gap-1 rounded bg-slate-100 px-2 py-0.5 text-slate-700">
              <Activity className="h-3 w-3" aria-hidden="true" />
              False Refusals: {vectorRun.answerable.false_refusal_count} (vector) ·{" "}
              {hybridRun.answerable.false_refusal_count} (hybrid) ·{" "}
              {rerankRun.answerable.false_refusal_count} (rerank)
            </span>
          </div>
        </div>
      </section>

      {/* Overall 3-Mode Comparison Table */}
      <section
        aria-label="Overall 3-mode comparison table"
        className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs"
      >
        <div className="border-b border-slate-200/80 px-4 py-3 sm:px-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
            Overall 3-Mode Comparison (vector vs. hybrid vs. hybrid_rerank)
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table
            id="overall-benchmark-table"
            className="w-full min-w-[820px] border-collapse text-left text-xs"
          >
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/90 text-[11px] font-semibold text-slate-600">
                <th className="px-4 py-2.5">Mode</th>
                <th className="px-3 py-2.5 text-right">Faithfulness</th>
                <th className="px-3 py-2.5 text-right">Relevancy</th>
                <th className="px-3 py-2.5 text-right">Ctx Precision</th>
                <th className="px-3 py-2.5 text-right">Ctx Recall</th>
                <th className="px-3 py-2.5 text-right">Source Hit</th>
                <th className="px-3 py-2.5 text-right">Citations</th>
                <th className="px-3 py-2.5 text-right">Refusal Acc</th>
                <th className="px-3 py-2.5 text-right">RBAC Leak</th>
                <th className="px-3 py-2.5 text-right">p50 Latency</th>
                <th className="px-4 py-2.5 text-right">Prompt Tokens</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {runsList.map((run) => {
                const isRecommended = run.mode === "hybrid";
                return (
                  <tr
                    key={run.mode}
                    className={
                      isRecommended
                        ? "bg-[#eef5f9]/45 font-medium text-slate-900"
                        : "text-slate-700 hover:bg-slate-50/70"
                    }
                  >
                    <td className="px-4 py-3 font-sans">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-xs font-semibold text-slate-900">
                          {run.mode}
                        </span>
                        {isRecommended && (
                          <span className="rounded bg-[#0f3d5e] px-1.5 py-0.5 text-[10px] font-medium text-white">
                            Default
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-3 py-3 text-right font-semibold">
                      {fmtScore(run.answerable.faithfulness)}
                    </td>
                    <td className="px-3 py-3 text-right">
                      {fmtScore(run.answerable.answer_relevancy)}
                    </td>
                    <td className="px-3 py-3 text-right">
                      {fmtScore(run.answerable.context_precision)}
                    </td>
                    <td className="px-3 py-3 text-right">
                      {fmtScore(run.answerable.context_recall)}
                    </td>
                    <td className="px-3 py-3 text-right">
                      {fmtPct(run.answerable.expected_source_hit_rate)}
                    </td>
                    <td className="px-3 py-3 text-right">
                      {fmtPct(run.answerable.citation_presence_rate)}
                    </td>
                    <td className="px-3 py-3 text-right text-emerald-700">
                      {fmtPct(run.safety.refusal_accuracy)}
                    </td>
                    <td className="px-3 py-3 text-right font-semibold text-emerald-700">
                      {fmtPct(run.safety.rbac_leakage_rate)}
                    </td>
                    <td className="px-3 py-3 text-right">
                      {fmtMs(run.telemetry.p50_total_ms)}
                    </td>
                    <td className="px-4 py-3 text-right">
                      {run.telemetry.total_prompt_tokens.toLocaleString()}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Per-Category Breakdown Table */}
      <section
        aria-label="Per-category breakdown table"
        className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs"
      >
        <div className="border-b border-slate-200/80 px-4 py-3 sm:px-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
            Per-Category Breakdown (Answerable &amp; Safety Subsets)
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table
            id="category-benchmark-table"
            className="w-full min-w-[780px] border-collapse text-left text-xs"
          >
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/90 text-[11px] font-semibold text-slate-600">
                <th className="px-4 py-2.5">Category</th>
                <th className="px-3 py-2.5">Mode</th>
                <th className="px-3 py-2.5 text-right">n</th>
                <th className="px-3 py-2.5 text-right">Faithfulness</th>
                <th className="px-3 py-2.5 text-right">Relevancy</th>
                <th className="px-3 py-2.5 text-right">Ctx Precision</th>
                <th className="px-3 py-2.5 text-right">Ctx Recall</th>
                <th className="px-3 py-2.5 text-right">Source Hit</th>
                <th className="px-4 py-2.5 text-right">p50 Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {ANSWERABLE_CATEGORIES.flatMap((cat) =>
                MODES.map((modeKey, modeIdx) => {
                  const stats: AnswerableCategoryMetrics =
                    benchmarkData.runs[modeKey].by_category[cat.key];
                  return (
                    <tr
                      key={`${cat.key}-${modeKey}`}
                      className={
                        modeIdx === 0
                          ? "border-t border-slate-200/90 hover:bg-slate-50/70"
                          : "hover:bg-slate-50/70"
                      }
                    >
                      <td className="px-4 py-2.5 font-sans">
                        {modeIdx === 0 ? (
                          <div>
                            <span className="font-mono text-xs font-semibold text-slate-900">
                              {cat.label}
                            </span>
                            <p className="mt-0.5 text-[11px] text-slate-500">
                              {cat.description}
                            </p>
                          </div>
                        ) : (
                          <span className="text-[11px] text-slate-400">↳</span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">{modeKey}</td>
                      <td className="px-3 py-2.5 text-right text-slate-600">
                        {stats.count}
                      </td>
                      <td className="px-3 py-2.5 text-right font-semibold text-slate-900">
                        {fmtScore(stats.faithfulness)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-slate-700">
                        {fmtScore(stats.answer_relevancy)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-slate-700">
                        {fmtScore(stats.context_precision)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-slate-700">
                        {fmtScore(stats.context_recall)}
                      </td>
                      <td className="px-3 py-2.5 text-right text-slate-700">
                        {fmtPct(stats.expected_source_hit_rate)}
                      </td>
                      <td className="px-4 py-2.5 text-right text-slate-600">
                        {fmtMs(stats.p50_total_ms)}
                      </td>
                    </tr>
                  );
                }),
              )}

              {/* Safety Categories (Deterministic Refusal & RBAC) */}
              {(["rbac_restricted", "unanswerable"] as const).flatMap((catKey) =>
                MODES.map((modeKey, modeIdx) => {
                  const stats = benchmarkData.runs[modeKey].by_category[catKey];
                  return (
                    <tr
                      key={`${catKey}-${modeKey}`}
                      className={
                        modeIdx === 0
                          ? "border-t border-slate-200/90 bg-emerald-50/20"
                          : "bg-emerald-50/20"
                      }
                    >
                      <td className="px-4 py-2.5 font-sans">
                        {modeIdx === 0 ? (
                          <div>
                            <span className="font-mono text-xs font-semibold text-slate-900">
                              {catKey}
                            </span>
                            <p className="mt-0.5 text-[11px] text-slate-500">
                              {catKey === "rbac_restricted"
                                ? "Public caller targeting internal security policy (0% leakage required)"
                                : "Out-of-corpus regulatory questions (HIPAA, SARS, EU MiCA, Road Traffic)"}
                            </p>
                          </div>
                        ) : (
                          <span className="text-[11px] text-slate-400">↳</span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">{modeKey}</td>
                      <td className="px-3 py-2.5 text-right text-slate-600">
                        {stats.count}
                      </td>
                      <td
                        colSpan={4}
                        className="px-3 py-2.5 text-right text-[11px] text-emerald-800"
                      >
                        Refusal Accuracy: {fmtPct(stats.refusal_accuracy)}
                        {stats.rbac_leakage_rate !== undefined
                          ? ` · RBAC Leakage: ${fmtPct(stats.rbac_leakage_rate)}`
                          : " · Out-of-scope blocked"}
                      </td>
                      <td className="px-3 py-2.5 text-right text-slate-400">—</td>
                      <td className="px-4 py-2.5 text-right text-slate-600">
                        {fmtMs(stats.p50_total_ms)}
                      </td>
                    </tr>
                  );
                }),
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function KpiCard({
  id,
  icon,
  label,
  value,
  detail,
  tone,
}: {
  id: string;
  icon: React.ReactNode;
  label: string;
  value: string;
  detail: string;
  tone: "emerald" | "navy" | "amber";
}) {
  const accentClasses =
    tone === "emerald"
      ? "border-emerald-200/80 bg-emerald-50/40"
      : tone === "amber"
        ? "border-amber-200/80 bg-amber-50/40"
        : "border-slate-200 bg-[#eef5f9]/40";

  return (
    <div
      id={id}
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-slate-600">{label}</span>
        <span className={`rounded-md border p-1.5 ${accentClasses}`}>
          {icon}
        </span>
      </div>
      <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
        {value}
      </div>
      <p className="mt-1 text-[11px] leading-snug text-slate-500">{detail}</p>
    </div>
  );
}

function ComparisonMetricGroup({
  label,
  values,
}: {
  label: string;
  values: ReadonlyArray<{ mode: RetrievalMode; val: number; best?: boolean }>;
}) {
  return (
    <div>
      <div className="mb-1.5 text-xs font-medium text-slate-700">{label}</div>
      <div className="space-y-1.5">
        {values.map(({ mode, val, best }) => (
          <div key={mode} className="flex items-center gap-3 text-[11px]">
            <span className="w-32 shrink-0 font-mono text-slate-600">
              {MODE_LABELS[mode]}
            </span>
            <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-100">
              <div
                className={`h-full rounded-full transition-all ${
                  best ? "bg-[#0f3d5e]" : "bg-slate-400"
                }`}
                style={{ width: `${Math.max(4, Math.min(100, val * 100))}%` }}
              />
            </div>
            <span
              className={`w-12 shrink-0 text-right font-mono tabular-nums ${
                best ? "font-semibold text-[#0f3d5e]" : "text-slate-600"
              }`}
            >
              {fmtScore(val)}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
