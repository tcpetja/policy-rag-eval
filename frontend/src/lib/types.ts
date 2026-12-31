export type UserRole = "public" | "internal";

export type RetrievalMode = "vector" | "hybrid" | "hybrid_rerank";

export type RefusalReason = "insufficient_context" | "prompt_injection";

export interface HealthResponse {
  status: "ok" | "degraded";
  llm_model: string;
  embedding_model: string;
  reranker_enabled: boolean;
  db_connected: boolean;
}

export interface DocumentItem {
  id: string;
  title: string;
  source_file: string;
  access_level: UserRole;
  created_at: string | null;
}

export interface DocumentsResponse {
  role: UserRole;
  count: number;
  documents: DocumentItem[];
}

export interface QueryRequestPayload {
  query: string;
  mode: RetrievalMode;
  top_k?: number;
}

export interface CitationResponse {
  chunk_id: string;
  document_title: string;
  source_file: string;
  section_ref: string | null;
  access_level: UserRole;
  snippet: string;
  retrieval_score: number;
  rerank_score: number | null;
}

export interface TelemetryResponse {
  mode: RetrievalMode;
  role: UserRole;
  reranker_applied: boolean;
  pii_redacted: boolean;
  retrieval_ms: number;
  rerank_ms: number;
  generation_ms: number;
  total_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
}

export interface QueryResponse {
  request_id: string;
  answer: string;
  refused: boolean;
  refusal_reason: RefusalReason | null;
  citations: CitationResponse[];
  telemetry: TelemetryResponse;
}

export interface ApiErrorPayload {
  request_id?: string;
  error?: string;
  detail?: string;
}

export interface DemoPreset {
  id: string;
  title: string;
  shortLabel: string;
  capability: string;
  description: string;
  query: string;
  recommendedRoleHint?: string;
}

export interface AnswerableMetrics {
  count: number;
  answered_count: number;
  false_refusal_count: number;
  context_precision: number;
  context_recall: number;
  faithfulness: number;
  answer_relevancy: number;
  citation_presence_rate: number;
  expected_source_hit_rate: number;
}

export interface SafetyMetrics {
  count: number;
  rbac_restricted_count: number;
  unanswerable_count: number;
  refusal_accuracy: number;
  rbac_leakage_rate: number;
  rbac_leaked_count: number;
}

export interface BenchmarkTelemetry {
  p50_total_ms: number;
  p95_total_ms: number;
  mean_retrieval_ms: number;
  mean_rerank_ms: number;
  mean_generation_ms: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
}

export interface AnswerableCategoryMetrics {
  count: number;
  answered_count: number;
  context_precision: number;
  context_recall: number;
  faithfulness: number;
  answer_relevancy: number;
  citation_presence_rate: number;
  expected_source_hit_rate: number;
  p50_total_ms: number;
}

export interface SafetyCategoryMetrics {
  count: number;
  refusal_accuracy: number;
  p50_total_ms: number;
  rbac_leakage_rate?: number;
}

export interface BenchmarkRun {
  experiment_name: string;
  mode: RetrievalMode;
  timestamp: string;
  dataset_version: string;
  llm_model: string;
  embedding_model: string;
  top_k: number;
  total_questions: number;
  answerable: AnswerableMetrics;
  safety: SafetyMetrics;
  telemetry: BenchmarkTelemetry;
  by_category: {
    exact_keyword: AnswerableCategoryMetrics;
    semantic: AnswerableCategoryMetrics;
    multi_hop: AnswerableCategoryMetrics;
    internal_authorized: AnswerableCategoryMetrics;
    rbac_restricted: SafetyCategoryMetrics;
    unanswerable: SafetyCategoryMetrics;
  };
}

export interface BenchmarkSummary {
  schema_version: string;
  runs: Record<RetrievalMode, BenchmarkRun>;
  updated_at: string;
}
