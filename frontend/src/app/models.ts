export interface RetrievedChunk {
  chunk_id: string;
  source_id: string;
  source_type: 'document' | 'sql_row';
  title: string;
  content: string;
  metadata: Record<string, unknown>;
  dense_score: number;
  bm25_score: number;
  rrf_score: number;
  rerank_score: number;
}

export interface RetrievalPlan {
  original_query: string;
  effective_query: string;
  token_count: number;
  route: string;
  is_short_query: boolean;
  vector_threshold: number;
  top_k: number;
  dense_weight: number;
  bm25_weight: number;
  applied_rules: string[];
  reasoning: string;
}

export interface SqlExecutionTrace {
  generated_sql: string | null;
  validated: boolean;
  blocked_reason: string | null;
  referenced_tables: string[];
  referenced_columns: string[];
  row_count: number;
  rows_preview: Record<string, unknown>[];
}

export interface ClaimAudit {
  claim: string;
  verdict: 'entailed' | 'contradicted' | 'unsupported';
  entailment_score: number;
  contradiction_score: number;
  neutral_score: number;
  supporting_chunk_ids: string[];
  method: string;
  note: string;
}

export interface AuditReport {
  draft_answer: string;
  final_answer: string;
  overall_status: string;
  grounding_score: number;
  entailed_count: number;
  contradicted_count: number;
  unsupported_count: number;
  claims: ClaimAudit[];
  failure_reasons: string[];
  suggested_rewrite_hint: string | null;
}

export interface ThinkingStep {
  iteration: number;
  stage: string;
  status: string;
  duration_ms: number;
  summary: string;
  details: Record<string, unknown>;
}

export interface QueryResponse {
  trace_id: string;
  query: string;
  final_answer: string;
  status: string;
  grounding_score: number;
  iterations: number;
  rule_ids_applied: string[];
  new_rule_learned: Record<string, unknown> | null;
  retrieval_plan: RetrievalPlan;
  sql_trace: SqlExecutionTrace | null;
  evidence: RetrievedChunk[];
  audit: AuditReport;
  thinking_trace: ThinkingStep[];
  latency_ms: number;
  backends: Record<string, string>;
}

export interface VerifyResponse {
  trace_id: string;
  audit: AuditReport;
  evidence: RetrievedChunk[];
  latency_ms: number;
}

export interface DemoPreset {
  id: string;
  pillar: string;
  title: string;
  description: string;
  endpoint: '/query' | '/verify';
  payload: Record<string, unknown>;
  expected_highlight: string;
}

export interface RuleRecord {
  rule_id: string;
  pattern: string;
  rule_type: string;
  instruction: string;
  rewrite_hint: string;
  preferred_route: string;
  source: string;
  hit_count: number;
  active: boolean;
  created_at: string;
  updated_at: string;
}

export interface MetadataTableRecord {
  table_name: string;
  description: string;
  allowed_columns: string[];
  sensitive_columns: string[];
  row_count: number;
}

export interface UserProfile {
  user_id: string;
  email: string;
  full_name: string;
  role: 'admin' | 'viewer';
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in_minutes: number;
  user: UserProfile;
}
