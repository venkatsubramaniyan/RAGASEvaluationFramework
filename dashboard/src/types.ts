export type Pipeline = 'dataset_generation' | 'evaluation_scoring' | 'ingestion' | string

export interface Totals {
  logical_llm_calls?: number | null
  embedding_calls?: number | null
  http_attempts?: number | null
  http_retries?: number | null
  structured_output_retries?: number | null
  input_tokens?: number | null
  output_tokens?: number | null
  total_tokens?: number | null
  cached_input_tokens?: number | null
  reasoning_tokens?: number | null
  usage_complete?: boolean | null
  cached_input_complete?: boolean | null
  reasoning_complete?: boolean | null
  known_cost_usd?: string | null
  cost_usd?: string | null
  cost_complete?: boolean | null
  http_duration_seconds?: number | null
  rate_limiter_wait_seconds?: number | null
}

export interface LogicalCall {
  logical_call_id: string
  sample_id: string | null
  metric: string | null
  component: string | null
  operation: string | null
  model: string | null
  endpoint: string | null
  status: string
  duration_seconds: number | null
  http_attempt_count: number
  http_attempts: Array<string | null>
  input_tokens: number | null
  output_tokens: number | null
  total_tokens: number | null
  cost_usd: string | null
}

export interface HttpAttempt {
  event_id?: string
  timestamp?: string
  execution_id?: string
  sample_id?: string | null
  metric?: string | null
  model?: string | null
  endpoint?: string | null
  logical_call_id?: string | null
  sdk_request_id?: string | null
  sdk_retry_index?: number
  http_attempt_id?: string
  status_code?: number | null
  failure?: string | null
  duration_seconds?: number
  rate_limiter_wait_seconds?: number
  provider_request_id?: string | null
  usage?: {
    input_tokens?: number | null
    output_tokens?: number | null
    total_tokens?: number | null
    cached_input_tokens?: number | null
    reasoning_tokens?: number | null
  } | null
  cost?: string | null
  pricing_id?: string
}

export interface MetricTelemetry {
  totals?: Totals | null
  executions?: Array<{
    status?: string
    duration_seconds?: number | null
    score?: number | null
  }>
}

export interface SampleTelemetry {
  totals?: Totals | null
  executions?: Array<{ status?: string; resumed?: boolean; duration_seconds?: number | null }>
  metrics?: Record<string, MetricTelemetry>
}

export interface IndexManifest {
  schema_version: number
  collection_name: string
  collection_id: string
  source_documents: Array<{ name: string; sha256: string }>
  embedding_model: string
  embedding_dimensions: number
  chunking: { chunk_size: number; chunk_overlap: number; encoding: string }
  distance_metric: string
  indexed_chunk_count: number
  indexed_content_sha256: string
  index_fingerprint: string
  created_at: string
  ingestion_run_id: string
}

export interface DashboardSample {
  sample_id: string
  status: string
  category?: string | null
  scenario_type?: string | null
  severity?: string | null
  user_input?: string | null
  reference?: string | null
  response?: string | null
  reference_contexts?: string[] | null
  source?: { document?: string; pages?: number[]; clauses?: string } | null
  retrieved_contexts: Array<{
    chunk_id: string
    text: string | null
    source: { document: string; page_number: number } | null
  }>
  scores: Record<string, number | null>
  duration_seconds?: number | null
  totals?: Totals | null
  metrics: Record<string, {
    score: number | null
    status: string | null
    duration_seconds: number | null
    totals: Totals | null
    logical_calls: LogicalCall[]
  }>
  dataset_joined: boolean
}

export interface DashboardRun {
  run_id: string
  pipeline: Pipeline
  status: string
  manifest?: Record<string, unknown> | null
  summary?: Record<string, unknown> | null
  telemetry?: {
    status?: string
    currency?: string
    pricing_id?: string
    history_complete?: boolean
    totals?: Totals | null
    models?: Record<string, Totals | null>
    samples?: Record<string, SampleTelemetry>
    metrics?: Record<string, MetricTelemetry>
    executions?: Record<string, {
      started_at?: string
      resumed?: boolean
      status?: string
      totals?: Totals | null
    }>
    http_attempts?: HttpAttempt[]
  } | null
  telemetry_events?: Array<Record<string, unknown>>
  logical_calls?: LogicalCall[]
  samples: DashboardSample[]
  linked_runs?: { generation?: string | null; ingestion?: string | null }
  dataset_hash?: string | null
  dataset_path?: string | null
  dataset_provenance_status?: 'verified' | 'unknown' | string
  index?: IndexManifest | null
  scores?: Record<string, number | null> | null
  sample_ids?: string[]
  duration_seconds?: number | null
  cost_scope?: {
    evaluation_cost_usd: string | null
    end_to_end_cost_usd: string | null
    end_to_end_cost_complete: boolean
    linked_cost_run_ids: string[]
  }
  artifact_paths?: Record<string, string>
}

export interface DashboardDataset {
  sha256: string
  path: string
  complete: boolean
  sample_count: number
  samples: Array<Record<string, unknown>>
  provenance: {
    generation_run_id: string
    index: IndexManifest
    retrieved_chunks: Record<string, { document: string; page_number: number }>
  } | null
  provenance_status: string
}

export interface DashboardData {
  schema_version: number
  exported_at: string
  pricing: {
    version: string
    currency: string
    models: Record<string, Record<string, string>>
  } | null
  datasets: DashboardDataset[]
  index_manifests: IndexManifest[]
  runs: DashboardRun[]
  quality_gates: { configured: boolean; artifacts: string[] }
  diagnostics: Array<{ severity: string; code: string; path: string; message: string }>
}

export type LoadState =
  | { status: 'loading' }
  | { status: 'ready'; data: DashboardData }
  | { status: 'missing' }
  | { status: 'invalid' }
  | { status: 'error'; message: string }
