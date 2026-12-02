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

export interface QualityGateMetricResult {
  score: number | null
  minimum_score: number | null
  status: 'pass' | 'fail' | 'not_evaluated'
  observed_sample_count?: number
}

export interface QualityGateSampleResult {
  sample_id: string
  category?: string | null
  scenario_type?: string | null
  severity?: string | null
  evaluation_status: string
  sample_gate_status: string
  sample_metrics: Record<string, QualityGateMetricResult>
  critical_gate_status: string
  critical_metrics: Record<string, QualityGateMetricResult>
  business_checks: Record<string, {
    metric: string
    score: number | null
    minimum_score: number | null
    status: string
  }>
}

export interface QualityGateResult {
  schema_version: number
  artifact_type: 'quality_gate_result'
  artifact_path: string
  proposal_id: string
  created_at?: string | null
  overall_status: 'pass' | 'fail' | 'incomplete'
  metric_order: string[]
  dataset: {
    sha256: string
    split: string
    sample_count: number | null
    generation_run_id: string | null
    index_fingerprint: string
    provenance_sha256: string
  }
  run: {
    run_id: string
    model: string | null
    status: string
    completed_samples: number | null
    failed_samples: number | null
    duration_seconds: number | null
    results_status: string
    summary_status: string
    validation_status: string
  }
  thresholds: {
    status: string
    enforcement_enabled: boolean
    approved: boolean
  }
  levels: {
    sample: {
      status: string
      sample_count: number | null
      passed_samples?: number
      failed_samples?: number
      incomplete_samples?: number
      by_category?: Record<string, {
        sample_count: number | null
        passed_samples: number | null
        failed_samples: number | null
        incomplete_samples: number | null
      }>
      samples: QualityGateSampleResult[]
    }
    aggregate: {
      status: string
      sample_count: number | null
      metrics: Record<string, QualityGateMetricResult>
    }
    critical: {
      status: string
      sample_count: number | null
      passed_samples?: number
      failed_samples?: number
      incomplete_samples?: number
      by_category?: Record<string, {
        sample_count: number | null
        passed_samples: number | null
        failed_samples: number | null
        incomplete_samples: number | null
      }>
      severity_values: string[]
      samples: QualityGateSampleResult[]
    }
  }
  telemetry_completeness: {
    artifact_status: string
    history_complete: boolean | null
    usage_complete: boolean | null
    cost_complete: boolean | null
    totals: Totals | null
  }
  enforcement: {
    enabled: boolean
    approved: boolean
    status: string
    would_pass: boolean | null
  }
}

export interface JudgeComparisonReport {
  schema_version: number
  artifact_type: 'judge_comparison'
  artifact_path: string
  comparison_id: string | null
  comparison_status: 'complete' | 'incomplete'
  dataset: {
    sha256: string
    split: string
    sample_count: number | null
    generation_run_id: string | null
    index_fingerprint: string
    provenance_sha256: string
  }
  metric_order: string[]
  metric_duration_scope?: string
  judges: Record<'gpt4o' | 'gpt5', {
    run_id: string
    model: string | null
    status: string | null
    duration_seconds: number | null
    total_samples: number | null
    completed_samples: number | null
    failed_samples: number | null
    missing_samples: number | null
    failure_rate: number | null
    incomplete_rate: number | null
    telemetry_status: string | null
    summary_status: string
    history_complete: boolean | null
    usage_complete: boolean | null
    cost_complete: boolean | null
    totals: Totals | null
    metric_usage: Record<string, {
      totals: Totals | null
      duration_seconds: number | null
      execution_count: number | null
      failed_executions: number | null
    }>
  }>
  aggregate_differences: Record<string, {
    gpt4o_run_aggregate: number | null
    gpt5_run_aggregate: number | null
    paired_gpt4o_mean: number | null
    paired_gpt5_mean: number | null
    paired_sample_count: number
    delta_gpt5_minus_gpt4o: number | null
    delta_status: string
  }>
  per_sample: Array<{
    sample_id: string
    category: string | null
    severity: string | null
    gpt4o_status: string | null
    gpt5_status: string | null
    metrics: Record<string, {
      gpt4o_score: number | null
      gpt5_score: number | null
      delta_gpt5_minus_gpt4o: number | null
    }>
  }>
}

export interface ExperimentMetricChange {
  baseline_score: number | null
  experiment_score: number | null
  delta: number | null
  status: 'improved' | 'regressed' | 'unchanged' | 'not_evaluated'
}

export interface ExperimentMetricSummary {
  paired_sample_count: number
  baseline_paired_mean: number | null
  experiment_paired_mean: number | null
  mean_delta: number | null
  improvements: number
  regressions: number
  unchanged: number
  delta_status: 'comparable' | 'incomplete_pair_coverage'
}

export interface ExperimentSampleComparison {
  sample_id: string
  category: string | null
  scenario_type: string | null
  severity: string | null
  baseline_scored: boolean
  experiment_scored: boolean
  metrics: Record<string, ExperimentMetricChange>
  improved_metrics: string[]
  regressed_metrics: string[]
  critical_improved: boolean
  critical_regressed: boolean
  response_changed: boolean
  baseline_response_sha256: string | null
  experiment_response_sha256: string | null
  response_length_chars_delta: number
  retrieved_contexts_changed: boolean
  baseline_context_count: number
  experiment_context_count: number
  retrieved_context_count_delta: number
  added_context_sha256: string[]
  removed_context_sha256: string[]
  added_chunk_ids: string[]
  removed_chunk_ids: string[]
  evidence_assessment: string
}

export interface ExperimentTelemetry {
  artifact_status: string
  status: string
  history_complete: boolean | null
  totals: Totals | null
  execution_duration_seconds: number | null
  sample_latency_seconds: {
    sample_count: number
    mean: number
    p50: number
    p95: number
    maximum: number
  } | null
  events_status?: string
  metric_usage?: Record<string, {
    totals: Totals | null
    execution_count: number
    failed_executions: number
    duration_seconds: number | null
  }>
}

export interface ExperimentScoringRun {
  run_id: string
  model: string | null
  status: string
  complete: boolean
  summary_status: string
  results_status: string
  completed_samples: number
  failed_samples: number
  missing_samples: number
  duration_seconds: number | null
  aggregate_scores: Record<string, number | null>
  telemetry: ExperimentTelemetry
}

export interface ExperimentIndexSummary {
  collection_name: string | null
  collection_id: string | null
  index_fingerprint: string
  indexed_content_sha256: string
  indexed_chunk_count: number | null
  source_documents: Array<{ name: string; sha256: string }>
  embedding_model: string | null
  embedding_dimensions: number | null
  chunking: { chunk_size: number; chunk_overlap: number; encoding: string }
  distance_metric: string | null
  ingestion_run_id: string | null
  retrieval_top_k: number | null
}

export interface ExperimentCostComponent {
  cost_usd: string | null
  cost_complete: boolean
}

export interface ExperimentSideCosts {
  index_ingestion?: ExperimentCostComponent
  generation?: ExperimentCostComponent
  evaluation?: ExperimentCostComponent
  end_to_end_cost_usd?: string | null
  end_to_end_cost_complete?: boolean
  incremental_index_cost_usd?: string | null
  incremental_cost_usd?: string | null
  incremental_cost_complete?: boolean
  index_reused?: boolean
}

export interface ExperimentComparisonReport {
  schema_version: number
  artifact_type: 'experiment_comparison'
  artifact_path: string
  experiment_id: string
  created_at: string | null
  comparison_status: 'complete' | 'incomplete'
  experiment_type: 'chunking' | 'retrieval'
  dataset: {
    split: string
    sample_count: number
    golden_dataset_sha256: string
    baseline_dataset_sha256: string
    experiment_dataset_sha256: string
    paired_sample_count: number
  }
  metric_order: string[]
  configuration: {
    baseline: {
      chunking: { chunk_size: number; chunk_overlap: number; encoding: string }
      retrieval_top_k: number
      generation_max_output_tokens: number
      generation_prompt_sha256: string
    }
    experiment: {
      chunking: { chunk_size: number; chunk_overlap: number; encoding: string }
      retrieval_top_k: number
      generation_max_output_tokens: number
      generation_prompt_sha256: string
    }
  }
  index_strategy: 'new_isolated_index' | 'reuse_verified_baseline_index'
  indexes: {
    baseline: ExperimentIndexSummary
    experiment: ExperimentIndexSummary
  }
  runs: {
    baseline_generation: {
      run_id: string
      dataset_hash: string
      sample_count: number
      provenance_sha256: string
      index_fingerprint: string
      telemetry: ExperimentTelemetry
    }
    experiment_generation: {
      run_id: string
      dataset_hash: string
      sample_count: number
      provenance_sha256: string
      index_fingerprint: string
      telemetry: ExperimentTelemetry
    }
    baseline_scoring: ExperimentScoringRun
    experiment_scoring: ExperimentScoringRun
  }
  aggregate_metrics: Record<string, ExperimentMetricSummary>
  critical_scenarios: {
    sample_count: number
    regressed_sample_ids: string[]
    improved_sample_ids: string[]
    mixed_change_sample_ids: string[]
    metrics: Record<string, ExperimentMetricSummary>
  }
  per_sample: ExperimentSampleComparison[]
  resources: Partial<Record<'baseline' | 'experiment', Record<string, ExperimentTelemetry>>>
  costs: Partial<Record<'baseline' | 'experiment', ExperimentSideCosts>>
  interpretation: {
    automatic_quality_verdict: null
    evidence_assessment: string
    note: string
    review_categories: string[]
  }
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
  quality_gates: {
    configured: boolean
    artifacts: string[]
    results?: QualityGateResult[]
  }
  judge_comparisons?: JudgeComparisonReport[]
  experiment_comparisons?: ExperimentComparisonReport[]
  diagnostics: Array<{ severity: string; code: string; path: string; message: string }>
}

export type LoadState =
  | { status: 'loading' }
  | { status: 'ready'; data: DashboardData }
  | { status: 'missing' }
  | { status: 'invalid' }
  | { status: 'error'; message: string }
