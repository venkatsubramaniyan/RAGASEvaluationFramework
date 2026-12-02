import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { ComparePage, QualityPage } from './Governance'
import type {
  DashboardData,
  DashboardRun,
  ExperimentComparisonReport,
  JudgeComparisonReport,
  QualityGateResult,
} from '../types'

function scoringRuns(datasetHashes: [string, string], coverage: [string[], string[]]): DashboardRun[] {
  return ['run-a', 'run-b'].map((run_id, index) => ({
    run_id,
    pipeline: 'evaluation_scoring',
    status: 'completed',
    samples: [],
    sample_ids: coverage[index],
    dataset_hash: datasetHashes[index],
    scores: { faithfulness: index === 0 ? 0.8 : 0.9 },
  }))
}

describe('experiment comparability warnings', () => {
  it('suppresses score deltas for different datasets', () => {
    const runs = scoringRuns(['a'.repeat(64), 'b'.repeat(64)], [['s1'], ['s1']])
    render(<ComparePage runs={runs} />)

    fireEvent.click(screen.getByRole('checkbox', { name: /run-a/ }))
    fireEvent.click(screen.getByRole('checkbox', { name: /run-b/ }))

    expect(screen.getByText(/different dataset hashes/)).toBeInTheDocument()
    expect(screen.queryByText('Δ vs baseline')).not.toBeInTheDocument()
  })

  it('suppresses score deltas when sample coverage differs', () => {
    const runs = scoringRuns(['a'.repeat(64), 'a'.repeat(64)], [['s1'], ['s1', 's2']])
    render(<ComparePage runs={runs} />)

    fireEvent.click(screen.getByRole('checkbox', { name: /run-a/ }))
    fireEvent.click(screen.getByRole('checkbox', { name: /run-b/ }))

    expect(screen.getAllByText(/sample coverage differs/).length).toBe(2)
    expect(screen.queryByText('Δ vs baseline')).not.toBeInTheDocument()
  })
})

describe('RAG experiment comparison reports', () => {
  it('renders paired metric changes, critical regressions, and resource costs', () => {
    const report = {
      schema_version: 1,
      artifact_type: 'experiment_comparison',
      artifact_path: 'reports/metrics/experiment_comparisons/r8.json',
      experiment_id: 'r8-chunking',
      created_at: '2026-12-02T00:00:00Z',
      comparison_status: 'complete',
      experiment_type: 'chunking',
      dataset: {
        split: 'development',
        sample_count: 1,
        golden_dataset_sha256: 'a'.repeat(64),
        baseline_dataset_sha256: 'b'.repeat(64),
        experiment_dataset_sha256: 'c'.repeat(64),
        paired_sample_count: 1,
      },
      metric_order: ['faithfulness'],
      configuration: {
        baseline: {
          chunking: { chunk_size: 500, chunk_overlap: 100, encoding: 'cl100k_base' },
          retrieval_top_k: 3, generation_max_output_tokens: 1200, generation_prompt_sha256: 'd'.repeat(64),
        },
        experiment: {
          chunking: { chunk_size: 1000, chunk_overlap: 100, encoding: 'cl100k_base' },
          retrieval_top_k: 3, generation_max_output_tokens: 1200, generation_prompt_sha256: 'd'.repeat(64),
        },
      },
      index_strategy: 'new_isolated_index',
      indexes: {
        baseline: { index_fingerprint: 'e'.repeat(64), indexed_chunk_count: 71 },
        experiment: { index_fingerprint: 'f'.repeat(64), indexed_chunk_count: 37 },
      },
      runs: {
        baseline_generation: { run_id: 'base-gen', telemetry: { execution_duration_seconds: 10 } },
        experiment_generation: { run_id: 'exp-gen', telemetry: { execution_duration_seconds: 12 } },
        baseline_scoring: { run_id: 'base-score', duration_seconds: 20 },
        experiment_scoring: { run_id: 'exp-score', duration_seconds: 22 },
      },
      aggregate_metrics: {
        faithfulness: {
          paired_sample_count: 1, baseline_paired_mean: 0.9, experiment_paired_mean: 0.7,
          mean_delta: -0.2, improvements: 0, regressions: 1, unchanged: 0,
          delta_status: 'comparable',
        },
      },
      critical_scenarios: {
        sample_count: 1,
        regressed_sample_ids: ['INS_022'],
        improved_sample_ids: [],
        mixed_change_sample_ids: [],
        metrics: {},
      },
      per_sample: [{
        sample_id: 'INS_022',
        category: 'policy',
        scenario_type: 'coverage',
        severity: 'critical',
        baseline_scored: true,
        experiment_scored: true,
        metrics: { faithfulness: { baseline_score: 0.9, experiment_score: 0.7, delta: -0.2, status: 'regressed' } },
        improved_metrics: [],
        regressed_metrics: ['faithfulness'],
        critical_improved: false,
        critical_regressed: true,
        response_changed: true,
        baseline_response_sha256: '1'.repeat(64),
        experiment_response_sha256: '2'.repeat(64),
        response_length_chars_delta: 2,
        retrieved_contexts_changed: true,
        baseline_context_count: 3,
        experiment_context_count: 3,
        retrieved_context_count_delta: 0,
        added_context_sha256: [],
        removed_context_sha256: [],
        added_chunk_ids: [],
        removed_chunk_ids: [],
        evidence_assessment: 'insufficient_evidence',
      }],
      resources: {
        baseline: {},
        experiment: {},
      },
      costs: {
        baseline: { end_to_end_cost_usd: '1.00' },
        experiment: { end_to_end_cost_usd: '1.20', incremental_cost_usd: '1.20' },
      },
      interpretation: { automatic_quality_verdict: null, evidence_assessment: 'insufficient_evidence', note: '', review_categories: [] },
    } as unknown as ExperimentComparisonReport

    render(<ComparePage runs={[]} experiments={[report]} />)

    expect(screen.getByText('r8-chunking · chunking experiment')).toBeInTheDocument()
    expect(screen.getAllByText('-20.00 pp').length).toBe(1)
    expect(screen.getAllByText(/INS_022/).length).toBeGreaterThan(0)
    fireEvent.click(screen.getByText(/Sample-level changes/))
    expect(screen.getByText('Changed · 3 → 3')).toBeInTheDocument()
  })
})

describe('quality gate and captured judge reports', () => {
  it('renders sample, aggregate, and critical quality-gate outcomes without implying enforcement', () => {
    const metrics = Object.fromEntries(['context_precision', 'context_recall', 'faithfulness', 'answer_relevancy', 'answer_correctness'].map((metric) => [
      metric,
      { score: 0.9, minimum_score: 0.8, status: 'pass' as const },
    ]))
    const sample = {
      sample_id: 'sample-critical',
      category: 'coverage',
      scenario_type: 'conditions',
      severity: 'critical',
      evaluation_status: 'completed',
      sample_gate_status: 'pass',
      sample_metrics: metrics,
      critical_gate_status: 'pass',
      critical_metrics: metrics,
      business_checks: {
        factual_correctness: { metric: 'answer_correctness', score: 0.9, minimum_score: 0.8, status: 'pass' },
      },
    }
    const result = {
      schema_version: 1,
      artifact_type: 'quality_gate_result',
      artifact_path: 'quality_gates/results/score-gpt4o.json',
      proposal_id: 'r5-proposal',
      overall_status: 'pass',
      metric_order: Object.keys(metrics),
      dataset: {
        sha256: 'a'.repeat(64),
        split: 'development',
        sample_count: 1,
        generation_run_id: 'generation-r5',
        index_fingerprint: 'b'.repeat(64),
        provenance_sha256: 'c'.repeat(64),
      },
      run: {
        run_id: 'score-gpt4o',
        model: 'gpt-4o',
        status: 'completed',
        completed_samples: 1,
        failed_samples: 0,
        duration_seconds: 1,
        results_status: 'available',
        summary_status: 'consistent',
        validation_status: 'complete',
      },
      thresholds: { status: 'proposed', enforcement_enabled: false, approved: false },
      levels: {
        sample: { status: 'pass', sample_count: 1, passed_samples: 1, failed_samples: 0, incomplete_samples: 0, samples: [sample] },
        aggregate: { status: 'pass', sample_count: 1, metrics },
        critical: { status: 'pass', sample_count: 1, passed_samples: 1, failed_samples: 0, incomplete_samples: 0, severity_values: ['critical'], samples: [sample] },
      },
      telemetry_completeness: {
        artifact_status: 'available',
        history_complete: true,
        usage_complete: true,
        cost_complete: true,
        totals: null,
      },
      enforcement: { enabled: false, approved: false, status: 'not_enforced', would_pass: true },
    } as QualityGateResult
    const data = {
      schema_version: 1,
      exported_at: '2026-12-01T00:00:00Z',
      pricing: null,
      datasets: [],
      index_manifests: [],
      runs: [],
      quality_gates: { configured: true, artifacts: [], results: [result] },
      judge_comparisons: [],
      diagnostics: [],
    } as DashboardData

    const { rerender } = render(<QualityPage data={data} />)

    expect(screen.getByText('Sample level: pass')).toBeInTheDocument()
    expect(screen.getByText('Aggregate level: pass')).toBeInTheDocument()
    expect(screen.getByText('Critical level: pass')).toBeInTheDocument()
    expect(screen.getByText('Not enforced')).toBeInTheDocument()
    expect(screen.getByText('sample-critical')).toBeInTheDocument()
    expect(screen.getByText(/Development dataset/)).toBeInTheDocument()

    rerender(<QualityPage data={{
      ...data,
      quality_gates: {
        ...data.quality_gates,
        results: [{ ...result, dataset: { ...result.dataset, split: 'holdout' } }],
      },
    }} />)
    expect(screen.getByText(/Holdout dataset/)).toBeInTheDocument()
  })

  it('renders structured paired judge deltas and their interpretation', () => {
    const report = {
      schema_version: 1,
      artifact_type: 'judge_comparison',
      artifact_path: 'reports/metrics/judge_comparisons/comparison.json',
      comparison_id: 'score-gpt4o_vs_score-gpt5',
      comparison_status: 'complete',
      dataset: {
        sha256: 'a'.repeat(64),
        split: 'development',
        sample_count: 1,
        generation_run_id: 'generation-r5',
        index_fingerprint: 'b'.repeat(64),
        provenance_sha256: 'c'.repeat(64),
      },
      metric_order: ['faithfulness'],
      judges: {
        gpt4o: {
          run_id: 'score-gpt4o', model: 'gpt-4o', status: 'completed',
          duration_seconds: 1, total_samples: 1, completed_samples: 1,
          failed_samples: 0, missing_samples: 0, failure_rate: 0,
          incomplete_rate: 0, telemetry_status: 'available',
          summary_status: 'consistent',
          history_complete: true, usage_complete: true, cost_complete: true,
          totals: { logical_llm_calls: 1, total_tokens: 10, cost_usd: '0.01' },
          metric_usage: { faithfulness: { totals: { logical_llm_calls: 1, total_tokens: 10, cost_usd: '0.01' }, duration_seconds: 0.5, execution_count: 1, failed_executions: 0 } },
        },
        gpt5: {
          run_id: 'score-gpt5', model: 'gpt-5', status: 'completed',
          duration_seconds: 2, total_samples: 1, completed_samples: 1,
          failed_samples: 0, missing_samples: 0, failure_rate: 0,
          incomplete_rate: 0, telemetry_status: 'available',
          summary_status: 'consistent',
          history_complete: true, usage_complete: true, cost_complete: true,
          totals: { logical_llm_calls: 1, total_tokens: 20, cost_usd: '0.02' },
          metric_usage: { faithfulness: { totals: { logical_llm_calls: 1, total_tokens: 20, cost_usd: '0.02' }, duration_seconds: 1, execution_count: 1, failed_executions: 0 } },
        },
      },
      aggregate_differences: {
        faithfulness: {
          gpt4o_run_aggregate: 0.8, gpt5_run_aggregate: 0.9,
          paired_gpt4o_mean: 0.8, paired_gpt5_mean: 0.9,
          paired_sample_count: 1, delta_gpt5_minus_gpt4o: 0.1,
          delta_status: 'comparable',
        },
      },
      per_sample: [{
        sample_id: 'sample-1', category: 'coverage', severity: 'critical',
        gpt4o_status: 'completed', gpt5_status: 'completed',
        metrics: { faithfulness: { gpt4o_score: 0.8, gpt5_score: 0.9, delta_gpt5_minus_gpt4o: 0.1 } },
      }],
    } as JudgeComparisonReport

    render(<ComparePage runs={[]} reports={[report]} />)

    expect(screen.getByText(/judge disagreement/)).toBeInTheDocument()
    expect(screen.getAllByText('10.00 pp').length).toBe(2)
    expect(screen.getByText('sample-1')).toBeInTheDocument()
  })
})
