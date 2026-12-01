import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { SamplesPage } from './Samples'
import { metricLabel, metricNames } from '../components/common'
import type { DashboardRun, DashboardSample, HttpAttempt, LogicalCall, Totals } from '../types'

const totals: Totals = {
  logical_llm_calls: 1,
  embedding_calls: 0,
  http_attempts: 1,
  input_tokens: 18,
  output_tokens: 4,
  total_tokens: 22,
  cached_input_tokens: 0,
  cached_input_complete: false,
  reasoning_tokens: 0,
  reasoning_complete: false,
  usage_complete: true,
  cost_usd: '0.00012',
  cost_complete: true,
}

const calls: LogicalCall[] = metricNames.map((metric) => ({
  logical_call_id: `call-${metric}`,
  sample_id: 'sample-1',
  metric,
  component: 'judge',
  operation: 'judge',
  model: 'gpt-4o',
  endpoint: '/chat/completions',
  status: 'completed',
  duration_seconds: 0.4,
  http_attempt_count: metric === 'faithfulness' ? 1 : 0,
  http_attempts: metric === 'faithfulness' ? ['attempt-1'] : [],
  input_tokens: 18,
  output_tokens: 4,
  total_tokens: 22,
  cost_usd: '0.00012',
}))

const attempt: HttpAttempt = {
  http_attempt_id: 'attempt-1',
  logical_call_id: 'call-faithfulness',
  sample_id: 'sample-1',
  metric: 'faithfulness',
  model: 'gpt-4o',
  endpoint: '/chat/completions',
  status_code: 200,
  sdk_retry_index: 0,
  duration_seconds: 0.125,
  usage: {
    input_tokens: 18,
    output_tokens: 4,
    total_tokens: 22,
    cached_input_tokens: null,
    reasoning_tokens: null,
  },
  cost: '0.00012',
}

const sample: DashboardSample = {
  sample_id: 'sample-1',
  status: 'completed',
  category: 'coverage',
  scenario_type: 'direct',
  severity: 'high',
  user_input: 'Sample question?',
  reference: 'Reference answer.',
  response: 'Generated answer.',
  reference_contexts: ['Reference evidence.'],
  retrieved_contexts: [{
    chunk_id: 'chunk-1',
    text: 'Retrieved evidence.',
    source: { document: 'policy.pdf', page_number: 4 },
  }],
  scores: Object.fromEntries(metricNames.map((metric) => [metric, 0.8])),
  duration_seconds: 1.25,
  totals,
  metrics: Object.fromEntries(metricNames.map((metric) => [metric, {
    score: 0.8,
    status: 'completed',
    duration_seconds: 0.4,
    totals,
    logical_calls: calls.filter((call) => call.metric === metric),
  }])),
  dataset_joined: true,
}

const run: DashboardRun = {
  run_id: 'score-run',
  pipeline: 'evaluation_scoring',
  status: 'completed',
  samples: [sample],
  logical_calls: calls,
  telemetry: { http_attempts: [attempt] },
}

describe('sample detail tabs', () => {
  it('preserves answer, metric and expandable API trace details', () => {
    render(<SamplesPage run={run} onSelectSample={vi.fn()} />)

    expect(screen.getByText('Sample question?')).toBeInTheDocument()
    expect(screen.getByText('Retrieved evidence.')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('tab', { name: 'Metric breakdown' }))
    expect(screen.getByRole('columnheader', { name: 'Metric duration' })).toBeInTheDocument()
    for (const metric of metricNames) {
      expect(screen.getByRole('cell', { name: metricLabel(metric) })).toBeInTheDocument()
    }
    expect(screen.getByText('Cached input: Incomplete')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('tab', { name: 'API traces' }))
    fireEvent.click(screen.getByText(/Faithfulness · gpt-4o/i))
    fireEvent.click(screen.getByText(/HTTP 200/))
    expect(screen.getByText('Request latency')).toBeInTheDocument()
    expect(screen.getAllByText('Not reported').length).toBeGreaterThan(0)
  })

  it('keeps the sample table full-width and forwards selection', () => {
    const onSelectSample = vi.fn()
    render(<SamplesPage run={run} onSelectSample={onSelectSample} />)

    fireEvent.click(screen.getByRole('button', { name: 'Open details for sample-1' }))
    expect(onSelectSample).toHaveBeenCalledWith('sample-1')
    expect(screen.getByRole('tablist', { name: 'Sample detail views' })).toBeInTheDocument()
  })
})
