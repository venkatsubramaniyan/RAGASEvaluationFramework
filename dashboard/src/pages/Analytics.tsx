import { ChartNoAxesCombined } from 'lucide-react'
import {
  Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { useState } from 'react'
import { Input } from '../components/ui/input'
import { Completeness, EmptyPanel, Identifier, metricLabel, metricNames, PageHeading, Panel, StatusBadge } from '../components/common'
import { formatCount, formatDuration, formatMoney, formatScore, shortId } from '../lib/format'
import type { DashboardData, DashboardRun, HttpAttempt, Totals } from '../types'

export function MetricPage({ run, onSelectSample }: {
  run: DashboardRun
  onSelectSample: (sampleId: string) => void
}) {
  const [selectedMetric, setSelectedMetric] = useState(metricNames[0])
  const samples = run.samples.filter((sample) => typeof sample.scores[selectedMetric] === 'number')
  const telemetry = run.telemetry?.metrics?.[selectedMetric]?.totals
  const costs = samples.map((sample) => sample.metrics[selectedMetric]?.totals?.cost_usd)
    .filter((value): value is string => value != null)
  const tokenValues = samples.map((sample) => sample.metrics[selectedMetric]?.totals?.total_tokens)
    .filter((value): value is number => value != null)
  const durations = samples.map((sample) => sample.metrics[selectedMetric]?.duration_seconds)
    .filter((value): value is number => value != null)
  const mean = (values: number[]) => values.length ? values.reduce((sum, item) => sum + item, 0) / values.length : null
  const scoreData = samples.map((sample) => ({
    sample: sample.sample_id,
    score: sample.scores[selectedMetric],
  }))
  const lowest = [...samples].sort((a, b) => (a.scores[selectedMetric] ?? 2) - (b.scores[selectedMetric] ?? 2)).slice(0, 5)

  return (
    <>
      <PageHeading title="Metric analytics" description="Inspect score distribution and metric-attributed execution consumption.">
        <label className="sr-only" htmlFor="metric-select">Metric</label>
        <select id="metric-select" className="filter-select" value={selectedMetric} onChange={(event) => setSelectedMetric(event.target.value as typeof selectedMetric)}>
          {metricNames.map((metric) => <option key={metric} value={metric}>{metricLabel(metric)}</option>)}
        </select>
      </PageHeading>
      <div className="grid grid-kpi">
        <Stat label="Aggregate score" value={formatScore(run.scores?.[selectedMetric])} note="Completed sample scope" />
        <Stat label="Sample mean" value={formatScore(mean(samples.map((sample) => sample.scores[selectedMetric]).filter((value): value is number => value != null)))} note={`${samples.length} scored sample(s)`} />
        <Stat label="Tokens" value={formatCount(telemetry?.total_tokens)} note={`${formatCount(telemetry?.input_tokens)} input · ${formatCount(telemetry?.output_tokens)} output`} />
        <Stat label="Estimated cost" value={formatMoney(telemetry?.cost_usd)} note={telemetry?.cost_complete ? 'Known for this metric' : 'Unknown or incomplete'} />
        <Stat label="Average tokens / sample" value={formatCount(mean(tokenValues))} note={`${tokenValues.length} sample(s) with known usage`} />
        <Stat label="Average cost / sample" value={formatMoney(mean(costs.map(Number).filter(Number.isFinite)))} note={`${costs.length} sample(s) with known cost`} />
        <Stat label="Average latency" value={formatDuration(mean(durations))} note={`${durations.length} metric execution(s) with duration`} />
        <Stat label="LLM / embedding calls" value={`${formatCount(telemetry?.logical_llm_calls)} / ${formatCount(telemetry?.embedding_calls)}`} note={`${formatCount(telemetry?.http_attempts)} HTTP attempts`} />
      </div>
      <div className="grid grid-two">
        <Panel title={`${metricLabel(selectedMetric)} score distribution`} subtitle="One bar per sample with a recorded score">
          {scoreData.length === 0 ? <EmptyPanel title="No score values" message="This metric has no valid sample scores in the selected run." /> : (
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={scoreData} margin={{ left: -18, right: 12, top: 10, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--border)" />
                  <XAxis dataKey="sample" tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                  <Tooltip formatter={(value) => formatScore(typeof value === 'number' ? value : null)} />
                  <Bar dataKey="score" fill="#5665d8" radius={[5, 5, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Panel>
        <Panel title="Lowest-performing samples" subtitle="Select an ID to open full sample details">
          {lowest.length === 0 ? <EmptyPanel title="No ranked samples" message="No sample scores are available for this metric." /> : (
            <div className="table-wrap"><table className="data-table">
              <thead><tr><th>Sample</th><th>Score</th><th>Tokens</th><th>Cost</th></tr></thead>
              <tbody>{lowest.map((sample) => (
                <tr key={sample.sample_id}>
                  <td><button className="metric-link mono" type="button" onClick={() => onSelectSample(sample.sample_id)}>{sample.sample_id}</button></td>
                  <td>{formatScore(sample.scores[selectedMetric])}</td>
                  <td>{formatCount(sample.metrics[selectedMetric]?.totals?.total_tokens)}</td>
                  <td>{formatMoney(sample.metrics[selectedMetric]?.totals?.cost_usd)}</td>
                </tr>
              ))}</tbody>
            </table></div>
          )}
        </Panel>
      </div>
      <Panel title="Metric execution totals" subtitle="Provider usage, cost and completeness from telemetry">
        <TotalsTable totals={telemetry} />
      </Panel>
    </>
  )
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return <div className="panel kpi-card"><div className="kpi-label"><ChartNoAxesCombined size={14} />{label}</div><div className="kpi-value">{value}</div><div className="kpi-note">{note}</div></div>
}

export function CostPage({ data, run }: { data: DashboardData; run: DashboardRun }) {
  const totals = run.telemetry?.totals
  const stageRuns = [
    run,
    ...[run.linked_runs?.generation, run.linked_runs?.ingestion]
      .filter((id): id is string => Boolean(id))
      .map((id) => data.runs.find((candidate) => candidate.run_id === id))
      .filter((candidate): candidate is DashboardRun => Boolean(candidate)),
  ]
  const metricTotals = metricNames.flatMap((metric) => {
    const item = run.telemetry?.metrics?.[metric]
    return item ? [[metric, item] as const] : []
  })
  const executions = Object.entries(run.telemetry?.executions ?? {})
  const attempts = run.telemetry?.http_attempts ?? []
  const models = Object.entries(run.telemetry?.models ?? {})
  return (
    <>
      <PageHeading title="Tokens & cost" description="Provider-reported usage and estimated costs by model, pipeline, sample, metric and execution attempt." />
      <div className="status-row" style={{ marginBottom: 16 }}>
        <Completeness label="Usage" complete={totals?.usage_complete} />
        <Completeness label="Cost" complete={totals?.cost_complete} />
        <Completeness label="Cached input" complete={totals?.cached_input_complete} />
        <Completeness label="Reasoning tokens" complete={totals?.reasoning_complete} />
        <span className="status-badge">Historical pricing ID <span className="mono">{shortId(run.telemetry?.pricing_id, 16)}</span></span>
        <span className="status-badge">Current config {data.pricing?.version ?? 'not available'}</span>
      </div>
      <div className="notice">Cached input tokens are a subset of input tokens, and reasoning tokens are a subset of output tokens. They are displayed separately and are not added again to totals.</div>
      <div className="grid grid-two">
        <Panel title="Usage by model" subtitle="Model subtotals are based on recorded HTTP attempts">
          {models.length === 0 ? <EmptyPanel title="Model usage unavailable" message="No model-level telemetry was exported." /> : <div className="table-wrap"><table className="data-table">
            <thead><tr><th>Model</th><th>Input</th><th>Output</th><th>Total</th><th>Cached</th><th>Reasoning</th><th>Cost</th></tr></thead>
            <tbody>{models.map(([model, item]) => <tr key={model}><td><Identifier value={model} label="model name" length={28} /></td><td>{formatCount(item?.input_tokens)}</td><td>{formatCount(item?.output_tokens)}</td><td>{formatCount(item?.total_tokens)}</td><td title={`Cached-input completeness: ${completenessLabel(item?.cached_input_complete)}`}>{reportedToken(item?.cached_input_tokens, item?.cached_input_complete)}</td><td title={`Reasoning-token completeness: ${completenessLabel(item?.reasoning_complete)}`}>{reportedToken(item?.reasoning_tokens, item?.reasoning_complete)}</td><td>{formatMoney(item?.cost_usd)}</td></tr>)}</tbody>
          </table></div>}
        </Panel>
        <Panel title="Pipeline stage cost" subtitle="Evaluation-only is separated from provenance-linked end-to-end runs">
          <div className="table-wrap"><table className="data-table">
            <thead><tr><th>Pipeline</th><th>Run ID</th><th>Status</th><th>Input tokens</th><th>Output tokens</th><th>Cost</th><th>History</th></tr></thead>
            <tbody>{stageRuns.map((stage) => <tr key={`${stage.pipeline}-${stage.run_id}`}><td>{stage.pipeline}</td><td className="mono">{shortId(stage.run_id, 18)}</td><td><StatusBadge status={stage.status} /></td><td>{formatCount(stage.telemetry?.totals?.input_tokens)}</td><td>{formatCount(stage.telemetry?.totals?.output_tokens)}</td><td>{formatMoney(stage.telemetry?.totals?.cost_usd)}</td><td>{stage.telemetry?.history_complete === true ? 'Complete' : 'Incomplete / unknown'}</td></tr>)}</tbody>
          </table></div>
          <div className="status-row" style={{ marginTop: 12 }}>
            <span className="status-badge">Evaluation only: {formatMoney(run.cost_scope?.evaluation_cost_usd ?? totals?.cost_usd)}</span>
            <span className="status-badge">End-to-end: {formatMoney(run.cost_scope?.end_to_end_cost_usd)}</span>
          </div>
        </Panel>
      </div>
      <div className="grid grid-two" style={{ marginTop: 16 }}>
        <Panel title="Metric-level consumption" subtitle="Aggregated across the selected evaluation run">
          <div className="table-wrap"><table className="data-table">
            <thead><tr><th>Metric</th><th>LLM calls</th><th>Embeddings</th><th>Input</th><th>Output</th><th>Total</th><th>Cost</th></tr></thead>
            <tbody>{metricTotals.map(([metric, item]) => <tr key={metric}><td>{metricLabel(metric)}</td><td>{formatCount(item.totals?.logical_llm_calls)}</td><td>{formatCount(item.totals?.embedding_calls)}</td><td>{formatCount(item.totals?.input_tokens)}</td><td>{formatCount(item.totals?.output_tokens)}</td><td>{formatCount(item.totals?.total_tokens)}</td><td>{formatMoney(item.totals?.cost_usd)}</td></tr>)}</tbody>
          </table></div>
        </Panel>
        <Panel title="Execution attempts" subtitle="Resumed and failed attempts remain distinct; null costs are not treated as zero">
          {executions.length === 0 ? <EmptyPanel title="Execution history unavailable" message="No execution attempt records were found in telemetry." /> : <div className="table-wrap"><table className="data-table">
            <thead><tr><th>Execution</th><th>Status</th><th>Resumed</th><th>Input</th><th>Output</th><th>Total</th><th>Cost</th></tr></thead>
            <tbody>{executions.map(([id, execution]) => <tr key={id}><td className="mono">{shortId(id)}</td><td><StatusBadge status={execution.status} /></td><td>{execution.resumed ? 'Yes' : 'No'}</td><td>{formatCount(execution.totals?.input_tokens)}</td><td>{formatCount(execution.totals?.output_tokens)}</td><td>{formatCount(execution.totals?.total_tokens)}</td><td>{formatMoney(execution.totals?.cost_usd)}</td></tr>)}</tbody>
          </table></div>}
        </Panel>
      </div>
      <Panel title="Configured pricing" subtitle="Current rates are shown separately from pricing identities retained by historical telemetry">
        {!data.pricing ? <EmptyPanel title="Pricing unavailable" message="The configured price table could not be read." /> : (
          <>
            <div className="status-row" style={{ marginBottom: 12 }}><span className="status-badge">Version {data.pricing.version}</span><span className="status-badge">Currency {data.pricing.currency}</span></div>
            <div className="table-wrap"><table className="data-table">
              <thead><tr><th>Model</th><th>Input / 1M</th><th>Cached input / 1M</th><th>Output / 1M</th></tr></thead>
              <tbody>{Object.entries(data.pricing.models).map(([model, rates]) => <tr key={model}><td>{model}</td><td>{formatMoney(rates.input_per_million)}</td><td>{formatMoney(rates.cached_input_per_million)}</td><td>{formatMoney(rates.output_per_million)}</td></tr>)}</tbody>
            </table></div>
          </>
        )}
      </Panel>
      <Panel title="HTTP attempt usage" subtitle={`${formatCount(attempts.length)} individual attempt record(s)`}>
        <div className="table-wrap"><table className="data-table">
          <thead><tr><th>Attempt</th><th>Model</th><th>Metric</th><th>Input</th><th>Output</th><th>Total</th><th>Cached</th><th>Reasoning</th><th>Cost</th><th>Pricing ID</th></tr></thead>
          <tbody>{attempts.map((attempt) => <tr key={attempt.http_attempt_id}><td><Identifier value={attempt.http_attempt_id} label="HTTP attempt ID" length={16} /></td><td><Identifier value={attempt.model} label="model name" length={24} /></td><td>{attempt.metric ? metricLabel(attempt.metric) : 'Not reported'}</td><td>{formatCount(attempt.usage?.input_tokens)}</td><td>{formatCount(attempt.usage?.output_tokens)}</td><td>{formatCount(attempt.usage?.total_tokens)}</td><td>{attempt.usage?.cached_input_tokens == null ? 'Not reported' : formatCount(attempt.usage.cached_input_tokens)}</td><td>{attempt.usage?.reasoning_tokens == null ? 'Not reported' : formatCount(attempt.usage.reasoning_tokens)}</td><td>{formatMoney(attempt.cost)}</td><td><Identifier value={attempt.pricing_id} label="pricing identity" length={10} /></td></tr>)}</tbody>
        </table></div>
      </Panel>
    </>
  )
}

export function ApiPage({ run }: { run: DashboardRun }) {
  const attempts = run.telemetry?.http_attempts ?? []
  const calls = run.logical_calls ?? []
  const [model, setModel] = useState('all')
  const [metric, setMetric] = useState('all')
  const [sample, setSample] = useState('all')
  const [endpoint, setEndpoint] = useState('all')
  const [status, setStatus] = useState('all')
  const [query, setQuery] = useState('')
  const models = [...new Set(attempts.map((item) => item.model).filter((value): value is string => Boolean(value)))].sort()
  const metrics = [...new Set(attempts.map((item) => item.metric).filter((value): value is string => Boolean(value)))].sort()
  const sampleIds = [...new Set(attempts.map((item) => item.sample_id).filter((value): value is string => Boolean(value)))].sort()
  const endpoints = [...new Set(attempts.map((item) => item.endpoint).filter((value): value is string => Boolean(value)))].sort()
  const statuses = [...new Set(attempts.map((item) => item.failure ? 'failed' : String(item.status_code ?? 'unknown')))].sort()
  const matches = (item: HttpAttempt) => (
    (model === 'all' || item.model === model) &&
    (metric === 'all' || item.metric === metric) &&
    (sample === 'all' || item.sample_id === sample) &&
    (endpoint === 'all' || item.endpoint === endpoint) &&
    (status === 'all' || (item.failure ? 'failed' : String(item.status_code ?? 'unknown')) === status) &&
    (!query || `${item.provider_request_id ?? ''} ${item.http_attempt_id ?? ''}`.toLowerCase().includes(query.toLowerCase()))
  )
  const visibleAttempts = attempts.filter(matches)
  const visibleCalls = calls.filter((call) => (
    (model === 'all' || call.model === model) &&
    (metric === 'all' || call.metric === metric) &&
    (sample === 'all' || call.sample_id === sample) &&
    (endpoint === 'all' || call.endpoint === endpoint) &&
    (status === 'all' || (call.status === 'completed' ? call.http_attempt_count > 0 : call.status) === status) &&
    (!query || `${call.logical_call_id} ${call.model ?? ''}`.toLowerCase().includes(query.toLowerCase()))
  ))
  return (
    <>
      <PageHeading title="API trace explorer" description="Logical SDK calls and individual HTTP attempts, kept as separate units." />
      <div className="notice">Telemetry contains safe failure classifications and identifiers only. Request bodies, prompts, retrieved contexts and raw exception messages are not exported.</div>
      <Panel title="Trace filters" subtitle="Filters apply to both logical calls and their HTTP attempts">
        <div className="toolbar">
          <label className="sr-only" htmlFor="trace-search">Search trace identifiers</label><Input id="trace-search" className="search-input" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search request or attempt ID" />
          <Filter id="trace-model" label="Model" allLabel="All models" value={model} options={models} onChange={setModel} />
          <Filter id="trace-metric" label="Metric" allLabel="All metrics" value={metric} options={metrics} onChange={setMetric} />
          <Filter id="trace-sample" label="Sample" allLabel="All samples" value={sample} options={sampleIds} onChange={setSample} />
          <Filter id="trace-endpoint" label="Endpoint" allLabel="All endpoints" value={endpoint} options={endpoints} onChange={setEndpoint} />
          <Filter id="trace-status" label="Status" allLabel="All statuses" value={status} options={statuses} onChange={setStatus} />
        </div>
      </Panel>
      <Panel title="Logical API calls" subtitle={`${visibleCalls.length} matching logical call(s); structured-output retries are not HTTP retries`}>
        {visibleCalls.length === 0 ? <EmptyPanel title="No logical calls" message="No call lifecycle records matched the selected filters." /> : <div className="table-wrap"><table className="data-table">
          <thead><tr><th>Call ID</th><th>Sample</th><th>Metric</th><th>Model</th><th>Endpoint</th><th>Status</th><th>HTTP attempts</th><th>Total tokens</th><th>Cost</th><th>Duration</th></tr></thead>
          <tbody>{visibleCalls.map((call) => <tr key={call.logical_call_id}>
            <td><Identifier value={call.logical_call_id} label="logical call ID" length={16} /></td><td>{call.sample_id ?? 'Not reported'}</td><td>{call.metric ? metricLabel(call.metric) : 'Not reported'}</td><td><Identifier value={call.model} label="model name" length={22} /></td><td>{call.endpoint ?? 'Not reported'}</td><td><StatusBadge status={call.status} /></td><td>{formatCount(call.http_attempt_count)}</td><td>{formatCount(call.total_tokens)}</td><td>{formatMoney(call.cost_usd)}</td><td>{formatDuration(call.duration_seconds)}</td>
          </tr>)}</tbody>
        </table></div>}
      </Panel>
      <Panel title="HTTP attempts" subtitle={`${visibleAttempts.length} matching attempt(s); retry index 0 is the first dispatch`}>
        {visibleAttempts.length === 0 ? <EmptyPanel title="No HTTP attempts" message="No recorded attempts matched the selected filters." /> : <div className="table-wrap"><table className="data-table">
          <thead><tr><th>Attempt</th><th>Logical call</th><th>Sample / metric</th><th>Model / endpoint</th><th>HTTP</th><th>Retry</th><th>Limiter wait</th><th>Duration</th><th>Usage</th><th>Cost</th><th>Provider request</th><th>Failure</th></tr></thead>
          <tbody>{visibleAttempts.map((attempt) => <tr key={attempt.http_attempt_id}>
            <td><Identifier value={attempt.http_attempt_id} label="HTTP attempt ID" length={15} /></td><td><Identifier value={attempt.logical_call_id} label="logical call ID" length={15} /></td><td>{attempt.sample_id ?? 'Not reported'}<br />{attempt.metric ? metricLabel(attempt.metric) : 'Not reported'}</td>
            <td><Identifier value={attempt.model} label="model name" length={22} /><br /><span className="mono">{attempt.endpoint ?? 'Not reported'}</span></td><td>{attempt.status_code ?? 'Unknown'}</td><td>{formatCount(attempt.sdk_retry_index)}</td>
            <td>{formatDuration(attempt.rate_limiter_wait_seconds)}</td><td>{formatDuration(attempt.duration_seconds)}</td><td>{formatCount(attempt.usage?.input_tokens)} in / {formatCount(attempt.usage?.output_tokens)} out</td>
            <td>{formatMoney(attempt.cost)}</td><td><Identifier value={attempt.provider_request_id} label="provider request ID" length={14} /></td><td>{attempt.failure ?? 'No failure recorded'}</td>
          </tr>)}</tbody>
        </table></div>}
      </Panel>
    </>
  )
}

function Filter({ id, label, allLabel, value, options, onChange }: {
  id: string
  label: string
  allLabel: string
  value: string
  options: string[]
  onChange: (value: string) => void
}) {
  return (
    <>
      <label className="sr-only" htmlFor={id}>{label}</label>
      <select id={id} className="filter-select" value={value} onChange={(event) => onChange(event.target.value)}>
        <option value="all">{allLabel}</option>
        {options.map((option) => <option key={option} value={option}>{option}</option>)}
      </select>
    </>
  )
}

function TotalsTable({ totals }: { totals?: Totals | null }) {
  if (!totals) return <EmptyPanel title="Metric totals unavailable" message="No aggregate telemetry is available for this metric." />
  const rows = [
    ['Logical LLM calls', totals.logical_llm_calls],
    ['Embedding calls', totals.embedding_calls],
    ['HTTP attempts', totals.http_attempts],
    ['HTTP retries', totals.http_retries],
    ['Input tokens', totals.input_tokens],
    ['Output tokens', totals.output_tokens],
    ['Total tokens', totals.total_tokens],
    ['Cached input tokens', reportedToken(totals.cached_input_tokens, totals.cached_input_complete)],
    ['Reasoning tokens', reportedToken(totals.reasoning_tokens, totals.reasoning_complete)],
  ]
  return (
    <>
      <div className="status-row" style={{ marginBottom: 12 }}>
        <Completeness label="Usage" complete={totals.usage_complete} />
        <Completeness label="Cost" complete={totals.cost_complete} />
        <span className="status-badge">Estimated cost {formatMoney(totals.cost_usd)}</span>
        <span className="status-badge">HTTP duration {formatDuration(totals.http_duration_seconds)}</span>
      </div>
      <div className="table-wrap"><table className="data-table"><tbody>{rows.map(([label, value]) => <tr key={String(label)}><td>{label}</td><td>{typeof value === 'number' ? formatCount(value) : value ?? 'Not reported'}</td></tr>)}</tbody></table></div>
    </>
  )
}

function reportedToken(value: number | null | undefined, complete: boolean | null | undefined): string {
  if (complete !== true) return complete === false ? 'Incomplete' : 'Not reported'
  return value == null ? 'Unknown' : formatCount(value)
}

function completenessLabel(value: boolean | null | undefined): string {
  return value === true ? 'Complete' : value === false ? 'Incomplete' : 'Unknown'
}
