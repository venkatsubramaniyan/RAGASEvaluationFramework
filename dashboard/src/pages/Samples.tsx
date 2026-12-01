import { ChevronDown } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Badge } from '../components/ui/badge'
import { Input } from '../components/ui/input'
import { EmptyPanel, Identifier, metricLabel, metricNames, PageHeading, Panel, StatusBadge } from '../components/common'
import { formatCount, formatDuration, formatMoney, formatScore } from '../lib/format'
import type { DashboardRun, DashboardSample, HttpAttempt, LogicalCall } from '../types'

type SortKey = 'sample_id' | 'category' | 'scenario_type' | 'severity' | 'status'
type SampleTab = 'answers' | 'metrics' | 'traces'

const sampleTabs: Array<{ id: SampleTab; label: string }> = [
  { id: 'answers', label: 'Answers & contexts' },
  { id: 'metrics', label: 'Metric breakdown' },
  { id: 'traces', label: 'API traces' },
]

export function SamplesPage({ run, selectedSampleId, onSelectSample }: {
  run: DashboardRun
  selectedSampleId?: string
  onSelectSample: (sampleId: string) => void
}) {
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState('all')
  const [status, setStatus] = useState('all')
  const [sortKey, setSortKey] = useState<SortKey>('sample_id')
  const [ascending, setAscending] = useState(true)
  const categories = [...new Set(run.samples.map((sample) => sample.category).filter((value): value is string => Boolean(value)))].sort()
  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return [...run.samples]
      .filter((sample) => (
        (!needle || [sample.sample_id, sample.user_input, sample.reference, sample.category]
          .some((value) => value?.toLowerCase().includes(needle))) &&
        (category === 'all' || sample.category === category) &&
        (status === 'all' || sample.status === status)
      ))
      .sort((left, right) => {
        const order = String(left[sortKey] ?? '').localeCompare(String(right[sortKey] ?? ''))
        return ascending ? order : -order
      })
  }, [run.samples, query, category, status, sortKey, ascending])
  const selected = run.samples.find((sample) => sample.sample_id === selectedSampleId) ?? filtered[0]

  const sort = (key: SortKey) => {
    if (sortKey === key) setAscending((value) => !value)
    else { setSortKey(key); setAscending(true) }
  }

  return (
    <>
      <PageHeading title="Sample explorer" description="Search sample outputs and inspect every metric, call and HTTP attempt." />
      <Panel title="Evaluation samples" subtitle={`${formatCount(filtered.length)} matching sample(s)`} className="sample-table-panel">
        <div className="toolbar">
          <label className="sr-only" htmlFor="sample-search">Search samples</label>
          <Input id="sample-search" className="search-input" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search ID, question or answer" />
          <label className="sr-only" htmlFor="sample-category">Filter by category</label>
          <select id="sample-category" className="filter-select" value={category} onChange={(event) => setCategory(event.target.value)}>
            <option value="all">All categories</option>
            {categories.map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
          <label className="sr-only" htmlFor="sample-status">Filter by status</label>
          <select id="sample-status" className="filter-select" value={status} onChange={(event) => setStatus(event.target.value)}>
            <option value="all">All statuses</option>
            {[...new Set(run.samples.map((sample) => sample.status))].sort().map((value) => <option key={value}>{value}</option>)}
          </select>
        </div>
        {filtered.length === 0 ? <EmptyPanel title="No matching samples" message="Change or clear the search and filters to view the available records." /> : (
          <div className="table-wrap sample-table-wrap">
            <table className="data-table sample-table">
              <thead><tr>
                <th><SortButton label="Sample" onClick={() => sort('sample_id')} /></th>
                <th><SortButton label="Category" onClick={() => sort('category')} /></th>
                <th><SortButton label="Scenario" onClick={() => sort('scenario_type')} /></th>
                <th><SortButton label="Severity" onClick={() => sort('severity')} /></th>
                {metricNames.map((metric) => <th key={metric}>{shortMetric(metric)}</th>)}
                <th>Tokens</th><th>Cost</th><th>Sample duration</th><th>Status</th>
              </tr></thead>
              <tbody>{filtered.map((sample) => (
                <tr key={sample.sample_id} aria-selected={sample.sample_id === selected?.sample_id}>
                  <td>
                    <div className="sample-id-cell">
                      <Identifier value={sample.sample_id} label="sample ID" length={20} />
                      <button type="button" className="metric-link sample-open-button" onClick={() => onSelectSample(sample.sample_id)} aria-label={`Open details for ${sample.sample_id}`}>View</button>
                    </div>
                  </td>
                  <td>{sample.category ?? 'Unknown'}</td>
                  <td>{sample.scenario_type ?? 'Unknown'}</td>
                  <td>{sample.severity ?? 'Unknown'}</td>
                  {metricNames.map((metric) => <td className="numeric-cell" key={metric}>{formatScore(sample.scores[metric])}</td>)}
                  <td className="numeric-cell">{formatCount(sample.totals?.total_tokens)}</td>
                  <td className="numeric-cell">{formatMoney(sample.totals?.cost_usd)}</td>
                  <td className="numeric-cell">{formatDuration(sample.duration_seconds)}</td>
                  <td><StatusBadge status={sample.status} /></td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        )}
      </Panel>
      {selected ? (
        <SampleDetail
          key={selected.sample_id}
          sample={selected}
          run={run}
        />
      ) : <Panel title="Sample details"><EmptyPanel title="Select a sample" message="Choose a row to inspect questions, references, retrieved evidence and telemetry." /></Panel>}
    </>
  )
}

function SortButton({ label, onClick }: { label: string; onClick: () => void }) {
  return <button type="button" className="table-sort" onClick={onClick}>{label} <ChevronDown size={11} /></button>
}

function shortMetric(metric: string): string {
  return metric.replace('context_', 'ctx ').replace('answer_', 'ans ')
}

function SampleDetail({ sample, run }: {
  sample: DashboardSample
  run: DashboardRun
}) {
  const [activeTab, setActiveTab] = useState<SampleTab>('answers')
  const source = sample.source
  const calls = run.logical_calls?.filter((call) => call.sample_id === sample.sample_id) ?? []

  return (
    <Panel title="Sample detail" subtitle={`${sample.category ?? 'Uncategorized'} · ${sample.scenario_type ?? 'scenario not recorded'}`} className="sample-detail">
      <div className="sample-detail-id">
        <span className="detail-eyebrow">Selected sample</span>
        <Identifier value={sample.sample_id} label="sample ID" length={36} />
        <StatusBadge status={sample.status} />
        <Badge variant="outline">{sample.severity ?? 'Severity unknown'}</Badge>
      </div>
      <div className="sample-tabs" role="tablist" aria-label="Sample detail views">
        {sampleTabs.map((tab) => (
          <button
            type="button"
            role="tab"
            key={tab.id}
            id={`sample-tab-${tab.id}`}
            aria-selected={activeTab === tab.id}
            aria-controls={`sample-panel-${tab.id}`}
            onClick={() => setActiveTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>
      <div
        id={`sample-panel-${activeTab}`}
        role="tabpanel"
        aria-labelledby={`sample-tab-${activeTab}`}
        className="sample-tab-panel"
      >
        {activeTab === 'answers' && (
          <>
            <div className="answer-grid">
              <DetailSection title="User question" text={sample.user_input} />
              <DetailSection title="Reference answer" text={sample.reference} />
              <DetailSection title="Generated answer" text={sample.response} />
            </div>
            <div className="context-columns">
              <ContextList title="Reference contexts" contexts={sample.reference_contexts ?? []} empty="Reference contexts were not recorded." />
              <div className="detail-section">
                <h3>Retrieved contexts and attribution</h3>
                {sample.retrieved_contexts.length ? sample.retrieved_contexts.map((item) => (
                  <div className="context-card" key={item.chunk_id}>
                    <div className="context-meta">
                      Chunk <Identifier value={item.chunk_id} label="chunk ID" length={18} />
                      <span> · {item.source ? `${item.source.document}, page ${item.source.page_number}` : 'source attribution unknown'}</span>
                    </div>
                    <div className="detail-text">{item.text ?? 'Context text not reported.'}</div>
                  </div>
                )) : <div className="detail-text">Retrieved contexts were not captured.</div>}
                {source && <div className="context-meta source-attribution">Reference source: {source.document ?? 'Unknown'} · pages {source.pages?.join(', ') ?? 'Unknown'} · clauses {source.clauses ?? 'Not reported'}</div>}
              </div>
            </div>
            <div className="sample-usage-strip">
              <MiniValue label="Sample duration" value={formatDuration(sample.duration_seconds)} />
              <MiniValue label="Total tokens" value={formatCount(sample.totals?.total_tokens)} />
              <MiniValue label="Estimated cost" value={formatMoney(sample.totals?.cost_usd)} />
              <MiniValue label="Usage completeness" value={sample.totals?.usage_complete === true ? 'Complete' : sample.totals?.usage_complete === false ? 'Incomplete' : 'Unknown'} />
            </div>
          </>
        )}
        {activeTab === 'metrics' && <MetricTable sample={sample} />}
        {activeTab === 'traces' && <TraceList run={run} calls={calls} />}
      </div>
    </Panel>
  )
}

function DetailSection({ title, text }: { title: string; text?: string | null }) {
  return <div className="detail-section"><h3>{title}</h3><div className="detail-text">{text || 'Not available in the joined dataset.'}</div></div>
}

function ContextList({ title, contexts, empty }: { title: string; contexts: string[]; empty: string }) {
  return (
    <div className="detail-section">
      <h3>{title}</h3>
      {contexts.length ? contexts.map((text, index) => <div className="context-card" key={`${title}-${index}`}>{text}</div>) : <div className="detail-text">{empty}</div>}
    </div>
  )
}

function MetricTable({ sample }: { sample: DashboardSample }) {
  return (
    <>
      <p className="tab-intro">Per-sample metric scores and attributed consumption. Aggregate run scores are shown separately on Overview.</p>
      <div className="table-wrap wide-table-wrap">
        <table className="data-table metric-breakdown-table">
          <thead><tr>
            <th>Metric</th><th>Score</th><th>Status</th><th>Metric duration</th>
            <th>LLM calls</th><th>Embeddings</th><th>Input</th><th>Output</th><th>Total</th>
            <th>Cached input</th><th>Reasoning</th><th>Cost</th>
          </tr></thead>
          <tbody>{metricNames.map((metric) => {
            const detail = sample.metrics[metric]
            const totals = detail?.totals
            return (
              <tr key={metric}>
                <td>{metricLabel(metric)}</td>
                <td className="numeric-cell">{formatScore(detail?.score ?? sample.scores[metric])}</td>
                <td><StatusBadge status={detail?.status ?? 'unknown'} /></td>
                <td className="numeric-cell">{formatDuration(detail?.duration_seconds)}</td>
                <td className="numeric-cell">{formatCount(totals?.logical_llm_calls)}</td>
                <td className="numeric-cell">{formatCount(totals?.embedding_calls)}</td>
                <td className="numeric-cell">{formatCount(totals?.input_tokens)}</td>
                <td className="numeric-cell">{formatCount(totals?.output_tokens)}</td>
                <td className="numeric-cell">{formatCount(totals?.total_tokens)}</td>
                <td className="numeric-cell" title={`Cached-input completeness: ${completenessLabel(totals?.cached_input_complete)}`}>
                  {reportedToken(totals?.cached_input_tokens, totals?.cached_input_complete)}
                </td>
                <td className="numeric-cell" title={`Reasoning-token completeness: ${completenessLabel(totals?.reasoning_complete)}`}>
                  {reportedToken(totals?.reasoning_tokens, totals?.reasoning_complete)}
                </td>
                <td className="numeric-cell">{formatMoney(totals?.cost_usd)}</td>
              </tr>
            )
          })}</tbody>
        </table>
      </div>
      <div className="status-row metric-completeness">
        <span className="status-badge">Cached input: {completenessLabel(sample.totals?.cached_input_complete)}</span>
        <span className="status-badge">Reasoning tokens: {completenessLabel(sample.totals?.reasoning_complete)}</span>
      </div>
    </>
  )
}

function TraceList({ run, calls }: {
  run: DashboardRun
  calls: LogicalCall[]
}) {
  const attempts = run.telemetry?.http_attempts ?? []
  const metricsWithCalls = metricNames.map((metric) => ({
    metric,
    calls: calls.filter((call) => call.metric === metric),
  }))
  const orderedCalls = metricsWithCalls.flatMap(({ calls: metricCalls }) => metricCalls)
  const unmatchedCalls = calls.filter((call) => !metricNames.includes(call.metric as typeof metricNames[number]))
  const allCalls = [...orderedCalls, ...unmatchedCalls]

  return (
    <>
      <p className="tab-intro">Logical SDK calls and individual HTTP attempts are separate. Attempt latency is the recorded request duration.</p>
      {allCalls.length === 0 ? <EmptyPanel title="No API traces for this sample" message="No sample-attributed logical calls were recorded." /> : (
        <div className="sample-traces">
          {allCalls.map((call) => (
            <LogicalCallDetails key={call.logical_call_id} call={call} attempts={attempts} />
          ))}
        </div>
      )}
    </>
  )
}

function MiniValue({ label, value }: { label: string; value: string }) {
  return <div className="mini-stat"><div className="mini-stat-label">{label}</div><div className="mini-stat-value">{value}</div></div>
}

function reportedToken(value: number | null | undefined, complete: boolean | null | undefined): string {
  if (complete !== true) return complete === false ? 'Incomplete' : 'Not reported'
  return value == null ? 'Unknown' : formatCount(value)
}

function completenessLabel(value: boolean | null | undefined): string {
  return value === true ? 'Complete' : value === false ? 'Incomplete' : 'Unknown'
}

function LogicalCallDetails({ call, attempts }: { call: LogicalCall; attempts: HttpAttempt[] }) {
  const related = attempts.filter((attempt) => attempt.logical_call_id === call.logical_call_id)
  return (
    <details className="api-call-detail">
      <summary>
        <Identifier value={call.logical_call_id} label="logical call ID" length={18} />
        <span>{call.metric ? metricLabel(call.metric) : 'Metric not reported'} · {call.model ?? 'Model not reported'}</span>
        <StatusBadge status={call.status} />
      </summary>
      <div className="api-call-content">
        <div className="api-call-heading">
          <span>Endpoint: {call.endpoint ?? 'Not reported'}</span>
          <span>Logical call duration: {formatDuration(call.duration_seconds)}</span>
          <span>HTTP attempts: {formatCount(call.http_attempt_count)}</span>
          <span>Tokens: {formatCount(call.total_tokens)}</span>
          <span>Cost: {formatMoney(call.cost_usd)}</span>
        </div>
        {related.length > 0 ? (
          <div className="attempt-list">
            {related.map((attempt) => <AttemptDetails key={attempt.http_attempt_id} attempt={attempt} />)}
          </div>
        ) : <div className="detail-text">This logical call has no HTTP attempts recorded.</div>}
      </div>
    </details>
  )
}

function AttemptDetails({ attempt }: { attempt: HttpAttempt }) {
  return (
    <details className="http-attempt-detail">
      <summary>
        <Identifier value={attempt.http_attempt_id} label="HTTP attempt ID" length={18} />
        <span>HTTP {attempt.status_code ?? 'Unknown'} · retry {formatCount(attempt.sdk_retry_index)} · {formatDuration(attempt.duration_seconds)}</span>
      </summary>
      <div className="attempt-fields">
        <MiniValue label="Input tokens" value={formatCount(attempt.usage?.input_tokens)} />
        <MiniValue label="Output tokens" value={formatCount(attempt.usage?.output_tokens)} />
        <MiniValue label="Total tokens" value={formatCount(attempt.usage?.total_tokens)} />
        <MiniValue label="Cached input" value={attempt.usage?.cached_input_tokens == null ? 'Not reported' : formatCount(attempt.usage.cached_input_tokens)} />
        <MiniValue label="Reasoning tokens" value={attempt.usage?.reasoning_tokens == null ? 'Not reported' : formatCount(attempt.usage.reasoning_tokens)} />
        <MiniValue label="Request latency" value={formatDuration(attempt.duration_seconds)} />
        <MiniValue label="Rate-limit wait" value={formatDuration(attempt.rate_limiter_wait_seconds)} />
        <MiniValue label="Estimated cost" value={formatMoney(attempt.cost)} />
        <MiniValue label="Failure" value={attempt.failure ?? 'None recorded'} />
        <MiniValue label="Provider request ID" value={attempt.provider_request_id ?? 'Not reported'} />
      </div>
    </details>
  )
}
