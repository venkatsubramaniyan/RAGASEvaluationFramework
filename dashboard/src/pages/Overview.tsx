import {
  Activity, ArrowUpRight, CircleDollarSign, Clock3, Hash, Layers3,
  MessageSquareText, Repeat2, Sparkles,
} from 'lucide-react'
import {
  Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { formatCount, formatDuration, formatMoney, formatScore, shortId } from '../lib/format'
import type { DashboardData, DashboardRun } from '../types'
import { Completeness, EmptyPanel, Identifier, metricLabel, metricNames, PageHeading, Panel, StatCard, StatusBadge } from '../components/common'

const palette = ['#5665d8', '#2c9b8b', '#a16be0', '#e3a343', '#e66c82']

export function OverviewPage({ data, run }: {
  data: DashboardData
  run: DashboardRun
}) {
  const telemetry = run.telemetry
  const totals = telemetry?.totals
  const summary = run.summary ?? {}
  const samples = run.samples
  const completed = typeof summary.evaluated_samples === 'number' ? summary.evaluated_samples : null
  const failed = typeof summary.failed_samples === 'number' ? summary.failed_samples : null
  const total = typeof summary.total_samples === 'number' ? summary.total_samples : run.sample_ids?.length ?? null
  const resumed = Object.values(telemetry?.executions ?? {}).filter((item) => item.resumed).length
  const llmCalls = totals?.logical_llm_calls
  const embeddingCalls = totals?.embedding_calls
  const scoreData = metricNames.map((metric, index) => ({
    metric: metricLabel(metric),
    key: metric,
    score: run.scores?.[metric] ?? null,
    color: palette[index % palette.length],
  }))
  const sampleScoreData = samples.map((sample) => ({
    sample: sample.sample_id,
    ...Object.fromEntries(metricNames.map((metric) => [metric, sample.scores[metric] ?? null])),
  }))
  const metricUsage = metricNames.flatMap((metric) => {
    const item = telemetry?.metrics?.[metric]
    return item ? [{
    metric: metricLabel(metric),
    key: metric,
    tokens: item.totals?.total_tokens ?? null,
    cost: item.totals?.cost_usd == null ? null : Number(item.totals.cost_usd),
    }] : []
  })
  const linked = run.linked_runs ?? {}
  const stages: Array<{ label: string; related?: DashboardRun }> = [
    { label: 'Scoring', related: run },
    { label: 'Generation', related: data.runs.find((item) => item.run_id === linked.generation) },
    { label: 'Ingestion', related: data.runs.find((item) => item.run_id === linked.ingestion) },
  ]

  return (
    <>
      <PageHeading title="Evaluation overview" description="A reconciled view of scores, execution and provider-reported usage.">
        <div className="status-row"><StatusBadge status={run.status} /><span className="status-badge">Run <Identifier value={run.run_id} label="run ID" length={18} /></span></div>
      </PageHeading>

      <div className="status-row" style={{ marginBottom: 16 }}>
        <Completeness label="Usage" complete={totals?.usage_complete} />
        <Completeness label="Cost" complete={totals?.cost_complete} />
        <Completeness label="History" complete={telemetry?.history_complete} />
        <span className="status-badge">Pricing identity <Identifier value={telemetry?.pricing_id} label="pricing identity" length={12} /></span>
      </div>

      <div className="grid grid-kpi">
        <StatCard label="Samples evaluated" value={`${formatCount(completed)} / ${formatCount(total)}`} note={`${formatCount(failed)} failed · ${formatCount(resumed)} resumed attempts`} icon={Layers3} />
        <StatCard label="Execution duration" value={formatDuration(run.duration_seconds)} note="Scoring run wall time" icon={Clock3} />
        <StatCard label="Total tokens" value={formatCount(totals?.total_tokens)} note={`${formatCount(totals?.input_tokens)} input · ${formatCount(totals?.output_tokens)} output`} icon={Hash} />
        <StatCard label="Evaluation cost" value={formatMoney(run.cost_scope?.evaluation_cost_usd ?? totals?.cost_usd)} note={totals?.cost_complete ? 'Estimated from historical pricing identity' : 'Unknown or incomplete'} icon={CircleDollarSign} />
        <StatCard label="Logical LLM calls" value={formatCount(llmCalls)} note={`${formatCount(embeddingCalls)} embedding calls`} icon={MessageSquareText} />
        <StatCard label="HTTP attempts" value={formatCount(totals?.http_attempts)} note={`${formatCount(totals?.http_retries)} HTTP retries · ${formatCount(totals?.structured_output_retries)} structured retries`} icon={Repeat2} />
        <StatCard label="Model configuration" value={asModelLabel(run)} note={`Judge ${run.telemetry?.models ? Object.keys(run.telemetry.models).filter((model) => model !== 'text-embedding-3-small').join(', ') || 'not recorded' : 'not recorded'}`} icon={Sparkles} />
        <StatCard label="Index fingerprint" value={<Identifier value={run.index?.index_fingerprint} label="index fingerprint" length={14} />} note={run.dataset_provenance_status === 'verified' ? `${formatCount(run.index?.indexed_chunk_count)} indexed chunks` : 'Provenance unknown'} icon={Activity} />
      </div>

      <Panel title="Quality scores" subtitle="Aggregate RAGAS scores from completed samples">
        {scoreData.length === 0 ? <EmptyPanel title="Scores unavailable" message="No aggregate score values were recorded for this run." /> : (
          <div className="metric-strip">
            {scoreData.map((item) => (
              <div key={item.key} className="metric-score" title="Aggregate score across the run's evaluated sample scope">
                <div className="metric-score-label">{item.metric}</div>
                <div className="metric-score-value" style={{ color: item.color }}>{formatScore(item.score)}</div>
              </div>
            ))}
          </div>
        )}
      </Panel>

      <div className="grid grid-two" style={{ marginTop: 16 }}>
        <Panel title="Sample score distribution" subtitle="Each group is one sample; the aggregate metric scores are shown separately above">
          {sampleScoreData.length === 0 || !scoreData.length ? <EmptyPanel title="No sample score distribution" message="Sample-level score records are not available." /> : (
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={sampleScoreData} margin={{ top: 10, right: 18, bottom: 8, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="var(--border)" />
                  <XAxis dataKey="sample" tick={{ fontSize: 10 }} tickFormatter={(value) => shortId(String(value), 14)} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                  <Tooltip labelFormatter={(value) => `Sample ${value}`} formatter={(value, name) => [formatScore(typeof value === 'number' ? value : null), String(name)]} />
                  <Legend formatter={(value) => metricLabel(String(value))} />
                  {metricNames.map((metric, index) => (
                    <Bar key={metric} dataKey={metric} name={metric} fill={palette[index % palette.length]} maxBarSize={34} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Panel>

        <Panel title="Tokens and cost by metric" subtitle="Totals retain the telemetry completeness flags">
          {metricUsage.length === 0 ? <EmptyPanel title="Metric usage unavailable" message="No metric-attributed telemetry was recorded." /> : (
            <div className="table-wrap">
              <table className="data-table">
                <thead><tr><th>Metric</th><th>Total tokens</th><th>Estimated cost</th></tr></thead>
                <tbody>{metricUsage.map((item) => (
                  <tr key={item.key}>
                    <td>{item.metric}</td><td>{formatCount(item.tokens)}</td><td>{formatMoney(Number.isFinite(item.cost) ? item.cost : null)}</td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>

      <Panel title="Cost scope" subtitle="Evaluation-only is separated from end-to-end costs joined by generation and index provenance" className="cost-panel">
        <div className="table-wrap">
          <table className="data-table">
            <thead><tr><th>Stage</th><th>Run ID</th><th>Status</th><th>Estimated cost</th><th>Usage complete</th></tr></thead>
            <tbody>{stages.map(({ label, related }) => (
              <tr key={label}>
                <td>{label}</td>
                <td className="mono">{related?.run_id ?? 'Not linked'}</td>
                <td>{related ? <StatusBadge status={related.status} /> : 'Not linked'}</td>
                <td>{formatMoney(related?.telemetry?.totals?.cost_usd)}</td>
                <td>{related ? (related.telemetry?.totals?.cost_complete ? 'Yes' : 'No / unknown') : 'Not linked'}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        <div className="status-row" style={{ marginTop: 12 }}>
          <span className="status-badge"><CircleDollarSign size={13} />End-to-end {formatMoney(run.cost_scope?.end_to_end_cost_usd)}</span>
          <span className="status-badge"><ArrowUpRight size={13} />Scope: evaluation plus linked generation and ingestion</span>
        </div>
      </Panel>
    </>
  )
}

function asModelLabel(run: DashboardRun): string {
  const models = (run.manifest?.models ?? {}) as Record<string, unknown>
  const judge = models.judge
  return typeof judge === 'string' ? judge : 'Not recorded'
}
