import { AlertTriangle, CheckCheck, CircleHelp, GitCompareArrows, ShieldCheck } from 'lucide-react'
import { useState } from 'react'
import { EmptyPanel, Identifier, metricLabel, metricNames, PageHeading, Panel, StatusBadge } from '../components/common'
import { formatCount, formatDuration, formatMoney, formatScore } from '../lib/format'
import type {
  DashboardData,
  DashboardRun,
  ExperimentComparisonReport,
  JudgeComparisonReport,
  QualityGateMetricResult,
  QualityGateResult,
} from '../types'

function datasetSplitLabel(run: DashboardRun): string {
  const manifest = run.manifest ?? {}
  const split = manifest.split
  if (typeof split === 'string') return split
  const splits = manifest.splits
  return Array.isArray(splits) && splits.length === 1 && typeof splits[0] === 'string'
    ? splits[0]
    : 'Unknown'
}

export function ComparePage({ runs, reports = [], experiments = [] }: {
  runs: DashboardRun[]
  reports?: JudgeComparisonReport[]
  experiments?: ExperimentComparisonReport[]
}) {
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const selected = runs.filter((run) => selectedIds.includes(run.run_id))
  const reference = selected[0]
  const coverage = (run: DashboardRun) => [...(run.sample_ids ?? run.samples.map((item) => item.sample_id))].sort().join('|')
  const sameDataset = Boolean(reference?.dataset_hash) && selected.every((run) => run.dataset_hash === reference?.dataset_hash)
  const sameCoverage = Boolean(reference) && selected.every((run) => coverage(run) === coverage(reference))
  const comparable = sameDataset && sameCoverage
  const generationOf = (run: DashboardRun) => runs.find((candidate) => candidate.run_id === run.linked_runs?.generation)
  const experimentDifferences = (() => {
    if (selected.length < 2) return []
    const ref = selected[0]
    const values = (run: DashboardRun) => {
      const generation = generationOf(run)
      const genManifest = generation?.manifest
      const models = (run.manifest?.models ?? {}) as Record<string, unknown>
      const generatedModels = (genManifest?.models ?? {}) as Record<string, unknown>
      const rag = (genManifest?.rag ?? {}) as Record<string, unknown>
      const chunking = (rag.chunking ?? {}) as Record<string, unknown>
      const retrieval = (rag.retrieval ?? {}) as Record<string, unknown>
      return {
        judge: models.judge ?? 'unknown',
        generation: generatedModels.generation ?? 'unknown',
        chunk_size: chunking.chunk_size ?? 'unknown',
        chunk_overlap: chunking.chunk_overlap ?? 'unknown',
        tokenizer: chunking.encoding ?? 'unknown',
        top_k: retrieval.top_k ?? 'unknown',
        index: run.index?.index_fingerprint ?? 'unknown',
      }

    }
    const refValues = values(ref)
    return Object.keys(refValues).filter((key) => selected.some((run) => values(run)[key as keyof typeof refValues] !== refValues[key as keyof typeof refValues]))
  })()
  const singleVariable = experimentDifferences.length <= 1

  const toggle = (id: string) => setSelectedIds((current) => current.includes(id)
    ? current.filter((value) => value !== id)
    : [...current, id])

  return (
    <>
      <PageHeading title="Experiment comparison" description="Compare scoring runs without hiding dataset or configuration mismatches." />
      {reports.map((report) => <JudgeComparisonPanel key={report.comparison_id ?? report.artifact_path} report={report} />)}
      {experiments.map((report) => <ExperimentComparisonPanel key={report.experiment_id} report={report} />)}
      {runs.length < 2 && reports.length === 0 && experiments.length === 0 && <div className="notice">Only one evaluation run is currently available. Export additional historical runs to compare experiments.</div>}
      <Panel title="Select evaluation runs" subtitle="At least two runs are needed to compare metrics">
        <div className="check-list">
          {runs.map((run) => (
            <div className="check-row" key={run.run_id}>
              <input type="checkbox" aria-label={`Compare ${run.run_id}`} checked={selectedIds.includes(run.run_id)} onChange={() => toggle(run.run_id)} />
              <span className="comparison-run-id"><Identifier value={run.run_id} label="run ID" length={24} /></span><StatusBadge status={run.status} />
              <span>{formatCount(run.samples.length)} joined sample(s)</span>
            </div>
          ))}
          {runs.length === 0 && <EmptyPanel title="No scoring runs" message="Export evaluation artifacts to populate experiment history." />}
        </div>
      </Panel>
      {selected.length >= 2 && (
        <>
          <div className="status-row" style={{ margin: '14px 0' }}>
            <span className="status-badge">{comparable ? <CheckCheck size={14} color="#0b9a72" /> : <AlertTriangle size={14} color="#c07d17" />}{comparable ? 'Dataset hash and sample coverage match' : 'Dataset or sample coverage differs; score deltas are suppressed'}</span>
            <span className="status-badge">{singleVariable ? 'At most one experiment setting differs' : `${experimentDifferences.length} experiment settings differ; results are confounded`}</span>
          </div>
          {!sameDataset && <div className="notice">The selected runs use different dataset hashes. Scores are displayed individually; no cross-run deltas are computed.</div>}
          {sameDataset && !sameCoverage && <div className="notice">Dataset hashes match, but sample coverage differs. Score deltas are suppressed to avoid an invalid comparison.</div>}
          {experimentDifferences.length > 0 && <div className="notice">Configuration differences: {experimentDifferences.join(', ')}. Treat this as a controlled comparison only when the changed factor matches the experiment you intended.</div>}
          <Panel title="Metric score comparison" subtitle={comparable ? 'Deltas use the first selected run as the baseline.' : 'Incomparable configurations are shown without deltas.'}>
            <div className="table-wrap"><table className="data-table">
              <thead><tr><th>Metric</th>{selected.map((run) => <th key={run.run_id}><Identifier value={run.run_id} label="run ID" length={16} /></th>)}{comparable && <th>Δ vs baseline</th>}</tr></thead>
              <tbody>{metricNames.map((metric) => {
                const values = selected.map((run) => run.scores?.[metric] ?? null)
                const delta = comparable && values.length > 1 && values[0] != null && values[values.length - 1] != null
                  ? values[values.length - 1]! - values[0]!
                  : null
                return <tr key={metric}><td>{metricLabel(metric)}</td>{values.map((value, index) => <td key={`${selected[index].run_id}-${metric}`}>{formatScore(value)}</td>)}{comparable && <td>{delta == null ? 'Not calculated' : `${delta >= 0 ? '+' : ''}${delta.toFixed(4)}`}</td>}</tr>
              })}</tbody>
            </table></div>
          </Panel>
          <Panel title="Run configuration and consumption" subtitle="Model, index, dataset, tokens, cost and duration for each selected run">
            <div className="table-wrap"><table className="data-table">
              <thead><tr><th>Run</th><th>Dataset SHA-256</th><th>Judge</th><th>Generation model</th><th>Chunking / Top K</th><th>Index fingerprint</th><th>Tokens</th><th>Cost</th><th>Duration</th></tr></thead>
              <tbody>{selected.map((run) => {
                const generation = generationOf(run)
                const rag = (generation?.manifest?.rag ?? {}) as Record<string, unknown>
                const chunk = (rag.chunking ?? {}) as Record<string, unknown>
                const retrieval = (rag.retrieval ?? {}) as Record<string, unknown>
                const models = (run.manifest?.models ?? {}) as Record<string, unknown>
                const genModels = (generation?.manifest?.models ?? {}) as Record<string, unknown>
                return <tr key={run.run_id}>
                  <td><Identifier value={run.run_id} label="run ID" length={16} /></td><td><Identifier value={run.dataset_hash} label="dataset hash" length={14} /></td>
                  <td>{String(models.judge ?? 'unknown')}</td><td>{String(genModels.generation ?? 'unknown')}</td>
                  <td>{String(chunk.chunk_size ?? '?')} / {String(chunk.chunk_overlap ?? '?')} · K {String(retrieval.top_k ?? '?')}</td>
                  <td><Identifier value={run.index?.index_fingerprint} label="index fingerprint" length={14} /></td>
                  <td>{formatCount(run.telemetry?.totals?.total_tokens)}</td><td>{formatMoney(run.telemetry?.totals?.cost_usd)}</td><td>{formatDuration(run.duration_seconds)}</td>
                </tr>
              })}</tbody>
            </table></div>
          </Panel>
        </>
      )}
    </>
  )
}

function ExperimentComparisonPanel({ report }: { report: ExperimentComparisonReport }) {
  const resources = report.resources
  const costs = report.costs
  const sides = ['baseline', 'experiment'] as const
  const components = ['index_ingestion', 'generation', 'evaluation'] as const
  const changingSamples = report.per_sample.filter((sample) => (
    sample.improved_metrics.length > 0 || sample.regressed_metrics.length > 0 ||
    sample.retrieved_contexts_changed || sample.response_changed
  ))
  const criticalRegressions = report.critical_scenarios.regressed_sample_ids
  const tokenCount = (side: (typeof sides)[number], component: (typeof components)[number]) => {
    const telemetry = resources[side]?.[component]
    const totals = telemetry?.totals
    return totals?.total_tokens
  }
  const costValue = (side: (typeof sides)[number], component: (typeof components)[number]) => {
    return costs[side]?.[component]?.cost_usd ?? null
  }
  const calls = (
    side: (typeof sides)[number],
    component: (typeof components)[number],
    key: 'logical_llm_calls' | 'embedding_calls',
  ) => {
    const telemetry = resources[side]?.[component]
    const totals = telemetry?.totals
    return totals?.[key]
  }
  const deltaLabel = (delta: number | null) => delta == null
    ? 'Not calculated'
    : `${delta >= 0 ? '+' : ''}${(delta * 100).toFixed(2)} pp`

  return (
    <Panel
      title={`${report.experiment_id} · ${report.experiment_type} experiment`}
      subtitle={`${report.artifact_path} · ${formatCount(report.dataset.paired_sample_count)} paired samples`}
    >
      <div className="status-row">
        <StatusBadge status={report.comparison_status} />
        <span className="status-badge">{report.experiment_type === 'chunking' ? 'Chunk size' : 'Retrieval Top K'} is the controlled variable</span>
        <span className="status-badge">Index: {report.index_strategy.replaceAll('_', ' ')}</span>
        <span className="status-badge">No automatic quality verdict</span>
      </div>
      <p className="detail-text">
        Baseline dataset <Identifier value={report.dataset.baseline_dataset_sha256} label="baseline dataset hash" length={14} />
        {' '}· Experiment dataset <Identifier value={report.dataset.experiment_dataset_sha256} label="experiment dataset hash" length={14} />
      </p>
      <div className="table-wrap">
        <table className="data-table">
          <thead><tr><th>Metric</th><th>Baseline mean</th><th>Experiment mean</th><th>Paired Δ</th><th>Improved</th><th>Regressed</th><th>Unchanged</th><th>Coverage</th></tr></thead>
          <tbody>{report.metric_order.map((metric) => {
            const item = report.aggregate_metrics[metric]
            return <tr key={metric}>
              <td>{metricLabel(metric)}</td>
              <td>{formatScore(item?.baseline_paired_mean)}</td>
              <td>{formatScore(item?.experiment_paired_mean)}</td>
              <td>{deltaLabel(item?.mean_delta ?? null)}</td>
              <td>{formatCount(item?.improvements)}</td>
              <td>{formatCount(item?.regressions)}</td>
              <td>{formatCount(item?.unchanged)}</td>
              <td>{formatCount(item?.paired_sample_count)} · {item?.delta_status ?? 'unknown'}</td>
            </tr>
          })}</tbody>
        </table>
      </div>
      <div className="detail-section">
        <h3>Controlled configuration and index provenance</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead><tr><th>Setting</th><th>Baseline</th><th>Experiment</th></tr></thead>
            <tbody>
              <tr><td>Chunk size / overlap</td>
                <td>{report.configuration.baseline.chunking.chunk_size} / {report.configuration.baseline.chunking.chunk_overlap}</td>
                <td>{report.configuration.experiment.chunking.chunk_size} / {report.configuration.experiment.chunking.chunk_overlap}</td>
              </tr>
              <tr><td>Retrieval Top K</td><td>{report.configuration.baseline.retrieval_top_k}</td><td>{report.configuration.experiment.retrieval_top_k}</td></tr>
              <tr><td>Index fingerprint</td>
                <td><Identifier value={report.indexes.baseline.index_fingerprint} label="baseline index fingerprint" length={14} /></td>
                <td><Identifier value={report.indexes.experiment.index_fingerprint} label="experiment index fingerprint" length={14} /></td>
              </tr>
              <tr><td>Indexed chunks</td>
                <td>{formatCount(report.indexes.baseline.indexed_chunk_count)}</td>
                <td>{formatCount(report.indexes.experiment.indexed_chunk_count)}</td>
              </tr>
              <tr><td>Generation / scoring runs</td>
                <td><Identifier value={report.runs.baseline_generation.run_id} label="baseline generation run" length={14} /> · <Identifier value={report.runs.baseline_scoring.run_id} label="baseline scoring run" length={14} /></td>
                <td><Identifier value={report.runs.experiment_generation.run_id} label="experiment generation run" length={14} /> · <Identifier value={report.runs.experiment_scoring.run_id} label="experiment scoring run" length={14} /></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      <div className="detail-section">
        <h3>Token, call, cost and duration comparison</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead><tr><th>Component</th><th>Baseline tokens / LLM / embedding / retries</th><th>Experiment tokens / LLM / embedding / retries</th><th>Baseline cost</th><th>Experiment cost</th><th>Duration</th></tr></thead>
            <tbody>{components.map((component) => (
              <tr key={component}>
                <td>{component.replaceAll('_', ' ')}</td>
                {sides.map((side) => {
                  const retryTotals = resources[side]?.[component]?.totals
                  const duration = resources[side]?.[component]?.execution_duration_seconds
                  return <td key={side}>
                    {formatCount(tokenCount(side, component))} / {formatCount(calls(side, component, 'logical_llm_calls'))} / {formatCount(calls(side, component, 'embedding_calls'))} / {formatCount(retryTotals?.http_retries)}
                    {side === 'baseline' && <span className="sr-only"> baseline</span>}
                    {side === 'experiment' && <span className="sr-only"> experiment</span>}
                    {typeof duration === 'number' && <div className="context-meta">{formatDuration(duration)}</div>}
                  </td>
                })}
                <td>{formatMoney(costValue('baseline', component))}</td>
                <td>{formatMoney(costValue('experiment', component))}</td>
                <td>{formatDuration(component === 'evaluation'
                  ? report.runs.baseline_scoring.duration_seconds
                  : report.runs.baseline_generation.telemetry.execution_duration_seconds)} / {formatDuration(component === 'evaluation'
                  ? report.runs.experiment_scoring.duration_seconds
                  : report.runs.experiment_generation.telemetry.execution_duration_seconds)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        <p className="detail-text">
          Total estimated cost: baseline {formatMoney(costs.baseline?.end_to_end_cost_usd)} · experiment {formatMoney(costs.experiment?.end_to_end_cost_usd)}.
          {' '}Incremental experiment cost {formatMoney(costs.experiment?.incremental_cost_usd)}; completeness depends on all component telemetry.
          {costs.experiment?.index_reused === true && ' Baseline index ingestion is historical and excluded from incremental cost.'}
        </p>
      </div>
      <div className="notice">
        <StatusBadge status={criticalRegressions.length ? 'failed' : 'completed'} />
        {' '}
        Critical scenarios: {formatCount(report.critical_scenarios.sample_count)} · {formatCount(report.critical_scenarios.improved_sample_ids.length)} improved · {formatCount(criticalRegressions.length)} regressed.
        {criticalRegressions.length > 0 && <> Regression indicators: {criticalRegressions.join(', ')}</>}
        {' '}Score changes are not proof of answer-quality change; manually review original evidence and answers.
      </div>
      <details className="detail-section">
        <summary>Sample-level changes · {formatCount(changingSamples.length)} changed of {formatCount(report.per_sample.length)}</summary>
        <div className="table-wrap">
          <table className="data-table">
            <thead><tr><th>Sample</th><th>Severity</th><th>Metric changes</th><th>Retrieved contexts</th><th>Answer changed</th><th>Critical regression</th></tr></thead>
            <tbody>{changingSamples.map((sample) => (
              <tr key={sample.sample_id}>
                <td><Identifier value={sample.sample_id} label="sample ID" length={18} /></td>
                <td>{sample.severity ?? 'Unknown'}</td>
                <td>{(() => {
                  const changedMetrics = report.metric_order.filter((metric) => (
                    sample.metrics[metric]?.status !== 'unchanged' &&
                    sample.metrics[metric]?.status !== 'not_evaluated'
                  ))
                  return changedMetrics.length
                    ? changedMetrics.map((metric) => (
                      <div key={metric}>{metricLabel(metric)} {deltaLabel(sample.metrics[metric]?.delta ?? null)}</div>
                    ))
                    : 'No paired score change'
                })()}</td>
                <td>{sample.retrieved_contexts_changed ? `Changed · ${sample.baseline_context_count} → ${sample.experiment_context_count}` : 'Unchanged'}</td>
                <td>{sample.response_changed ? 'Changed' : 'Unchanged'}</td>
                <td>{sample.critical_regressed ? 'Yes' : 'No'}</td>
              </tr>
            ))}</tbody>
          </table>
          {changingSamples.length === 0 && <p className="detail-text">No paired sample changes are available.</p>}
        </div>
      </details>
    </Panel>
  )
}

export function ProvenancePage({ data }: { data: DashboardData }) {
  const scoringRuns = data.runs.filter((run) => run.pipeline === 'evaluation_scoring')
  const indexes = data.index_manifests
  return (
    <>
      <PageHeading title="Index & provenance" description="Collection fingerprints and dataset-to-run lineage captured by the framework." />
      {scoringRuns.some((run) => run.dataset_provenance_status !== 'verified') && <div className="notice">One or more scoring datasets have unknown provenance. Legacy or externally supplied datasets are not assigned an index fingerprint.</div>}
      {indexes.length === 0 ? <Panel title="Index manifests"><EmptyPanel title="No verified index manifests" message="Only indexes with a valid manifest fingerprint are listed here." /></Panel> : indexes.map((index) => {
        const associated = data.runs.filter((run) => (
          run.index?.index_fingerprint === index.index_fingerprint ||
          run.dataset_provenance_status === 'verified' &&
          (run.manifest?.dataset_provenance as Record<string, unknown> | undefined)?.index_fingerprint === index.index_fingerprint
        ))
        return (
          <Panel key={index.index_fingerprint} title={index.collection_name} subtitle={`Collection ${index.collection_id}`}>
            <div className="grid grid-three">
              <Info label="Embedding model" value={`${index.embedding_model} · ${formatCount(index.embedding_dimensions)} dimensions`} />
              <Info label="Chunking" value={`${formatCount(index.chunking.chunk_size)} tokens · ${formatCount(index.chunking.chunk_overlap)} overlap · ${index.chunking.encoding}`} />
              <Info label="Distance / indexed chunks" value={`${index.distance_metric} · ${formatCount(index.indexed_chunk_count)}`} />
              <Info label="Index fingerprint" value={index.index_fingerprint} mono />
              <Info label="Indexed content fingerprint" value={index.indexed_content_sha256} mono />
              <Info label="Ingestion run" value={index.ingestion_run_id} mono />
            </div>
            <div className="detail-section"><h3>Source documents</h3>
              <div className="table-wrap"><table className="data-table"><thead><tr><th>Document</th><th>SHA-256</th></tr></thead><tbody>{index.source_documents.map((doc) => <tr key={doc.sha256}><td>{doc.name}</td><td><Identifier value={doc.sha256} label="source document fingerprint" length={18} /></td></tr>)}</tbody></table></div>
            </div>
            <div className="detail-section"><h3>Associated runs</h3>
              {associated.length ? <div className="status-row">{associated.map((run) => <span className="status-badge" key={`${run.pipeline}-${run.run_id}`}>{run.pipeline}: {run.run_id}</span>)}</div> : <p className="detail-text">No generation or evaluation run has been verified against this fingerprint.</p>}
            </div>
          </Panel>
        )
      })}
      <Panel title="Dataset provenance status" subtitle="Lineage is tied to dataset bytes and index fingerprint, not names alone">
        {scoringRuns.length === 0 ? <EmptyPanel title="No scoring runs" message="Evaluation lineage will appear after scoring artifacts are exported." /> : (
          <div className="table-wrap"><table className="data-table"><thead><tr><th>Scoring run</th><th>Dataset hash</th><th>Generation run</th><th>Index identity</th><th>Provenance</th></tr></thead>
            <tbody>{scoringRuns.map((run) => <tr key={run.run_id}><td><Identifier value={run.run_id} label="scoring run ID" length={16} /></td><td><Identifier value={run.dataset_hash} label="dataset hash" length={16} /></td><td><Identifier value={run.linked_runs?.generation} label="generation run ID" length={16} /></td><td><Identifier value={run.index?.index_fingerprint} label="index fingerprint" length={16} /></td><td>{run.dataset_provenance_status ?? 'unknown'}</td></tr>)}</tbody>
          </table></div>
        )}
      </Panel>
    </>
  )
}

export function HistoryPage({ runs }: { runs: DashboardRun[] }) {
  return (
    <>
      <PageHeading title="Execution history" description="Historical pipeline runs, execution attempts, failures, resumed work and completeness indicators." />
      {runs.length === 0 ? <Panel title="Run history"><EmptyPanel title="No runs exported" message="Run the exporter after a local ingestion, generation or scoring execution." /></Panel> : (
        <Panel title="Pipeline runs" subtitle={`${formatCount(runs.length)} run(s) discovered from local artifacts`}>
          <div className="table-wrap"><table className="data-table history-table">
            <thead><tr><th>Run ID / pipeline</th><th>Dataset split</th><th>Attempts</th><th>Status</th><th>Model configuration</th><th>Samples</th><th>Failed samples</th><th>Resumed attempts</th><th>Duration</th><th>Tokens</th><th>Cost</th><th>Completeness</th></tr></thead>
            <tbody>{runs.map((run) => {
              const executions = Object.values(run.telemetry?.executions ?? {})
              const failedIds = run.telemetry_events?.filter((event) => event.event === 'sample' && event.status === 'failed').map((event) => String(event.sample_id ?? '')) ?? []
              const models = (run.manifest?.models ?? {}) as Record<string, unknown>
              return <tr key={`${run.pipeline}-${run.run_id}`}>
                <td><Identifier value={run.run_id} label="run ID" length={22} /><br /><span className="context-meta">{run.pipeline}</span></td>
                <td>{datasetSplitLabel(run)}</td>
                <td>{formatCount(executions.length)}</td><td><StatusBadge status={run.status} /></td>
                <td>{Object.values(models).filter((value): value is string => typeof value === 'string').join(', ') || 'Not recorded'}</td>
                <td>{formatCount(run.samples.length || run.sample_ids?.length)}</td>
                <td>{failedIds.length ? failedIds.join(', ') : 'None recorded'}</td>
                <td>{formatCount(executions.filter((item) => item.resumed).length)}</td>
                <td>{formatDuration(run.duration_seconds)}</td>
                <td>{formatCount(run.telemetry?.totals?.total_tokens)}</td><td>{formatMoney(run.telemetry?.totals?.cost_usd)}</td>
                <td><div className="check-list"><span>History {run.telemetry?.history_complete === true ? 'complete' : 'incomplete / unknown'}</span><span>Usage {run.telemetry?.totals?.usage_complete === true ? 'complete' : 'incomplete / unknown'}</span><span>Cost {run.telemetry?.totals?.cost_complete === true ? 'complete' : 'incomplete / unknown'}</span></div></td>
              </tr>
            })}</tbody>
          </table></div>
        </Panel>
      )}
      <Panel title="Artifact health" subtitle="Missing and incompatible inputs are exposed as diagnostics">
        <div className="status-row"><span className="status-badge"><CircleHelp size={13} />Unknown data is not presented as zero</span><span className="status-badge"><GitCompareArrows size={13} />Run IDs and dataset hashes anchor joins</span></div>
      </Panel>
    </>
  )
}

export function QualityPage({ data }: { data: DashboardData }) {
  const results = data.quality_gates.results ?? []
  return (
    <>
      <PageHeading title="Quality gates" description="Versioned sample, aggregate and business-critical results. Proposed thresholds are reported but never enforced." />
      {results.length === 0 && (
        <Panel title="Gate configuration" className="quality-placeholder">
          {data.quality_gates.configured ? (
            <div className="notice">Quality-gate artifacts were found, but no supported result could be loaded. Review artifact warnings; no status is inferred.</div>
          ) : (
            <div className="empty-state"><ShieldCheck size={24} /><h2>Not configured</h2><p>No quality-gate results are available.</p></div>
          )}
          {data.quality_gates.artifacts.length > 0 && <ul>{data.quality_gates.artifacts.map((path) => <li key={path} className="mono">{path}</li>)}</ul>}
        </Panel>
      )}
      {results.map((result) => <QualityGatePanel key={result.artifact_path} result={result} />)}
    </>
  )
}

function QualityGatePanel({ result }: { result: QualityGateResult }) {
  const { sample, aggregate, critical } = result.levels
  const metricOrder = result.metric_order.filter((metric) => metricNames.includes(
    metric as (typeof metricNames)[number],
  ))
  return (
    <Panel
      title={`Quality-gate result · ${result.run.run_id}`}
      subtitle={`${result.proposal_id} · ${result.thresholds.status} thresholds · ${result.artifact_path}`}
    >
      <div className="status-row">
        <span className="status-badge">Overall: {result.overall_status}</span>
        <span className="status-badge">Sample level: {sample.status}</span>
        <span className="status-badge">Aggregate level: {aggregate.status}</span>
        <span className="status-badge">Critical level: {critical.status}</span>
        <span className="status-badge">
          {result.enforcement.enabled ? 'Enforcement enabled' : 'Not enforced'}
        </span>
      </div>
      <p className="detail-text">
        {result.dataset.split === 'holdout' ? 'Holdout' : 'Development'} dataset · {formatCount(result.dataset.sample_count)} samples · Judge {result.run.model ?? 'Unknown'} · Index <Identifier value={result.dataset.index_fingerprint} label="index fingerprint" length={14} />
      </p>
      <div className="table-wrap">
        <table className="data-table">
          <thead><tr><th>Aggregate metric</th><th>Observed mean</th><th>Minimum</th><th>Samples observed</th><th>Status</th></tr></thead>
          <tbody>{metricOrder.map((metric) => {
            const item = aggregate.metrics[metric]
            return <tr key={metric}>
              <td>{metricLabel(metric)}</td>
              <td>{formatScore(item?.score)}</td>
              <td>{formatScore(item?.minimum_score)}</td>
              <td>{formatCount(item?.observed_sample_count ?? aggregate.sample_count)}</td>
              <td>{item?.status ?? 'not_evaluated'}</td>
            </tr>
          })}</tbody>
        </table>
      </div>
      <div className="status-row" aria-label="Sample outcomes by dataset category">
        {Object.entries(sample.by_category ?? {}).map(([category, counts]) => (
          <span className="status-badge" key={`sample-${category}`}>
            {category}: {formatCount(counts.sample_count)} · {formatCount(counts.passed_samples)} pass · {formatCount(counts.failed_samples)} fail · {formatCount(counts.incomplete_samples)} incomplete
          </span>
        ))}
        {Object.entries(critical.by_category ?? {}).map(([category, counts]) => (
          <span className="status-badge" key={`critical-${category}`}>
            Critical {category}: {formatCount(counts.sample_count)} · {formatCount(counts.passed_samples)} pass · {formatCount(counts.failed_samples)} fail · {formatCount(counts.incomplete_samples)} incomplete
          </span>
        ))}
      </div>
      <div className="status-row">
        <span>History {result.telemetry_completeness.history_complete == null ? 'unknown' : result.telemetry_completeness.history_complete ? 'complete' : 'incomplete'}</span>
        <span>Usage {result.telemetry_completeness.usage_complete == null ? 'unknown' : result.telemetry_completeness.usage_complete ? 'complete' : 'incomplete'}</span>
        <span>Cost {result.telemetry_completeness.cost_complete == null ? 'unknown' : result.telemetry_completeness.cost_complete ? 'complete' : 'incomplete'}</span>
        <span>Would pass {result.enforcement.would_pass == null ? 'not determined' : result.enforcement.would_pass ? 'yes' : 'no'}</span>
      </div>
      <details className="detail-section">
        <summary>Sample results · {formatCount(sample.sample_count)} total · {formatCount(critical.sample_count)} critical</summary>
        <div className="table-wrap">
          <table className="data-table">
            <thead><tr><th>Sample</th><th>Category / severity</th><th>Evaluation</th><th>Sample gate</th><th>Critical gate</th><th>Metric scores</th><th>Business checks</th></tr></thead>
            <tbody>{sample.samples.map((item) => {
              const criticalItem = critical.samples.find((candidate) => candidate.sample_id === item.sample_id) ?? item
              return <tr key={item.sample_id}>
                <td><Identifier value={item.sample_id} label="sample ID" length={20} /></td>
                <td>{item.category ?? 'Unknown'} · {item.severity ?? 'Unknown'}</td>
                <td>{item.evaluation_status}</td>
                <td>{item.sample_gate_status}</td>
                <td>{criticalItem.severity?.toLowerCase() === 'critical' ? criticalItem.critical_gate_status : 'Not critical'}</td>
                <td><MetricScoreList metrics={item.sample_metrics} metricOrder={metricOrder} /></td>
                <td>{criticalItem.severity?.toLowerCase() === 'critical'
                  ? Object.entries(criticalItem.business_checks).map(([name, check]) => (
                    <span className="status-badge" key={name}>{name.replaceAll('_', ' ')}: {check.status}</span>
                  ))
                  : '—'}</td>
              </tr>
            })}</tbody>
          </table>
        </div>
      </details>
    </Panel>
  )
}

function MetricScoreList({ metrics, metricOrder }: {
  metrics: Record<string, QualityGateMetricResult>
  metricOrder: string[]
}) {
  return <div className="check-list">{metricOrder.map((metric) => {
    const item = metrics[metric]
    return <span key={metric}>{metricLabel(metric)}: {formatScore(item?.score)} / min {formatScore(item?.minimum_score)} ({item?.status ?? 'not_evaluated'})</span>
  })}</div>
}

function JudgeComparisonPanel({ report }: { report: JudgeComparisonReport }) {
  const usageRows = report.metric_order.map((metric) => ({
    metric,
    gpt4o: report.judges.gpt4o.metric_usage[metric],
    gpt5: report.judges.gpt5.metric_usage[metric],
  }))
  return (
    <Panel
      title="Captured GPT-4o vs GPT-5 judge comparison"
      subtitle={`${report.comparison_id ?? 'Comparison'} · ${report.artifact_path}`}
    >
      <div className="notice">
        {report.comparison_status === 'complete' ? 'Paired development-set comparison is complete.' : 'Comparison is incomplete; unavailable paired deltas are not inferred.'}
        {' '}Score differences indicate judge disagreement on the same captured answers and contexts, not a RAG quality regression.
      </div>
      <p className="detail-text">
        Dataset <Identifier value={report.dataset.sha256} label="dataset hash" length={14} /> · {formatCount(report.dataset.sample_count)} development samples · Generation <Identifier value={report.dataset.generation_run_id} label="generation run ID" length={16} />
      </p>
      <div className="table-wrap">
        <table className="data-table">
          <thead><tr><th>Judge</th><th>Model / run</th><th>Completed / failed</th><th>LLM calls</th><th>Embedding calls</th><th>HTTP / retries</th><th>Tokens</th><th>Cost</th><th>Duration</th><th>Completeness</th></tr></thead>
          <tbody>{(['gpt4o', 'gpt5'] as const).map((key) => {
            const judge = report.judges[key]
            return <tr key={key}>
              <td>{key === 'gpt4o' ? 'GPT-4o' : 'GPT-5'}</td>
              <td>{judge.model ?? 'Unknown'} · <Identifier value={judge.run_id} label="scoring run ID" length={16} /></td>
              <td>{formatCount(judge.completed_samples)} / {formatCount(judge.failed_samples)}</td>
              <td>{formatCount(judge.totals?.logical_llm_calls)}</td>
              <td>{formatCount(judge.totals?.embedding_calls)}</td>
              <td>{formatCount(judge.totals?.http_attempts)} / {formatCount(judge.totals?.http_retries)}</td>
              <td>{formatCount(judge.totals?.total_tokens)}</td>
              <td>{formatMoney(judge.totals?.cost_usd)}</td>
              <td>{formatDuration(judge.duration_seconds)}</td>
              <td>Summary {judge.summary_status} · History {judge.history_complete == null ? 'unknown' : judge.history_complete ? 'complete' : 'incomplete'} · Usage {judge.usage_complete == null ? 'unknown' : judge.usage_complete ? 'complete' : 'incomplete'} · Cost {judge.cost_complete == null ? 'unknown' : judge.cost_complete ? 'complete' : 'incomplete'}</td>
            </tr>
          })}</tbody>
        </table>
      </div>
      <div className="table-wrap detail-section">
        <table className="data-table">
          <thead><tr><th>Metric</th><th>GPT-4o aggregate</th><th>GPT-5 aggregate</th><th>Paired samples</th><th>GPT-5 − GPT-4o</th><th>GPT-4o calls / tokens / cost / duration</th><th>GPT-5 calls / tokens / cost / duration</th></tr></thead>
          <tbody>{usageRows.map(({ metric, gpt4o, gpt5 }) => {
            const difference = report.aggregate_differences[metric]
            return <tr key={metric}>
              <td>{metricLabel(metric)}</td>
              <td>{formatScore(difference?.gpt4o_run_aggregate)}</td>
              <td>{formatScore(difference?.gpt5_run_aggregate)}</td>
              <td>{formatCount(difference?.paired_sample_count)}</td>
              <td>{difference?.delta_gpt5_minus_gpt4o == null ? 'Not calculated' : `${(difference.delta_gpt5_minus_gpt4o * 100).toFixed(2)} pp`}</td>
              <td>{formatCount(gpt4o?.totals?.logical_llm_calls)} / {formatCount(gpt4o?.totals?.total_tokens)} / {formatMoney(gpt4o?.totals?.cost_usd)} / {formatDuration(gpt4o?.duration_seconds)}</td>
              <td>{formatCount(gpt5?.totals?.logical_llm_calls)} / {formatCount(gpt5?.totals?.total_tokens)} / {formatMoney(gpt5?.totals?.cost_usd)} / {formatDuration(gpt5?.duration_seconds)}</td>
            </tr>
          })}</tbody>
        </table>
      </div>
      {report.metric_duration_scope && <p className="context-meta">{report.metric_duration_scope}</p>}
      <details className="detail-section">
        <summary>Per-sample judge scores · {formatCount(report.per_sample.length)} samples</summary>
        <div className="table-wrap">
          <table className="data-table">
            <thead><tr><th>Sample</th><th>Category / severity</th>{report.metric_order.map((metric) => <th key={metric}>{metricLabel(metric)} Δ</th>)}</tr></thead>
            <tbody>{report.per_sample.map((sample) => <tr key={sample.sample_id}>
              <td><Identifier value={sample.sample_id} label="sample ID" length={18} /></td>
              <td>{sample.category ?? 'Unknown'} · {sample.severity ?? 'Unknown'}</td>
              {report.metric_order.map((metric) => {
                const delta = sample.metrics[metric]?.delta_gpt5_minus_gpt4o
                return <td key={metric}>{delta == null ? 'Not calculated' : `${(delta * 100).toFixed(2)} pp`}</td>
              })}
            </tr>)}</tbody>
          </table>
        </div>
      </details>
    </Panel>
  )
}

function Info({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return <div className="mini-stat"><div className="mini-stat-label">{label}</div><div className={`mini-stat-value ${mono ? 'mono' : ''}`}>{mono ? <Identifier value={value} label={label.toLowerCase()} length={18} /> : value}</div></div>
}
