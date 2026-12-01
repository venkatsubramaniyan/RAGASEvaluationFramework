import { AlertTriangle, CheckCheck, CircleHelp, GitCompareArrows, ShieldCheck } from 'lucide-react'
import { useState } from 'react'
import { EmptyPanel, Identifier, metricLabel, metricNames, PageHeading, Panel, StatusBadge } from '../components/common'
import { formatCount, formatDuration, formatMoney, formatScore } from '../lib/format'
import type { DashboardData, DashboardRun } from '../types'

export function ComparePage({ runs }: { runs: DashboardRun[] }) {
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
      {runs.length < 2 && <div className="notice">Only one evaluation run is currently available. Export additional historical runs to compare experiments.</div>}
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
            <thead><tr><th>Run ID / pipeline</th><th>Attempts</th><th>Status</th><th>Model configuration</th><th>Samples</th><th>Failed samples</th><th>Resumed attempts</th><th>Duration</th><th>Tokens</th><th>Cost</th><th>Completeness</th></tr></thead>
            <tbody>{runs.map((run) => {
              const executions = Object.values(run.telemetry?.executions ?? {})
              const failedIds = run.telemetry_events?.filter((event) => event.event === 'sample' && event.status === 'failed').map((event) => String(event.sample_id ?? '')) ?? []
              const models = (run.manifest?.models ?? {}) as Record<string, unknown>
              return <tr key={`${run.pipeline}-${run.run_id}`}>
                <td><Identifier value={run.run_id} label="run ID" length={22} /><br /><span className="context-meta">{run.pipeline}</span></td>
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
  return (
    <>
      <PageHeading title="Quality gates" description="A future view for Requirement 7 quality-gate artifacts." />
      <Panel title="Gate configuration" className="quality-placeholder">
        {data.quality_gates.configured ? (
          <div className="notice">Quality gate artifacts were detected, but this dashboard version does not interpret or enforce thresholds. No pass/fail result is inferred.</div>
        ) : (
          <div className="empty-state"><ShieldCheck size={24} /><h2>Not configured</h2><p>Quality gates have not been implemented. No thresholds, gate results or pass/fail status are available.</p></div>
        )}
        {data.quality_gates.artifacts.length > 0 && <ul>{data.quality_gates.artifacts.map((path) => <li key={path} className="mono">{path}</li>)}</ul>}
      </Panel>
    </>
  )
}

function Info({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return <div className="mini-stat"><div className="mini-stat-label">{label}</div><div className={`mini-stat-value ${mono ? 'mono' : ''}`}>{mono ? <Identifier value={value} label={label.toLowerCase()} length={18} /> : value}</div></div>
}
