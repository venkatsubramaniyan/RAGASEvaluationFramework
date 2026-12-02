import {
  Activity, BarChart3, Blocks, BookOpenCheck, ChevronLeft, ChevronRight,
  CircleDollarSign, Clock3, Command, Database, Moon, Network, RefreshCw,
  Search, ShieldCheck, Sun, Waypoints,
} from 'lucide-react'
import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { Button } from './components/ui/button'
import { loadDashboardData } from './lib/data'
import type { DashboardData, DashboardRun, LoadState } from './types'
const ApiPage = lazy(() => import('./pages/Analytics').then((module) => ({ default: module.ApiPage })))
const CostPage = lazy(() => import('./pages/Analytics').then((module) => ({ default: module.CostPage })))
const MetricPage = lazy(() => import('./pages/Analytics').then((module) => ({ default: module.MetricPage })))
const ComparePage = lazy(() => import('./pages/Governance').then((module) => ({ default: module.ComparePage })))
const HistoryPage = lazy(() => import('./pages/Governance').then((module) => ({ default: module.HistoryPage })))
const ProvenancePage = lazy(() => import('./pages/Governance').then((module) => ({ default: module.ProvenancePage })))
const QualityPage = lazy(() => import('./pages/Governance').then((module) => ({ default: module.QualityPage })))
const OverviewPage = lazy(() => import('./pages/Overview').then((module) => ({ default: module.OverviewPage })))
const SamplesPage = lazy(() => import('./pages/Samples').then((module) => ({ default: module.SamplesPage })))

const navigation = [
  { id: 'overview', label: 'Overview', icon: BarChart3 },
  { id: 'samples', label: 'Sample explorer', icon: Search },
  { id: 'metrics', label: 'Metric analytics', icon: Activity },
  { id: 'costs', label: 'Tokens & cost', icon: CircleDollarSign },
  { id: 'api', label: 'API trace explorer', icon: Waypoints },
  { id: 'compare', label: 'Experiment comparison', icon: Network },
  { id: 'provenance', label: 'Index & provenance', icon: Database },
  { id: 'history', label: 'Execution history', icon: Clock3 },
  { id: 'quality', label: 'Quality gates', icon: ShieldCheck },
] as const

type PageId = (typeof navigation)[number]['id']

const titles: Record<PageId, string> = {
  overview: 'Evaluation overview',
  samples: 'Sample explorer',
  metrics: 'Metric analytics',
  costs: 'Tokens & cost',
  api: 'API trace explorer',
  compare: 'Experiment comparison',
  provenance: 'Index & provenance',
  history: 'Execution history',
  quality: 'Quality gates',
}

function EmptyState({ state, onRefresh }: { state: LoadState; onRefresh: () => void }) {
  if (state.status === 'loading') {
    return <div className="empty-state" role="status"><Activity size={22} /><h2>Loading local artifacts</h2><p>Reading the exported dashboard snapshot from this machine.</p></div>
  }
  if (state.status === 'missing') {
    return (
      <div className="empty-state">
        <Database size={24} />
        <h2>No dashboard export found</h2>
        <p>Export local artifacts from the repository root, then refresh this page.</p>
        <p className="code-block" style={{ maxWidth: 720, margin: '14px auto' }}>
          uv run python -m utils.dashboard_export
        </p>
        <Button onClick={onRefresh}><RefreshCw size={15} /> Refresh</Button>
      </div>
    )
  }
  if (state.status === 'invalid') {
    return <div className="empty-state" role="alert"><Blocks size={24} /><h2>Export format is incompatible</h2><p>The data file is malformed or uses an unsupported schema. Re-run the exporter and refresh.</p><Button onClick={onRefresh}>Try again</Button></div>
  }
  if (state.status === 'error') {
    return <div className="empty-state" role="alert"><Blocks size={24} /><h2>Dashboard data is unavailable</h2><p>{state.message}</p><Button onClick={onRefresh}>Try again</Button></div>
  }
  return null
}

function NoRunState() {
  return <div className="empty-state"><Database size={24} /><h2>No evaluation run selected</h2><p>Export scoring artifacts or choose a run from the selector in the header.</p></div>
}

function ArtifactWarnings({ data, selectedRun }: { data: DashboardData; selectedRun?: DashboardRun }) {
  const relatedRunIds = new Set([
    selectedRun?.run_id,
    selectedRun?.linked_runs?.generation,
    selectedRun?.linked_runs?.ingestion,
  ].filter((value): value is string => Boolean(value)))
  const warnings = data.diagnostics.map((diagnostic) => {
    const affectedRun = data.runs.find((run) => (
      diagnostic.path.includes(run.run_id) ||
      diagnostic.message.includes(run.run_id) ||
      Object.values(run.artifact_paths ?? {}).includes(diagnostic.path)
    ))
    return {
      diagnostic,
      affectedRun,
      selectedRelated: Boolean(affectedRun && relatedRunIds.has(affectedRun.run_id)),
      target: diagnostic.path || (affectedRun ? `${affectedRun.pipeline} run ${affectedRun.run_id}` : 'Artifact not identified'),
    }
  })
  const selectedWarnings = warnings.filter((item) => item.selectedRelated)
  const historicalWarnings = warnings.filter((item) => !item.selectedRelated)

  return (
    <details className="warning-disclosure">
      <summary>
        {warnings.length} artifact warning{warnings.length === 1 ? '' : 's'}
        <span>{selectedWarnings.length
          ? `${selectedWarnings.length} affect selected or linked runs · ${historicalWarnings.length} historical or unrelated`
          : `${historicalWarnings.length} historical or unrelated`}</span>
      </summary>
      <div className="warning-list">
        {selectedWarnings.length > 0 && (
          <>
            <div className="warning-group-label">Selected run and linked artifacts</div>
            {selectedWarnings.map(({ diagnostic, target }, index) => (
              <div className="warning-item" key={`selected-${diagnostic.code}-${index}`}>
                <div className="warning-item-title">{diagnostic.code} · {target}</div>
                <div className="warning-item-reason">{diagnostic.message}</div>
              </div>
            ))}
          </>
        )}
        {historicalWarnings.length > 0 && (
          <>
            <div className="warning-group-label">{selectedRun ? 'Historical or unrelated artifacts' : 'Artifact history'}</div>
            {historicalWarnings.map(({ diagnostic, target }, index) => (
              <div className="warning-item" key={`historical-${diagnostic.code}-${index}`}>
                <div className="warning-item-title">{diagnostic.code} · {target}</div>
                <div className="warning-item-reason">{diagnostic.message}</div>
              </div>
            ))}
          </>
        )}
      </div>
    </details>
  )
}

export default function App() {
  const [loadState, setLoadState] = useState<LoadState>({ status: 'loading' })
  const [page, setPage] = useState<PageId>('overview')
  const [collapsed, setCollapsed] = useState(false)
  const [dark, setDark] = useState(() => {
    try { return localStorage.getItem('rag-dashboard-theme') === 'dark' } catch { return false }
  })
  const [selectedRunId, setSelectedRunId] = useState('')
  const [selectedSampleId, setSelectedSampleId] = useState<string | undefined>()

  const refresh = async () => {
    setLoadState({ status: 'loading' })
    setLoadState(await loadDashboardData())
  }

  useEffect(() => {
    let active = true
    void loadDashboardData().then((state) => {
      if (active) setLoadState(state)
    })
    return () => { active = false }
  }, [])
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
    try { localStorage.setItem('rag-dashboard-theme', dark ? 'dark' : 'light') } catch { /* local preference is optional */ }
  }, [dark])

  const evaluationRuns = useMemo(
    () => loadState.status === 'ready'
      ? loadState.data.runs.filter((run) => run.pipeline === 'evaluation_scoring')
      : [],
    [loadState],
  )
  const activeRunId = evaluationRuns.some((run) => run.run_id === selectedRunId)
    ? selectedRunId
    : evaluationRuns[evaluationRuns.length - 1]?.run_id ?? ''
  const selectedRun = evaluationRuns.find((run) => run.run_id === activeRunId)
  const onSelectSample = (id: string) => {
    setSelectedSampleId(id)
    setPage('samples')
  }

  const renderPage = (run: DashboardRun | undefined) => {
    if (loadState.status !== 'ready') return <EmptyState state={loadState} onRefresh={() => void refresh()} />
    if (!run && page !== 'history' && page !== 'provenance' && page !== 'quality') {
      return <NoRunState />
    }
    switch (page) {
      case 'overview': return run ? <OverviewPage data={loadState.data} run={run} /> : null
      case 'samples': return run ? <SamplesPage run={run} selectedSampleId={selectedSampleId} onSelectSample={setSelectedSampleId} /> : null
      case 'metrics': return run ? <MetricPage run={run} onSelectSample={onSelectSample} /> : null
      case 'costs': return run ? <CostPage data={loadState.data} run={run} /> : null
      case 'api': return run ? <ApiPage run={run} /> : null
      case 'compare': return <ComparePage runs={evaluationRuns} reports={loadState.data.judge_comparisons ?? []} experiments={loadState.data.experiment_comparisons ?? []} />
      case 'provenance': return <ProvenancePage data={loadState.data} />
      case 'history': return <HistoryPage runs={loadState.data.runs} />
      case 'quality': return <QualityPage data={loadState.data} />
    }
  }

  const activeTitle = titles[page]
  return (
    <div className="app-shell">
      <aside className={`sidebar ${collapsed ? 'is-collapsed' : ''}`}>
        <div className="brand">
          <div className="brand-mark"><Command size={19} /></div>
          <div><div className="brand-title">RAG Observatory</div><div className="brand-subtitle">Evaluation workspace</div></div>
        </div>
        <div className="nav-label">Workspace</div>
        <nav className="nav-list" aria-label="Dashboard pages">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              className="nav-item"
              aria-current={page === id ? 'page' : undefined}
              aria-label={label}
              title={collapsed ? label : undefined}
              onClick={() => setPage(id)}
            >
              <Icon size={17} aria-hidden="true" /><span className="nav-text">{label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">
          <BookOpenCheck size={15} /> Local, read-only analytics<br />
          Data stays on this machine
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <Button
              variant="ghost"
              size="icon"
              className="desktop-only"
              aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              onClick={() => setCollapsed((value) => !value)}
            >
              {collapsed ? <ChevronRight size={17} /> : <ChevronLeft size={17} />}
            </Button>
            <div>
              <div className="topbar-title">{activeTitle}</div>
              <div className="topbar-caption">RAGAS evaluation and execution observability</div>
            </div>
          </div>
          <div className="topbar-actions">
            <label className="sr-only" htmlFor="run-select">Evaluation run</label>
            <select
              id="run-select"
              className="run-select"
              value={activeRunId}
              title={activeRunId || 'No scoring runs available'}
              onChange={(event) => {
                setSelectedRunId(event.target.value)
                setSelectedSampleId(undefined)
              }}
              disabled={evaluationRuns.length === 0}
            >
              {evaluationRuns.length === 0 && <option value="">No scoring runs</option>}
              {evaluationRuns.map((run) => (
                <option key={run.run_id} value={run.run_id}>{run.run_id}</option>
              ))}
            </select>
            <Button variant="outline" size="icon" aria-label="Refresh dashboard data" onClick={() => void refresh()}>
              <RefreshCw size={16} />
            </Button>
            <Button variant="ghost" size="icon" aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'} onClick={() => setDark((value) => !value)}>
              {dark ? <Sun size={16} /> : <Moon size={16} />}
            </Button>
          </div>
        </header>
        <main className="page-container">
          {loadState.status === 'ready' && loadState.data.diagnostics.length > 0 && (
            <ArtifactWarnings data={loadState.data} selectedRun={selectedRun} />
          )}
          <Suspense fallback={<div className="empty-state" role="status">Loading dashboard view</div>}>
            {renderPage(selectedRun)}
          </Suspense>
        </main>
      </div>
    </div>
  )
}
