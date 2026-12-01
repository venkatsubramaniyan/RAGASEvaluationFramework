import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import type { DashboardData } from './types'

const { loadDashboardData } = vi.hoisted(() => ({
  loadDashboardData: vi.fn(),
}))

vi.mock('./lib/data', () => ({ loadDashboardData }))

const emptyData: DashboardData = {
  schema_version: 1,
  exported_at: '2026-01-01T00:00:00Z',
  pricing: null,
  datasets: [],
  index_manifests: [],
  runs: [],
  quality_gates: { configured: false, artifacts: [] },
  diagnostics: [{
    severity: 'warning',
    code: 'incompatible_telemetry',
    path: 'logs/telemetry/old-run.summary.json',
    message: 'Telemetry summary has an unsupported schema.',
  }],
}

describe('dashboard shell', () => {
  beforeEach(() => {
    loadDashboardData.mockReset()
    loadDashboardData.mockResolvedValue({ status: 'ready', data: emptyData })
  })

  it('loads local data and exposes all dashboard pages', async () => {
    render(<App />)
    expect(await screen.findByText('No evaluation run selected')).toBeInTheDocument()
    const warning = screen.getByText(/1 artifact warning/)
    expect(warning).toBeInTheDocument()
    expect(screen.getByText('1 historical or unrelated')).toBeInTheDocument()
    fireEvent.click(warning)
    expect(screen.getByText('incompatible_telemetry · logs/telemetry/old-run.summary.json')).toBeInTheDocument()
    expect(screen.getByText('Artifact history')).toBeInTheDocument()

    const pages = [
      'Overview', 'Sample explorer', 'Metric analytics', 'Tokens & cost',
      'API trace explorer', 'Experiment comparison', 'Index & provenance',
      'Execution history', 'Quality gates',
    ]
    for (const page of pages) {
      expect(screen.getByRole('button', { name: page })).toBeInTheDocument()
    }

    fireEvent.click(screen.getByRole('button', { name: 'Execution history' }))
    expect(await screen.findByText('No runs exported')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Quality gates' }))
    expect(await screen.findByText('Not configured')).toBeInTheDocument()
  })
})
