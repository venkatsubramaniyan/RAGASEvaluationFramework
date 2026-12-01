import { afterEach, describe, expect, it, vi } from 'vitest'
import { isDashboardData, loadDashboardData } from './data'
import type { DashboardData } from '../types'

const validData: DashboardData = {
  schema_version: 1,
  exported_at: '2026-01-01T00:00:00Z',
  pricing: null,
  datasets: [],
  index_manifests: [],
  runs: [],
  quality_gates: { configured: false, artifacts: [] },
  diagnostics: [],
}

afterEach(() => vi.unstubAllGlobals())

describe('dashboard data loading', () => {
  it('accepts the current versioned snapshot shape', () => {
    expect(isDashboardData(validData)).toBe(true)
    expect(isDashboardData({ ...validData, schema_version: 2 })).toBe(false)
  })

  it('distinguishes a missing snapshot from an HTTP error', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce({ status: 404 }))
    await expect(loadDashboardData()).resolves.toEqual({ status: 'missing' })

    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce({ status: 503, ok: false }))
    await expect(loadDashboardData()).resolves.toEqual({
      status: 'error',
      message: 'Dashboard data request failed (503).',
    })
  })

  it('rejects malformed or incompatible snapshots', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce({
      status: 200,
      ok: true,
      json: vi.fn().mockRejectedValueOnce(new SyntaxError('invalid')),
    }))
    await expect(loadDashboardData()).resolves.toEqual({ status: 'invalid' })

    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce({
      status: 200,
      ok: true,
      json: vi.fn().mockResolvedValueOnce({ schema_version: 2 }),
    }))
    await expect(loadDashboardData()).resolves.toEqual({ status: 'invalid' })
  })

  it('returns a valid snapshot and handles unavailable local data', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce({
      status: 200,
      ok: true,
      json: vi.fn().mockResolvedValueOnce(validData),
    }))
    await expect(loadDashboardData()).resolves.toEqual({ status: 'ready', data: validData })

    vi.stubGlobal('fetch', vi.fn().mockRejectedValueOnce(new Error('offline')))
    await expect(loadDashboardData()).resolves.toEqual({
      status: 'error',
      message: 'Dashboard data could not be reached.',
    })
  })
})
