import type { DashboardData, LoadState } from '../types'

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function isDashboardData(value: unknown): value is DashboardData {
  return (
    isRecord(value) &&
    value.schema_version === 1 &&
    typeof value.exported_at === 'string' &&
    Array.isArray(value.runs) &&
    Array.isArray(value.datasets) &&
    Array.isArray(value.index_manifests) &&
    Array.isArray(value.diagnostics) &&
    isRecord(value.quality_gates) &&
    typeof value.quality_gates.configured === 'boolean'
  )
}

export async function loadDashboardData(
  url = '/data/dashboard.v1.json',
): Promise<LoadState> {
  let response: Response
  try {
    response = await fetch(url, { cache: 'no-store' })
  } catch {
    return { status: 'error', message: 'Dashboard data could not be reached.' }
  }
  if (response.status === 404) return { status: 'missing' }
  if (!response.ok) {
    return { status: 'error', message: `Dashboard data request failed (${response.status}).` }
  }
  let value: unknown
  try {
    value = await response.json()
  } catch {
    return { status: 'invalid' }
  }
  return isDashboardData(value) ? { status: 'ready', data: value } : { status: 'invalid' }
}
