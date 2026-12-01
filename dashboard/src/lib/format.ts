export function formatCount(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? 'Unknown' : new Intl.NumberFormat().format(value)
}

export function formatMoney(value: string | number | null | undefined): string {
  if (value == null || value === '') return 'Unknown'
  const amount = typeof value === 'string' ? Number(value) : value
  if (!Number.isFinite(amount)) return 'Unknown'
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
    maximumFractionDigits: 8,
  }).format(amount)
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return 'Not reported'
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`
  if (seconds < 60) return `${seconds.toFixed(1)} s`
  const minutes = Math.floor(seconds / 60)
  return `${minutes}m ${Math.round(seconds % 60)}s`
}

export function formatScore(score: number | null | undefined): string {
  if (score == null || !Number.isFinite(score)) return 'Not scored'
  return `${(score * 100).toFixed(2)}%`
}

export function shortId(value: string | null | undefined, length = 12): string {
  if (!value) return '—'
  return value.length > length ? `${value.slice(0, length)}…` : value
}
