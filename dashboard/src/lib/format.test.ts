import { describe, expect, it } from 'vitest'
import { formatCount, formatDuration, formatMoney, formatScore } from './format'

describe('dashboard value formatting', () => {
  it('uses explicit missing-data labels and consistent score precision', () => {
    expect(formatCount(null)).toBe('Unknown')
    expect(formatDuration(undefined)).toBe('Not reported')
    expect(formatScore(null)).toBe('Not scored')
    expect(formatScore(0.5)).toBe('50.00%')
    expect(formatScore(1)).toBe('100.00%')
  })

  it('displays estimated money without changing source values', () => {
    expect(formatMoney('0.04461226')).toBe('$0.04461226')
    expect(formatMoney(null)).toBe('Unknown')
  })
})
