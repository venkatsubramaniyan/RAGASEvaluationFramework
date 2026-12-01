import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { ComparePage } from './Governance'
import type { DashboardRun } from '../types'

function scoringRuns(datasetHashes: [string, string], coverage: [string[], string[]]): DashboardRun[] {
  return ['run-a', 'run-b'].map((run_id, index) => ({
    run_id,
    pipeline: 'evaluation_scoring',
    status: 'completed',
    samples: [],
    sample_ids: coverage[index],
    dataset_hash: datasetHashes[index],
    scores: { faithfulness: index === 0 ? 0.8 : 0.9 },
  }))
}

describe('experiment comparability warnings', () => {
  it('suppresses score deltas for different datasets', () => {
    const runs = scoringRuns(['a'.repeat(64), 'b'.repeat(64)], [['s1'], ['s1']])
    render(<ComparePage runs={runs} />)

    fireEvent.click(screen.getByRole('checkbox', { name: /run-a/ }))
    fireEvent.click(screen.getByRole('checkbox', { name: /run-b/ }))

    expect(screen.getByText(/different dataset hashes/)).toBeInTheDocument()
    expect(screen.queryByText('Δ vs baseline')).not.toBeInTheDocument()
  })

  it('suppresses score deltas when sample coverage differs', () => {
    const runs = scoringRuns(['a'.repeat(64), 'a'.repeat(64)], [['s1'], ['s1', 's2']])
    render(<ComparePage runs={runs} />)

    fireEvent.click(screen.getByRole('checkbox', { name: /run-a/ }))
    fireEvent.click(screen.getByRole('checkbox', { name: /run-b/ }))

    expect(screen.getAllByText(/sample coverage differs/).length).toBe(2)
    expect(screen.queryByText('Δ vs baseline')).not.toBeInTheDocument()
  })
})
