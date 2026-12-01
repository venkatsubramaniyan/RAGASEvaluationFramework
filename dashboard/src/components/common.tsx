import { AlertCircle, Check, CheckCircle2, CircleHelp, Copy } from 'lucide-react'
import { useState } from 'react'
import { Badge } from './ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from './ui/card'
import { formatMoney } from '../lib/format'

export const metricNames = [
  'context_precision',
  'context_recall',
  'faithfulness',
  'answer_relevancy',
  'answer_correctness',
] as const

export function metricLabel(metric: string): string {
  const known: Record<string, string> = {
    context_precision: 'Context precision',
    context_recall: 'Context recall',
    faithfulness: 'Faithfulness',
    answer_relevancy: 'Answer relevancy',
    answer_correctness: 'Answer correctness',
  }
  return known[metric] ?? metric.replaceAll('_', ' ')
}

export function PageHeading({ title, description, children }: {
  title: string
  description: string
  children?: React.ReactNode
}) {
  return (
    <div className="page-heading">
      <div><h1>{title}</h1><p>{description}</p></div>
      {children}
    </div>
  )
}

export function Panel({ title, subtitle, children, className = '' }: {
  title: string
  subtitle?: string
  children: React.ReactNode
  className?: string
}) {
  return (
    <Card className={`panel ${className}`}>
      <CardHeader className="panel-header">
        <div><CardTitle className="panel-title">{title}</CardTitle>{subtitle && <p className="panel-subtitle">{subtitle}</p>}</div>
      </CardHeader>
      <CardContent className="panel-content">{children}</CardContent>
    </Card>
  )
}

export function StatCard({ label, value, note, icon: Icon }: {
  label: string
  value: React.ReactNode
  note?: string
  icon: React.ComponentType<{ size?: number }>
}) {
  return (
    <Card className="panel kpi-card">
      <div className="kpi-label"><Icon size={15} />{label}</div>
      <div className="kpi-value">{value}</div>
      {note && <div className="kpi-note">{note}</div>}
    </Card>
  )
}

export function StatusBadge({ status }: { status?: string | null }) {
  const value = status ?? 'unknown'
  const variant = value === 'completed' ? 'success'
    : value === 'failed' || value === 'interrupted' ? 'danger'
      : value === 'running' ? 'default'
        : value === 'unknown' || value === 'unfinished' ? 'warning' : 'outline'
  return <Badge variant={variant}>{value.replaceAll('_', ' ')}</Badge>
}

export function Completeness({ label, complete }: { label: string; complete?: boolean | null }) {
  if (complete === true) {
    return <span className="status-badge"><CheckCircle2 size={13} color="#0b9a72" />{label} complete</span>
  }
  if (complete === false) {
    return <span className="status-badge"><AlertCircle size={13} color="#c07d17" />{label} incomplete</span>
  }
  return <span className="status-badge"><CircleHelp size={13} />{label} unknown</span>
}

export function EmptyPanel({ title, message }: { title: string; message: string }) {
  return <div className="empty-state"><CircleHelp size={21} /><h2>{title}</h2><p>{message}</p></div>
}

export function CostValue({ value }: { value?: string | number | null }) {
  return <span>{formatMoney(value)}</span>
}

export function Identifier({ value, label, length = 18 }: {
  value?: string | null
  label: string
  length?: number
}) {
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle')
  if (!value) return <span>Unknown</span>
  const display = value.length > length ? `${value.slice(0, length)}…` : value

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value)
      setCopyState('copied')
    } catch {
      setCopyState('failed')
    }
  }

  return (
    <span className="identifier-wrap">
      <span className="identifier mono" title={value}>{display}</span>
      <button type="button" className="copy-button" onClick={() => void copy()} aria-label={`Copy ${label}`} title={`Copy ${label}`}>
        {copyState === 'copied' ? <Check size={13} /> : <Copy size={13} />}
      </button>
      <span className="sr-only" aria-live="polite">
        {copyState === 'copied' ? `${label} copied` : copyState === 'failed' ? `Could not copy ${label}` : ''}
      </span>
    </span>
  )
}

export function asNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

export function asString(value: unknown): string | null {
  return typeof value === 'string' ? value : null
}

export function asRecord(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {}
}
