// An answer as plain text, for the Copy button (plan 2026-12-16). Sources come from the citation
// fields the API returned, never from the answer text (core contribution 1).
import type { Citation, GeneratedAnswer, Region } from '@/api/types'
import { STATUS_LABELS } from '@/lib/citations'
import { regionLabel } from '@/lib/regions'

export type AskedAnswer = { query: string; region: Region; createdAt: string; answer: GeneratedAnswer }

function askedOn(createdAt: string): string {
  return new Date(createdAt).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' })
}

/** Everything needed to find the provision again: label, heading or case, status, version, link. */
export function sourceLine(c: Citation): string {
  return [
    c.citation,
    c.doc_type === 'award' ? c.case_name : c.section_title,
    c.doc_type === 'award' && 'Industrial Court award',
    STATUS_LABELS[c.status],
    c.source_version,
    c.source_url,
  ].filter(Boolean).join('; ')
}

export function dependencyNote(statute: string): string {
  return `Part of this depends on ${statute}, which GetRight does not hold.`
}

export function answerAsText({ query, region, createdAt, answer }: AskedAnswer): string {
  const body = (answer.answer ?? '').replace(/^#{1,6}\s+/gm, '').replaceAll('**', '')
  return [
    [
      `Question: ${query}`,
      answer.interpreted_as && `Interpreted as: ${answer.interpreted_as}`,
      `Territory: ${regionLabel(region)}`,
      `Asked: ${askedOn(createdAt)}`,
    ].filter(Boolean).join('\n'),
    body,
    answer.limits && `About your situation\n${answer.limits}`,
    [...answer.notes, ...answer.external_dependencies.map(dependencyNote)].join('\n'),
    `Sources\n${answer.citations.map((c) => `[${c.number}] ${sourceLine(c)}`).join('\n')}`,
    answer.disclaimer,
  ].filter(Boolean).join('\n\n')
}
