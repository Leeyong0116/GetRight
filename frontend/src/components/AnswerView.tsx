import { Fragment } from 'react'
import { Info, TriangleAlert } from 'lucide-react'
import type { Citation, GeneratedAnswer } from '@/api/types'
import { QuestionChips } from '@/components/QuestionChips'
import { Badge } from '@/components/ui/badge'
import { boldSegments, parseAnswer, type Statement } from '@/lib/answerText'
import { dependencyNote } from '@/lib/answerExport'
import { STATUS_LABELS, chipLabel } from '@/lib/citations'

type AnswerViewProps = {
  answer: GeneratedAnswer
  selected: number | null // the citation open in the source panel
  onSelect: (number: number) => void
  onAsk?: (question: string) => void // a suggested follow-up was picked: fill the question box
}

// Titles for the notices that replace an answer (abstention reasons from the API).
// A low score means the wording matched no provision well, not that the law is not held (plan 2026-12-01).
const NOTICE_TITLES: Record<string, string> = {
  language: 'English questions only',
  unclear_follow_up: 'Please ask the full question',
  clarify: 'Which do you mean?',
}

export function AnswerView({ answer, selected, onSelect, onAsk }: AnswerViewProps) {
  const byNumber = new Map(answer.citations.map((c) => [c.number, c]))

  return (
    <section aria-label="Answer" className="space-y-6">
      {answer.status === 'abstained' && answer.abstention && (
        <Notice title={NOTICE_TITLES[answer.abstention.reason] ?? 'No matching provision found'}>
          <p className="whitespace-pre-wrap">{answer.abstention.message}</p>
          {answer.abstention.reason !== 'clarify' && answer.abstention.statutes_held.length > 0 && (
            <details className="mt-2">
              <summary className="cursor-pointer font-medium">Statutes GetRight holds</summary>
              <ul className="mt-1 list-disc pl-5">
                {answer.abstention.statutes_held.map((statute) => <li key={statute}>{statute}</li>)}
              </ul>
            </details>
          )}
        </Notice>
      )}

      {answer.status === 'insufficient_context' && (
        <Notice title="No answer from the statutes held">
          <p>
            GetRight found related provisions, but they do not answer this question, so it did not write an answer.
            For help with your situation, contact the Department of Labour (JTKSM, JTK Sabah or JTK Sarawak).
          </p>
        </Notice>
      )}

      {answer.status === 'answered' && (
        <AnswerText text={answer.answer ?? ''} citations={byNumber} selected={selected} onSelect={onSelect} />
      )}

      {answer.limits && (
        <aside
          role="note"
          aria-label="About your situation"
          className="flex gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-sm leading-6"
        >
          <TriangleAlert className="mt-1 size-4 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden />
          <div>
            <p className="font-semibold">About your situation</p>
            <p>{answer.limits}</p>
          </div>
        </aside>
      )}

      {onAsk && (
        <QuestionChips label={answer.abstention?.reason === 'clarify' ? 'Choose one' : 'You can also ask'}
                       questions={answer.follow_up_questions ?? []} onPick={onAsk} />
      )}

      {answer.external_dependencies.length > 0 && (
        <div className="space-y-1 text-sm text-muted-foreground">
          {answer.external_dependencies.map((statute) => (
            <p key={statute}>{dependencyNote(statute)}</p>
          ))}
        </div>
      )}

      {answer.notes.length > 0 && (
        <div className="space-y-2 rounded-xl border bg-muted/40 p-4 text-sm">
          <h2 className="font-semibold">Note</h2>
          {answer.notes.map((note) => (
            <p key={note} className="leading-6 text-muted-foreground">{note}</p>
          ))}
        </div>
      )}

      {answer.citations.length > 0 && (
        <div className="space-y-2">
          <h2 id="sources-heading" className="text-sm font-semibold">Sources</h2>
          <ol aria-labelledby="sources-heading" className="space-y-2">
            {answer.citations.map((citation) => (
              <li key={citation.chunk_id}>
                <button
                  type="button"
                  aria-pressed={citation.number === selected}
                  onClick={() => onSelect(citation.number)}
                  className="flex w-full gap-3 rounded-xl border p-3 text-left text-sm transition-colors hover:bg-muted/60 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50 aria-pressed:border-foreground/40 aria-pressed:bg-muted/60"
                >
                  <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-muted text-xs font-semibold">
                    {citation.number}
                  </span>
                  <span className="min-w-0 flex-1">
                    {/* Label and heading straight from citation fields (core contribution 1). */}
                    <span className="font-medium">{citation.citation}</span>
                    {citation.doc_type === 'award' ? (
                      // An award's own headings ("THE COURT'S FINDINGS ...") say little; the case name says which case.
                      citation.case_name && <span className="text-muted-foreground"> {citation.case_name}</span>
                    ) : (
                      citation.section_title && <span className="text-muted-foreground"> {citation.section_title}</span>
                    )}
                    {citation.doc_type === 'award' && (
                      <Badge variant="secondary" className="ml-2 align-middle">Industrial Court award</Badge>
                    )}
                    {STATUS_LABELS[citation.status] && (
                      <Badge variant="outline" className="ml-2 align-middle">{STATUS_LABELS[citation.status]}</Badge>
                    )}
                  </span>
                </button>
              </li>
            ))}
          </ol>
        </div>
      )}
    </section>
  )
}

type AnswerTextProps = {
  text: string
  citations: Map<number, Citation>
  selected: number | null
  onSelect: (number: number) => void
}

// Statement text with its paired ** runs shown as strong text.
function rich(text: string) {
  return boldSegments(text).map((s, i) => (s.bold ? <strong key={i} className="font-semibold">{s.text}</strong> : s.text))
}

// Headings, lists, tables and paragraphs from the answer. Each sentence (or table cell) keeps the
// markers that close it; the sentence of the selected citation is highlighted.
function AnswerText({ text, citations, selected, onSelect }: AnswerTextProps) {
  const blocks = parseAnswer(text, new Set(citations.keys()))
  const inline = (statements: Statement[]) =>
    statements.map((s, i) => (
      <Fragment key={i}>
        {selected !== null && s.markers.includes(selected) ? (
          <mark className="rounded-sm bg-amber-200/70 text-foreground dark:bg-amber-400/25">{rich(s.text)}</mark>
        ) : (
          rich(s.text)
        )}
        {s.markers.map((n) => (
          <Chip key={n} citation={citations.get(n)!} active={n === selected} onSelect={onSelect} />
        ))}
      </Fragment>
    ))

  return (
    <div className="space-y-3 text-[15px] leading-7">
      {blocks.map((block, i) => {
        if (block.type === 'heading') {
          return <h3 key={i} className="pt-2 text-base font-semibold">{inline(block.inline)}</h3>
        }
        if (block.type === 'list') {
          const List = block.ordered ? 'ol' : 'ul'
          return (
            <List key={i} className={`space-y-1.5 pl-5 ${block.ordered ? 'list-decimal' : 'list-disc'} marker:text-muted-foreground`}>
              {block.items.map((item, j) => <li key={j} className="pl-1">{inline(item)}</li>)}
            </List>
          )
        }
        if (block.type === 'table') {
          return (
            <div key={i} className="overflow-x-auto rounded-xl border">
              <table className="w-full border-collapse text-sm leading-6">
                <thead className="bg-muted/40">
                  <tr>
                    {block.header.map((cell, j) => (
                      <th key={j} scope="col" className="border-b px-3 py-2 text-left font-semibold">{inline(cell)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {block.rows.map((row, j) => (
                    <tr key={j} className="border-b last:border-b-0">
                      {row.map((cell, k) => <td key={k} className="px-3 py-2 align-top">{inline(cell)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        }
        return <p key={i}>{inline(block.inline)}</p>
      })}
    </div>
  )
}

// A numbered chip after the punctuation it follows. The number shows; hover and screen
// readers get the section reference too.
function Chip({ citation, active, onSelect }: { citation: Citation; active: boolean; onSelect: (n: number) => void }) {
  const label = chipLabel(citation)
  return (
    <button
      type="button"
      title={label}
      aria-label={`Source ${citation.number}: ${label}`}
      aria-pressed={active}
      onClick={() => onSelect(citation.number)}
      className="ml-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded-full bg-muted px-1.5 align-text-top text-[11px] font-semibold text-muted-foreground transition-colors hover:bg-foreground hover:text-background focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50 aria-pressed:bg-foreground aria-pressed:text-background"
    >
      {citation.number}
    </button>
  )
}

// Abstention and refusal are information, not errors: neutral colours and an info icon.
function Notice({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div role="status" className="flex gap-3 rounded-xl border bg-muted/40 p-4 text-sm leading-6">
      <Info className="mt-1 size-4 shrink-0 text-muted-foreground" aria-hidden />
      <div className="space-y-1">
        <h2 className="font-semibold">{title}</h2>
        {children}
      </div>
    </div>
  )
}
