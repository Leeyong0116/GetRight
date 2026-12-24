import { ArrowLeft } from 'lucide-react'
import type { Stage } from '@/api/client'
import type { Region } from '@/api/types'
import { AnswerSlot } from '@/components/AnswerSlot'
import { Button } from '@/components/ui/button'
import { REGIONS } from '@/lib/regions'
import { searchedQuestion, type Turn } from '@/state/history'

type CompareViewProps = {
  turn: Turn
  region: Region // the conversation's own region: its answer is the turn's
  stages: Partial<Record<Region, Stage | null>> // a region present here is still being answered
  selected: { region: Region; number: number } | null
  onSelect: (region: Region, number: number) => void
  onRetry: (region: Region) => void
  onBack: () => void
}

// One question answered for the 3 territories side by side (plan 2026-12-16). No summary of the
// differences: it would be a legal statement with no citation.
export function CompareView({ turn, region, stages, selected, onSelect, onRetry, onBack }: CompareViewProps) {
  return (
    <div className="space-y-6">
      <div className="space-y-3">
        <Button variant="ghost" size="sm" autoFocus onClick={onBack}><ArrowLeft aria-hidden />Back to the conversation</Button>
        <h2 className="whitespace-pre-wrap text-xl font-semibold tracking-tight">{searchedQuestion(turn)}</h2>
        <p className="text-sm leading-6 text-muted-foreground">
          Answered separately for each territory, only from the law that applies there.
        </p>
      </div>
      <div className="grid gap-4 xl:grid-cols-3">
        {REGIONS.map(({ value, label }) => {
          const result = value === region ? turn : turn.others?.[value]
          return (
            <section key={value} aria-label={label} className="min-w-0 space-y-4 rounded-xl border p-4">
              <h3 className="border-b pb-3 font-semibold">{label}</h3>
              {value !== region && result?.answer?.interpreted_as && (
                <p className="text-xs text-muted-foreground">Interpreted as: {result.answer.interpreted_as}</p>
              )}
              <AnswerSlot
                answer={result?.answer}
                error={result?.error}
                pending={value in stages}
                stage={stages[value] ?? null}
                onRetry={() => onRetry(value)}
                selected={selected?.region === value ? selected.number : null}
                onSelect={(number) => onSelect(value, number)}
              />
            </section>
          )
        })}
      </div>
    </div>
  )
}
