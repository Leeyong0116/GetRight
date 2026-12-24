import type { Stage } from '@/api/client'
import type { GeneratedAnswer } from '@/api/types'
import { AnswerView } from '@/components/AnswerView'
import { PipelineSteps } from '@/components/PipelineSteps'
import { Button } from '@/components/ui/button'

type AnswerSlotProps = {
  answer?: GeneratedAnswer
  error?: string
  pending: boolean
  stage: Stage | null
  onRetry: () => void
  selected: number | null
  onSelect: (number: number) => void
  onAsk?: (question: string) => void
}

// Where one answer goes: its steps while it is made, then the answer, or an error with Retry.
// Used by a conversation turn and by each column of the comparison.
export function AnswerSlot({ answer, error, pending, stage, onRetry, selected, onSelect, onAsk }: AnswerSlotProps) {
  const interrupted = !pending && !answer && !error // the page closed before the answer came

  return (
    <>
      <div aria-live="polite">
        {pending && (
          <PipelineSteps stage={stage} />
        )}
      </div>

      {error && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-destructive/30 bg-destructive/10 p-4">
          <p role="alert" className="text-sm text-destructive">{error}</p>
          <Button variant="outline" size="sm" onClick={onRetry}>Retry</Button>
        </div>
      )}

      {interrupted && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border bg-muted/40 p-4 text-sm">
          <p>This question did not get an answer: the page was closed or reloaded before it finished.</p>
          <Button variant="outline" size="sm" onClick={onRetry}>Ask again</Button>
        </div>
      )}

      {answer && <AnswerView answer={answer} selected={selected} onSelect={onSelect} onAsk={onAsk} />}
    </>
  )
}
