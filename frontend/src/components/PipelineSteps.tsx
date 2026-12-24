import { Check, LoaderCircle } from 'lucide-react'
import type { Stage } from '@/api/client'
import { cn } from '@/lib/utils'

const STEPS: [Stage, string][] = [
  ['understanding', 'Understanding your question'],
  ['retrieving', 'Searching the statutes'],
  ['generating', 'Writing the answer'],
]

// The pipeline step the server is on, from the stage stream (plan 2026-12-08). Steps the server
// skips (nothing searched after a clarification, no writing after a decline) are simply never
// reached: the answer replaces this list as soon as it arrives.
export function PipelineSteps({ stage }: { stage: Stage | null }) {
  const current = Math.max(0, STEPS.findIndex(([s]) => s === stage))
  return (
    <ol className="space-y-1.5 text-sm">
      {STEPS.map(([key, label], i) => {
        const state = i < current ? 'done' : i === current ? 'current' : 'waiting'
        return (
          <li key={key} data-state={state} aria-current={state === 'current' ? 'step' : undefined}
              className={cn('flex items-center gap-2',
                state === 'current' ? 'text-foreground' : 'text-muted-foreground',
                state === 'waiting' && 'opacity-50')}>
            {state === 'done'
              ? <Check className="size-3.5" aria-hidden />
              : state === 'current'
              ? <LoaderCircle className="size-3.5 animate-spin motion-reduce:animate-none" aria-hidden />
              : <span className="mx-[3px] size-2 rounded-full bg-current" aria-hidden />}
            {label}
          </li>
        )
      })}
    </ol>
  )
}
