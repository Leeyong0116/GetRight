import { Button } from '@/components/ui/button'

type QuestionChipsProps = {
  label: string // what the row is, for screen readers and as its heading
  questions: string[]
  onPick: (question: string) => void
  grid?: boolean // 2x2 cards (the quick questions on the empty page) instead of a wrapped row
}

// A row of questions the user can pick. A pick only fills the question box, so the user can read or
// edit it before sending. Used for the answer's suggested follow-up questions (prompt m4-v5) and the
// quick questions on the empty page (plan 2026-12-08).
export function QuestionChips({ label, questions, onPick, grid = false }: QuestionChipsProps) {
  if (questions.length === 0) return null
  return (
    <div className="space-y-2">
      <h2 className="text-sm font-semibold">{label}</h2>
      <ul aria-label={label} className={grid ? 'grid grid-cols-1 gap-3 sm:grid-cols-2' : 'flex flex-wrap gap-2'}>
        {questions.map((question) => (
          <li key={question}>
            <Button variant="outline" size="sm"
                    className={grid ? 'h-full w-full justify-start whitespace-normal rounded-xl p-4 text-left'
                      : 'h-auto whitespace-normal py-1.5 text-left'}
                    onClick={() => onPick(question)}>
              {question}
            </Button>
          </li>
        ))}
      </ul>
    </div>
  )
}
