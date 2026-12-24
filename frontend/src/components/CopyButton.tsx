import { useState } from 'react'
import { Copy } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { answerAsText, type AskedAnswer } from '@/lib/answerExport'

const LABELS = { idle: 'Copy', copied: 'Copied', failed: 'Could not copy' }

// Copies one answer with its sources (plan 2026-12-16).
export function CopyButton(asked: AskedAnswer) {
  const [state, setState] = useState<keyof typeof LABELS>('idle')

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(answerAsText(asked))
      setState('copied')
    } catch {
      setState('failed') // blocked, or the page is not on https or localhost
    }
    setTimeout(() => setState('idle'), 2000)
  }

  return (
    <Button variant="outline" size="sm" onClick={handleCopy} aria-live="polite">
      <Copy aria-hidden />{LABELS[state]}
    </Button>
  )
}
