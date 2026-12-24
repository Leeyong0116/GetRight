import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { answered } from '@/test/fixtures'
import { answerAsText } from '@/lib/answerExport'
import { CopyButton } from './CopyButton'

const asked = { query: 'Annual leave?', region: 'sabah' as const, createdAt: '2026-12-16T04:00:00.000Z', answer: answered }

test('Copy puts the answer with its sources on the clipboard and says so', async () => {
  const user = userEvent.setup() // gives jsdom a clipboard
  render(<CopyButton {...asked} />)
  await user.click(screen.getByRole('button', { name: 'Copy' }))
  expect(await screen.findByRole('button', { name: 'Copied' })).toBeInTheDocument()
  expect(await navigator.clipboard.readText()).toBe(answerAsText(asked))
})

test('a blocked clipboard is reported, not hidden', async () => {
  const user = userEvent.setup()
  vi.spyOn(navigator.clipboard, 'writeText').mockRejectedValue(new Error('blocked'))
  render(<CopyButton {...asked} />)
  await user.click(screen.getByRole('button', { name: 'Copy' }))
  expect(await screen.findByRole('button', { name: 'Could not copy' })).toBeInTheDocument()
})
