import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import type { GeneratedAnswer } from '@/api/types'
import { abstained, answered, awardAnswer, dismissal, insufficient, sarawakMaternity } from '@/test/fixtures'
import { AnswerView } from './AnswerView'

const structured: GeneratedAnswer = {
  ...answered,
  answer: 'You get 8, 12 or 16 days a year [1].\n\n## By length of service\n- Under two years: eight days [1].\n- After a break, unpaid leave over 30 days is not counted [5].',
  limits: 'The sources cannot tell you your own length of service.',
}

function view(answer: GeneratedAnswer, selected: number | null = null) {
  const onSelect = vi.fn()
  render(<AnswerView answer={answer} selected={selected} onSelect={onSelect} />)
  return onSelect
}

test('headings and bullet lists are rendered as such', () => {
  view(structured)
  expect(screen.getByRole('heading', { level: 3, name: 'By length of service' })).toBeInTheDocument()
  const list = screen.getByRole('list', { name: '' })
  expect(within(list).getAllByRole('listitem')).toHaveLength(2)
})

const tabled: GeneratedAnswer = {
  ...answered,
  answer: 'You get **8 to 16 days** a year [1].\n\n| Length of service | Paid annual leave |\n|---|---|\n| Less than 2 years | **8 days** [1] |\n| 5 years or more | 16 days [5] |',
}

test('bold is shown as strong text and a table as a table, with chips in its cells', async () => {
  const onSelect = view(tabled)
  expect(screen.getByText('8 to 16 days').tagName).toBe('STRONG')
  const table = screen.getByRole('table')
  expect(within(table).getAllByRole('columnheader').map((c) => c.textContent)).toEqual(['Length of service', 'Paid annual leave'])
  expect(within(table).getAllByRole('row')).toHaveLength(3)
  expect(within(table).getByText('8 days').tagName).toBe('STRONG')
  await userEvent.click(within(table).getByRole('button', { name: /^Source 5:/ }))
  expect(onSelect).toHaveBeenLastCalledWith(5)
})

test('the selected citation highlights its table cell', () => {
  view(tabled, 5)
  expect(within(screen.getByRole('table')).getByText('16 days').closest('mark')).not.toBeNull()
})

test('a chip names the section for hover and screen readers, and sits after the full stop', () => {
  view(structured)
  const chip = screen.getAllByRole('button', { name: 'Source 1: s. 60E(1), Employment Act 1955' })[0]
  expect(chip).toHaveAttribute('title', 's. 60E(1), Employment Act 1955')
  expect(chip.parentElement).toHaveTextContent(/^You get 8, 12 or 16 days a year\.1$/)
})

test('clicking a chip or a source card selects that citation', async () => {
  const onSelect = view(structured)
  await userEvent.click(screen.getAllByRole('button', { name: /^Source 5:/ })[0])
  expect(onSelect).toHaveBeenLastCalledWith(5)
  const sources = screen.getByRole('list', { name: 'Sources' })
  await userEvent.click(within(sources).getByRole('button', { name: /s\. 60E\(1\)/ }))
  expect(onSelect).toHaveBeenLastCalledWith(1)
})

test('the selected citation highlights its sentence and its source card', () => {
  view(structured, 5)
  const marked = screen.getAllByText(/unpaid leave over 30 days/, { selector: 'mark' })
  expect(marked).toHaveLength(1)
  expect(screen.queryByText(/eight days/, { selector: 'mark' })).not.toBeInTheDocument()
  const card = within(screen.getByRole('list', { name: 'Sources' })).getByRole('button', { name: /s\. 60E\(3B\)/ })
  expect(card).toHaveAttribute('aria-pressed', 'true')
})

test('the limits are a callout under the answer, not part of its text', () => {
  view(structured)
  const callout = screen.getByRole('note', { name: 'About your situation' })
  expect(callout).toHaveTextContent('The sources cannot tell you your own length of service.')
  expect(screen.getByRole('region', { name: 'Answer' })).toHaveTextContent(/16 days a year/)
})

test('source cards show no jurisdiction line', () => {
  view(structured)
  const sources = screen.getByRole('list', { name: 'Sources' })
  expect(within(sources).queryByText('Peninsular Malaysia and Labuan')).not.toBeInTheDocument()
})

test('a marker with no matching citation stays plain text', () => {
  view({ ...answered, answer: 'Eight days [1]. Something else [9].' })
  expect(screen.queryByRole('button', { name: /Source 9/ })).not.toBeInTheDocument()
  expect(screen.getByRole('region', { name: 'Answer' })).toHaveTextContent('Something else [9].')
})

test('a gate abstention says no matching provision was found, with the statutes held in a collapsible list', () => {
  view(abstained)
  const notice = screen.getByRole('status')
  expect(notice).toHaveTextContent('No matching provision found')
  expect(notice).not.toHaveTextContent('Outside what GetRight covers')
  expect(notice).toHaveTextContent('Department of Labour')
  const list = notice.querySelector('details')!
  expect(list).not.toHaveAttribute('open') // collapsed until the user opens it
  expect(within(list).getByText('Statutes GetRight holds')).toBeInTheDocument()
  expect(list).toHaveTextContent('Industrial Relations Act 1967 (Act 177), Malaysia')
  expect(screen.queryByRole('list', { name: 'Sources' })).not.toBeInTheDocument()
})

test('a question with two meanings asks which one, as question buttons that fill the box', async () => {
  const onAsk = vi.fn()
  const options = ['Can my employer make deductions from my wages?', 'Can my employer reduce my wages?']
  render(<AnswerView answer={{ ...abstained, follow_up_questions: options,
    abstention: { ...abstained.abstention!, reason: 'clarify', message: 'Your question could mean more than one thing. Which do you mean?' } }}
    selected={null} onSelect={() => {}} onAsk={onAsk} />)
  const choices = screen.getByRole('list', { name: 'Choose one' })
  await userEvent.click(within(choices).getByRole('button', { name: options[1] }))
  expect(onAsk).toHaveBeenCalledWith(options[1])
  expect(screen.getByRole('status').querySelector('details')).toBeNull() // no statute list for a clarification
})

test('a model refusal (insufficient context) is a notice, not an empty answer', () => {
  view(insufficient)
  expect(screen.getByRole('status')).toHaveTextContent('do not answer this question')
})

test('notes, external dependencies and non-current sources are shown', () => {
  view({
    ...sarawakMaternity,
    external_dependencies: ["Workmen's Compensation Act 1952 [Act 273]"],
    citations: [{ ...sarawakMaternity.citations[0], status: 'superseded' }],
  })
  expect(screen.getByText(/substituted "worker" with "employee"/)).toBeInTheDocument()
  expect(screen.getByText(/Workmen's Compensation Act 1952 \[Act 273\], which GetRight does not hold/)).toBeInTheDocument()
  expect(within(screen.getByRole('list', { name: 'Sources' })).getByText('Amended later')).toBeInTheDocument()
})


test('a real m4-v3 answer renders as headings, lists and a limits callout', () => {
  view(dismissal)
  const answer = screen.getByRole('region', { name: 'Answer' })
  expect(within(answer).getAllByRole('heading', { level: 3 })).toHaveLength(2)
  expect(answer.querySelectorAll('ul > li')).toHaveLength(5) // bullets only; the Sources list is an ol
  expect(answer).not.toHaveTextContent('LIMITS')
  expect(answer.textContent).not.toMatch(/\s\./) // no gap before a full stop
  expect(screen.getByRole('note', { name: 'About your situation' })).toHaveTextContent('due inquiry was held')
})

// A5: Industrial Court awards (real m4-v4 answer, 2026-11-24)

test('an award source card has the award label, an award badge and the case name', () => {
  view(awardAnswer)
  const sources = screen.getByRole('list', { name: 'Sources' })
  const card = within(sources).getByRole('button', { name: /Award No\. 1900 of 2025, para 32/ })
  expect(card).toHaveTextContent('Industrial Court award')
  expect(card).toHaveTextContent('Wong Chiew Lee v Waikiki Management Corporation')
  expect(card).not.toHaveTextContent('THE COURT')  // the award's own heading is not shown
})

test('statute source cards get no award badge', () => {
  view(awardAnswer)
  const card = within(screen.getByRole('list', { name: 'Sources' })).getByRole('button', { name: /s\. 14\(1\)/ })
  expect(card).not.toHaveTextContent('Industrial Court award')
  expect(card).toHaveTextContent('Termination of contract for special reasons')
})

test('an award chip says it is an Industrial Court award', () => {
  view(awardAnswer)
  const chip = screen.getAllByRole('button', { name: 'Source 2: Award No. 1900 of 2025, para 32, Industrial Court award' })[0]
  expect(chip).toHaveAttribute('title', 'Award No. 1900 of 2025, para 32, Industrial Court award')
})

test('suggested follow-up questions are buttons that hand the question to the question box', async () => {
  const onAsk = vi.fn()
  const withSuggestions: GeneratedAnswer = { ...answered, follow_up_questions: ['How much notice must my employer give?', 'What can I do about unpaid wages?'] }
  render(<AnswerView answer={withSuggestions} selected={null} onSelect={vi.fn()} onAsk={onAsk} />)
  const list = screen.getByRole('list', { name: 'You can also ask' })
  await userEvent.click(within(list).getByRole('button', { name: 'What can I do about unpaid wages?' }))
  expect(onAsk).toHaveBeenCalledWith('What can I do about unpaid wages?')
})

test('no suggestions, no row', () => {
  render(<AnswerView answer={{ ...answered, follow_up_questions: [] }} selected={null} onSelect={vi.fn()} onAsk={vi.fn()} />)
  expect(screen.queryByRole('list', { name: 'You can also ask' })).not.toBeInTheDocument()
})
