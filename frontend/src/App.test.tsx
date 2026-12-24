import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http } from 'msw'
import type { GeneratedAnswer } from '@/api/types'
import { abstained, answered, insufficient, sarawakMaternity } from '@/test/fixtures'
import { server, serveProvisions, streamReply } from '@/test/server'
import App from './App'

async function pickRegion(name: string) {
  await userEvent.click(screen.getByRole('combobox', { name: 'Where do you work?' }))
  await userEvent.click(await screen.findByRole('option', { name }))
}

function questionBox() {
  return screen.getByRole('textbox', { name: 'Your question' })
}

function history() {
  return screen.getByRole('navigation', { name: 'Question history' })
}

// Replies with the given answers in turn and counts the requests.
function serveAnswers(...answers: GeneratedAnswer[]) {
  const sent: unknown[] = []
  server.use(
    http.post('/api/ask/stream', async ({ request }) => {
      sent.push(await request.json())
      return streamReply(answers[Math.min(sent.length, answers.length) - 1])
    }),
  )
  return sent
}

async function ask(text: string, region = 'Sabah') {
  await userEvent.type(questionBox(), text)
  if (screen.getByRole('combobox', { name: 'Where do you work?' }).textContent?.includes('Where do you work?')) {
    await pickRegion(region)
  }
  await userEvent.click(screen.getByRole('button', { name: 'Send' }))
}

test('shows the app name, the empty state and the disclaimer', () => {
  render(<App />)
  expect(screen.getByRole('heading', { name: 'GetRight' })).toBeInTheDocument()
  expect(screen.getByRole('heading', { name: /What would you like to know/ })).toBeInTheDocument()
  expect(screen.getByText(/legal information, not legal advice/)).toBeInTheDocument()
})

test('the empty state offers 4 quick questions; a pick fills the question box and sends nothing', async () => {
  const sent = serveAnswers(answered)
  render(<App />)
  const quick = within(screen.getByRole('list', { name: 'Quick questions' })).getAllByRole('button')
  expect(quick).toHaveLength(4)

  await userEvent.click(screen.getByRole('button', { name: 'What is the current minimum wage?' }))
  expect(questionBox()).toHaveValue('What is the current minimum wage?')
  expect(sent).toHaveLength(0)
})

test('the quick questions are gone once a conversation is open', async () => {
  serveAnswers(answered)
  render(<App />)
  await ask('How many days of annual leave?')
  expect(screen.queryByRole('list', { name: 'Quick questions' })).not.toBeInTheDocument()
})

test('Send stays off until there is a question and a region', async () => {
  render(<App />)
  const send = screen.getByRole('button', { name: 'Send' })
  expect(send).toBeDisabled()

  await userEvent.type(questionBox(), 'How many days of annual leave?')
  expect(send).toBeDisabled()

  await pickRegion('Sabah')
  expect(send).toBeEnabled()
})

test('sends the question with the region, shows the answer and adds it to the history', async () => {
  const sent = serveAnswers(answered)
  render(<App />)

  await ask('Annual leave?', 'Peninsular Malaysia and Labuan')

  expect(await screen.findByRole('list', { name: 'Sources' })).toBeInTheDocument()
  expect(sent).toEqual([{ query: 'Annual leave?', region: 'peninsular' }])
  expect(within(history()).getByRole('button', { name: /Annual leave\?/ })).toBeInTheDocument()
  expect(questionBox()).toHaveValue('')
})

test('Enter sends, Shift+Enter starts a new line', async () => {
  const sent = serveAnswers(answered)
  render(<App />)
  await pickRegion('Sarawak')

  await userEvent.type(questionBox(), 'Line one{Shift>}{Enter}{/Shift}line two')
  expect(questionBox()).toHaveValue('Line one\nline two')
  expect(sent).toHaveLength(0)

  await userEvent.type(questionBox(), '{Enter}')
  await screen.findByRole('list', { name: 'Sources' })
  expect(sent).toEqual([{ query: 'Line one\nline two', region: 'sarawak' }])
})

test('a double click sends one request', async () => {
  const sent = serveAnswers(answered)
  render(<App />)

  await userEvent.type(questionBox(), 'Annual leave?')
  await pickRegion('Sarawak')
  await userEvent.dblClick(screen.getByRole('button', { name: 'Send' }))

  await screen.findByRole('list', { name: 'Sources' })
  expect(sent).toHaveLength(1)
})

test('an API error shows its message, and Retry answers the same history entry', async () => {
  let requests = 0
  server.use(
    http.post('/api/ask/stream', () => {
      requests += 1
      return requests === 1
        ? streamReply({ code: 'generator_unavailable', message: 'The answer service is temporarily unavailable.' },
                      ['understanding', 'retrieving', 'generating'], 'error')
        : streamReply(answered)
    }),
  )
  render(<App />)

  await ask('Annual leave?')
  expect(await screen.findByRole('alert')).toHaveTextContent('temporarily unavailable')
  await userEvent.click(screen.getByRole('button', { name: 'Retry' }))

  expect(await screen.findByRole('list', { name: 'Sources' })).toBeInTheDocument()
  expect(requests).toBe(2)
  expect(within(history()).getAllByRole('button', { name: /Annual leave\?/ })).toHaveLength(1)
})

test('a second question in an open conversation is a follow-up sent with the earlier turn', async () => {
  const sent = serveAnswers(answered, abstained)
  render(<App />)

  await ask('Annual leave?')
  await screen.findByRole('list', { name: 'Sources' })
  await ask('EPF withdrawal?')
  expect(await screen.findByText('No matching provision found')).toBeInTheDocument()
  expect(screen.getByText('Annual leave?', { selector: 'p' })).toBeInTheDocument() // same conversation
  expect(sent[1]).toEqual({ query: 'EPF withdrawal?', region: 'sabah', history: [{
    question: 'Annual leave?', answer: answered.answer!.slice(0, 1000),
    citations: answered.citations.map((c) => `[${c.number}] ${c.citation}`) }] })
  expect(within(history()).getAllByRole('listitem')).toHaveLength(1) // one entry per conversation
})

test('New conversation starts fresh: the next question is sent without history', async () => {
  const sent = serveAnswers(answered, answered)
  render(<App />)
  await ask('Annual leave?')
  await screen.findByRole('list', { name: 'Sources' })

  await userEvent.click(screen.getByRole('button', { name: 'New conversation' }))
  await ask('Sick leave?')
  await screen.findByRole('list', { name: 'Sources' })
  expect(sent[1]).toEqual({ query: 'Sick leave?', region: 'sabah' })
  expect(within(history()).getAllByRole('listitem')).toHaveLength(2) // one entry per conversation
})

test('choosing another region starts a new conversation', async () => {
  const sent = serveAnswers(answered, answered)
  render(<App />)
  await ask('Annual leave?')
  await screen.findByRole('list', { name: 'Sources' })

  await pickRegion('Sarawak')
  expect(screen.getByRole('heading', { name: /What would you like to know/ })).toBeInTheDocument()
  await ask('Annual leave?')
  await screen.findByRole('list', { name: 'Sources' })
  expect(sent[1]).toEqual({ query: 'Annual leave?', region: 'sarawak' })
})

test('a follow-up naming another territory is not sent; the user is told to start a new conversation', async () => {
  const sent = serveAnswers(answered)
  render(<App />)
  await ask('Annual leave?', 'Peninsular Malaysia and Labuan')
  await screen.findByRole('list', { name: 'Sources' })

  await ask('What about in Sabah?')
  expect(screen.getByRole('status')).toHaveTextContent('This conversation is about Peninsular Malaysia and Labuan')
  expect(screen.getByRole('status')).toHaveTextContent('choose Sabah as the region')
  expect(sent).toHaveLength(1)
  expect(questionBox()).toHaveValue('What about in Sabah?')
})

test('a rewritten follow-up shows what was searched; an unclear one asks for the full question', async () => {
  const rewritten: GeneratedAnswer = { ...answered, query: 'What if 6 years?', interpreted_as: 'How many days of annual leave after 6 years?' }
  const unclear: GeneratedAnswer = { ...abstained, query: 'The second one?',
    abstention: { ...abstained.abstention!, reason: 'unclear_follow_up', message: 'Please ask it again as a complete question.' } }
  serveAnswers(answered, rewritten, unclear)
  render(<App />)
  await ask('Annual leave?')
  await screen.findByRole('list', { name: 'Sources' })

  await ask('What if 6 years?')
  expect(await screen.findByText('Interpreted as: How many days of annual leave after 6 years?')).toBeInTheDocument()
  await ask('The second one?')
  expect(await screen.findByText('Please ask the full question')).toBeInTheDocument()
})

test('works where scrollTo returns a Promise (recent Chrome and Edge)', async () => {
  const original = Element.prototype.scrollTo
  Element.prototype.scrollTo = () => Promise.resolve() as unknown as void
  try {
    serveAnswers(answered)
    render(<App />)
    await ask('Annual leave?')
    expect(await screen.findByRole('list', { name: 'Sources' })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'New conversation' }))
    expect(screen.getByRole('heading', { name: /What would you like to know/ })).toBeInTheDocument()
  } finally {
    Element.prototype.scrollTo = original
  }
})

test('New conversation clears the page; history and region survive a reload', async () => {
  serveAnswers(answered)
  const { unmount } = render(<App />)
  await ask('Annual leave?')
  await screen.findByRole('list', { name: 'Sources' })

  await userEvent.click(screen.getByRole('button', { name: 'New conversation' }))
  expect(screen.getByRole('heading', { name: /What would you like to know/ })).toBeInTheDocument()

  unmount()
  render(<App />)
  expect(within(history()).getByRole('button', { name: /Annual leave\?/ })).toBeInTheDocument()
  expect(screen.getByRole('combobox', { name: 'Where do you work?' })).toHaveTextContent('Sabah')
})

test('the theme button switches between light and dark and remembers the choice', async () => {
  render(<App />)
  const root = document.documentElement
  expect(root).not.toHaveClass('dark') // the test browser reports a light system setting

  await userEvent.click(screen.getByRole('button', { name: 'Switch to dark mode' }))
  expect(root).toHaveClass('dark')
  expect(localStorage.getItem('getright.theme.v1')).toBe('dark')

  await userEvent.click(screen.getByRole('button', { name: 'Switch to light mode' }))
  expect(root).not.toHaveClass('dark')
  expect(localStorage.getItem('getright.theme.v1')).toBe('light')
})


function screenWidth(wide: boolean) {
  const original = window.matchMedia
  window.matchMedia = ((query: string) => ({ ...original(query), matches: wide && query.includes('min-width: 1024px') })) as typeof window.matchMedia
  return () => { window.matchMedia = original }
}

test('on a wide screen a chip opens the source beside the answer, which stays readable', async () => {
  const restore = screenWidth(true)
  try {
    serveAnswers(answered)
    serveProvisions()
    render(<App />)
    await ask('Annual leave?')
    await userEvent.click((await screen.findAllByRole('button', { name: /^Source 1:/ }))[0])

    const aside = screen.getByRole('complementary', { name: 'Source' })
    expect(await within(aside).findByText(/eight days for every twelve months/)).toBeInTheDocument()
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Answer' })).toBeVisible()
    expect(screen.getAllByText(/./, { selector: 'mark' }).length).toBeGreaterThan(0)

    await userEvent.click(within(aside).getByRole('button', { name: 'Next source' }))
    expect(await within(aside).findByText('Source 2 of 5')).toBeInTheDocument()
    await userEvent.click(within(aside).getByRole('button', { name: 'Close source' }))
    expect(screen.queryByRole('complementary', { name: 'Source' })).not.toBeInTheDocument()
  } finally {
    restore()
  }
})

test('on a narrow screen a chip opens the source as a full-width sheet', async () => {
  serveAnswers(answered)
  serveProvisions()
  render(<App />)
  await ask('Annual leave?')
  await userEvent.click((await screen.findAllByRole('button', { name: /^Source 1:/ }))[0])
  expect(await screen.findByRole('dialog', { name: 'Employment Act 1955, s. 60E(1)' })).toBeInTheDocument()
})

test('picking a suggested follow-up fills the question box without sending it', async () => {
  const sent = serveAnswers({ ...answered, follow_up_questions: ['What can I do about unpaid wages?'] })
  render(<App />)
  await ask('My boss fired me without notice.')
  await userEvent.click(await screen.findByRole('button', { name: 'What can I do about unpaid wages?' }))
  expect(questionBox()).toHaveValue('What can I do about unpaid wages?')
  expect(sent).toHaveLength(1)
})

// Compare territories (plan 2026-12-16). Answers by region; a region in `failing` fails once.
type Sent = { query: string; region: string; history?: unknown[] }
function serveByRegion(answers: Partial<Record<string, GeneratedAnswer>>, failing: string[] = []) {
  const sent: Sent[] = []
  server.use(
    http.post('/api/ask/stream', async ({ request }) => {
      const body = await request.json() as Sent
      sent.push(body)
      if (failing.includes(body.region)) {
        failing.splice(failing.indexOf(body.region), 1)
        return streamReply({ code: 'generator_unavailable', message: 'Temporarily unavailable.' }, ['understanding'], 'error')
      }
      return streamReply(answers[body.region] ?? answered)
    }),
  )
  return sent
}
const column = (name: string) => screen.getByRole('region', { name })

test('Compare asks the other 2 territories, shows 3 answers, and asks nothing when opened again', async () => {
  const sent = serveByRegion({ sarawak: sarawakMaternity, peninsular: insufficient })
  render(<App />)
  await ask('Maternity leave?', 'Sabah')
  await userEvent.click(await screen.findByRole('button', { name: 'Compare territories' }))

  expect(await within(column('Sarawak')).findByRole('list', { name: 'Sources' })).toBeInTheDocument()
  expect(within(column('Sabah')).getByRole('list', { name: 'Sources' })).toBeInTheDocument()
  expect(await within(column('Peninsular Malaysia and Labuan')).findByText('No answer from the statutes held')).toBeInTheDocument()
  expect(sent.slice(1)).toEqual([
    { query: 'Maternity leave?', region: 'peninsular' }, { query: 'Maternity leave?', region: 'sarawak' }])

  await userEvent.click(screen.getByRole('button', { name: 'Back to the conversation' }))
  await userEvent.click(screen.getByRole('button', { name: 'Compare territories' }))
  expect(within(column('Sarawak')).getByRole('list', { name: 'Sources' })).toBeInTheDocument()
  expect(sent).toHaveLength(3)
})

test('one territory failing keeps the other answer and can be retried', async () => {
  const sent = serveByRegion({}, ['sarawak'])
  render(<App />)
  await ask('Annual leave?', 'Sabah')
  await userEvent.click(await screen.findByRole('button', { name: 'Compare territories' }))

  expect(await within(column('Sarawak')).findByRole('alert')).toHaveTextContent('Temporarily unavailable.')
  expect(await within(column('Peninsular Malaysia and Labuan')).findByRole('list', { name: 'Sources' })).toBeInTheDocument()
  await userEvent.click(within(column('Sarawak')).getByRole('button', { name: 'Retry' }))
  expect(await within(column('Sarawak')).findByRole('list', { name: 'Sources' })).toBeInTheDocument()
  expect(sent).toHaveLength(4)
})

test('a source in a comparison column opens that territory\'s source', async () => {
  serveByRegion({ sarawak: sarawakMaternity })
  serveProvisions()
  render(<App />)
  await ask('Maternity leave?', 'Sabah')
  await userEvent.click(await screen.findByRole('button', { name: 'Compare territories' }))
  const sources = await within(column('Sarawak')).findByRole('list', { name: 'Sources' })
  await userEvent.click(within(sources).getAllByRole('button')[0])
  expect(await screen.findByRole('dialog', { name: sarawakMaternity.citations[0].citation })).toBeInTheDocument()
})

test('a follow-up sent from the comparison returns to the conversation and carries only its own answer', async () => {
  const sent = serveByRegion({ sarawak: sarawakMaternity })
  render(<App />)
  await ask('Maternity leave?', 'Sabah')
  await userEvent.click(await screen.findByRole('button', { name: 'Compare territories' }))
  await within(column('Sarawak')).findByRole('list', { name: 'Sources' })

  await ask('What about pay?')
  expect(screen.queryByRole('button', { name: 'Back to the conversation' })).not.toBeInTheDocument()
  await waitFor(() => expect(sent).toHaveLength(4))
  expect(sent[3].region).toBe('sabah')
  expect(sent[3].history).toHaveLength(1)
  expect(JSON.stringify(sent[3].history)).not.toContain('Sarawak')
})

test('a rewritten question is compared as it was searched', async () => {
  const sent = serveByRegion({ sabah: { ...answered, interpreted_as: 'How many days of annual leave?' } })
  render(<App />)
  await ask('AL?', 'Sabah')
  await userEvent.click(await screen.findByRole('button', { name: 'Compare territories' }))
  await waitFor(() => expect(sent).toHaveLength(3))
  expect(sent[1].query).toBe('How many days of annual leave?')
})

test('Compare is not offered when the question names a territory or was declined', async () => {
  serveAnswers(answered, abstained)
  render(<App />)
  await ask('Annual leave in Sabah?', 'Sabah')
  await screen.findByRole('list', { name: 'Sources' })
  await ask('EPF withdrawal?')
  await screen.findByText('No matching provision found')
  expect(screen.queryByRole('button', { name: 'Compare territories' })).not.toBeInTheDocument()
})

test('history is grouped by day; rename and delete work and survive a reload', async () => {
  serveAnswers(answered, answered)
  const { unmount } = render(<App />)
  await ask('Annual leave?')
  await screen.findByRole('list', { name: 'Sources' })
  await userEvent.click(screen.getByRole('button', { name: 'New conversation' }))
  await ask('Sick leave?')
  await screen.findByRole('list', { name: 'Sources' })
  expect(within(history()).getByRole('list', { name: 'Today' })).toBeInTheDocument()

  const entry = (name: RegExp) => within(history()).getByRole('button', { name }).closest('li')!
  await userEvent.click(within(entry(/Annual leave\?/)).getByRole('button', { name: 'Rename conversation' }))
  await userEvent.type(within(history()).getByRole('textbox', { name: 'Conversation name' }), '{Control>}a{/Control}Leave case{Enter}')
  expect(within(history()).getByRole('button', { name: 'Leave case' })).toBeInTheDocument()

  // Escape keeps the old name.
  await userEvent.click(within(entry(/Leave case/)).getByRole('button', { name: 'Rename conversation' }))
  await userEvent.type(within(history()).getByRole('textbox', { name: 'Conversation name' }), 'xyz{Escape}')
  expect(within(history()).getByRole('button', { name: 'Leave case' })).toBeInTheDocument()

  // Delete asks first; the open conversation is closed when it is deleted.
  const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true)
  await userEvent.click(within(entry(/Sick leave\?/)).getByRole('button', { name: 'Delete conversation' }))
  expect(within(history()).getAllByRole('listitem')).toHaveLength(2)
  await userEvent.click(within(entry(/Sick leave\?/)).getByRole('button', { name: 'Delete conversation' }))
  expect(confirm).toHaveBeenLastCalledWith('Delete "Sick leave?"? This cannot be undone.')
  expect(within(history()).getAllByRole('listitem')).toHaveLength(1)
  expect(screen.queryByText('Sick leave?', { selector: 'p' })).not.toBeInTheDocument()

  unmount()
  render(<App />)
  expect(within(history()).getAllByRole('listitem')).toHaveLength(1)
  expect(within(history()).getByRole('button', { name: 'Leave case' })).toBeInTheDocument()
})
