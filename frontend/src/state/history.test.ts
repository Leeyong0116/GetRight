import type { GeneratedAnswer } from '@/api/types'
import { answered } from '@/test/fixtures'
import {
  HISTORY_KEY, MAX_CONVERSATIONS, OLD_HISTORY_KEY, conversationName, dateGroup, groupByDate, historyFor,
  loadConversations, loadRegion, saveConversations, saveRegion, type Conversation, type Turn,
} from './history'

function turn(n: number, answer?: GeneratedAnswer): Turn {
  return { id: `t-${n}`, query: `question ${n}`, createdAt: '2026-11-30T10:00:00.000Z', ...(answer ? { answer } : {}) }
}

function conversation(n: number, turns: Turn[] = [turn(n)]): Conversation {
  return { id: `c-${n}`, region: 'sabah', createdAt: '2026-11-30T10:00:00.000Z', turns }
}

afterEach(() => vi.restoreAllMocks())

test('saves and loads conversations, answers kept exactly as received', () => {
  saveConversations([conversation(1, [turn(1, answered), turn(2)])])
  expect(loadConversations()).toEqual([conversation(1, [turn(1, answered), turn(2)])])
})

test('keeps at most 50 conversations, dropping the oldest (the end of the list)', () => {
  saveConversations(Array.from({ length: 60 }, (_, n) => conversation(n)))
  const loaded = loadConversations()
  expect(loaded).toHaveLength(MAX_CONVERSATIONS)
  expect(loaded[0].id).toBe('c-0')
  expect(loaded.at(-1)?.id).toBe('c-49')
})

test('one-question entries saved before follow-ups become one-turn conversations', () => {
  const old = { id: 'id-1', query: 'Annual leave?', region: 'sarawak', createdAt: '2026-11-11T10:00:00.000Z', answer: answered }
  localStorage.setItem(OLD_HISTORY_KEY, JSON.stringify([old, { id: 2, text: 'older format' }]))
  expect(loadConversations()).toEqual([{ id: 'id-1', region: 'sarawak', createdAt: old.createdAt,
    turns: [{ id: 'id-1', query: 'Annual leave?', createdAt: old.createdAt, answer: answered }] }])
})

test('the new format wins once it exists, and malformed conversations are dropped', () => {
  localStorage.setItem(OLD_HISTORY_KEY, JSON.stringify([{ id: 'old', query: 'q', region: 'sabah', createdAt: 'x' }]))
  localStorage.setItem(HISTORY_KEY, JSON.stringify([conversation(1), { ...conversation(2), region: 'mars' },
    { ...conversation(3), turns: [] }, null, { ...conversation(4), title: 7 }]))
  expect(loadConversations().map((c) => c.id)).toEqual(['c-1'])

  localStorage.setItem(HISTORY_KEY, '{not json')
  expect(loadConversations()).toEqual([])
})

test('works when storage throws (private window or blocked site data)', () => {
  vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => { throw new Error('blocked') })
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('blocked') })
  expect(() => saveConversations([conversation(1)])).not.toThrow()
  expect(loadConversations()).toEqual([])
  expect(() => saveRegion('sarawak')).not.toThrow()
  expect(loadRegion()).toBeNull()
})

test('when storage is full, keeps the newest conversations that fit', () => {
  const realSetItem = Storage.prototype.setItem
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(function (this: Storage, key: string, value: string) {
    if (value.length > 600) throw new DOMException('full', 'QuotaExceededError')
    realSetItem.call(this, key, value)
  })
  saveConversations(Array.from({ length: 10 }, (_, n) => conversation(n)))
  const loaded = loadConversations()
  expect(loaded.length).toBeGreaterThan(0)
  expect(loaded.length).toBeLessThan(10)
  expect(loaded[0].id).toBe('c-0')
})

test('remembers the region, and ignores an unknown value', () => {
  expect(loadRegion()).toBeNull()
  saveRegion('sarawak')
  expect(loadRegion()).toBe('sarawak')
  localStorage.setItem('getright.region.v1', 'mars')
  expect(loadRegion()).toBeNull()
})

describe('historyFor: what a follow-up sends', () => {
  const rewritten: GeneratedAnswer = { ...answered, interpreted_as: 'How many days of annual leave after 6 years?' }
  const long: GeneratedAnswer = { ...answered, answer: 'x'.repeat(1500) }

  test('the last two turns before the new one, oldest first, never the new one', () => {
    const c = conversation(1, [turn(1, answered), turn(2, answered), turn(3, answered), turn(4, rewritten), turn(5)])
    const sent = historyFor(c, 't-5')
    expect(sent.map((h) => h.question)).toEqual(['question 3', 'How many days of annual leave after 6 years?'])
  })

  test('a turn that got no answer still gives its question, so the follow-up keeps its context', () => {
    const sent = historyFor(conversation(1, [turn(1, answered), turn(2), turn(3)]), 't-3')
    expect(sent).toEqual([
      { question: 'question 1', answer: answered.answer!.slice(0, 1000), citations: answered.citations.map((c) => `[${c.number}] ${c.citation}`) },
      { question: 'question 2', answer: null, citations: [] },
    ])
  })

  test('answers are cut to 1,000 characters and only citation labels go along', () => {
    const [sent] = historyFor(conversation(1, [turn(1, long), turn(2)]), 't-2')
    expect(sent.answer).toHaveLength(1000)
    expect(sent.citations[0]).toBe(`[1] ${answered.citations[0].citation}`)
    expect(sent.citations.length).toBeLessThanOrEqual(10)
  })

  test('a first question sends nothing', () => {
    expect(historyFor(conversation(1, [turn(1)]), 't-1')).toEqual([])
  })

  test('a clarification turn sends its question and options, so the picked meaning is visible', () => {
    const options = ['Can my employer make a deduction from my wages?', 'Can my employer reduce my wage rate?']
    const clarify: GeneratedAnswer = {
      ...answered, status: 'abstained', answer: null, citations: [], follow_up_questions: options,
      abstention: { reason: 'clarify', statutes_held: [], message: 'Your question could mean more than one thing. Which do you mean?' },
    }
    const [sent] = historyFor(conversation(1, [turn(1, clarify), turn(2)]), 't-2')
    expect(sent.answer).toBe(`Your question could mean more than one thing. Which do you mean? ${options.join(' | ')}`)
  })
})

test('a renamed conversation keeps its title through a reload; otherwise the first question names it', () => {
  saveConversations([{ ...conversation(1), title: 'My leave case' }, conversation(2)])
  expect(loadConversations().map(conversationName)).toEqual(['My leave case', 'question 2'])
})

describe('date groups', () => {
  const now = new Date(2026, 11, 19, 9, 0) // 19 Dec 2026, 09:00 local time
  const at = (day: number, hour = 12) => new Date(2026, 11, day, hour).toISOString()

  test('calendar days in local time, not 24-hour periods', () => {
    expect(dateGroup(at(19, 0), now)).toBe('Today')
    expect(dateGroup(at(18, 23), now)).toBe('Yesterday') // 10 hours ago, but another day
    expect(dateGroup(at(17), now)).toBe('Previous 7 days')
    expect(dateGroup(at(12), now)).toBe('Previous 7 days')
    expect(dateGroup(at(11), now)).toBe('Older')
  })

  test('a future date counts as today and an unreadable one as older', () => {
    expect(dateGroup(at(20), now)).toBe('Today')
    expect(dateGroup('not a date', now)).toBe('Older')
  })

  test('a conversation goes by its last question; order kept, empty groups left out', () => {
    const c = (n: number, ...days: number[]): Conversation => ({
      ...conversation(n), turns: days.map((d, i) => ({ ...turn(i), createdAt: at(d) })) })
    const groups = groupByDate([c(1, 10, 19), c(2, 19), c(3, 1)], now)
    expect(groups.map(([g, items]) => [g, items.map((x) => x.id)])).toEqual([
      ['Today', ['c-1', 'c-2']], ['Older', ['c-3']]])
  })
})
