import { answered, awardAnswer, sarawakMaternity } from '@/test/fixtures'
import { answerAsText, sourceLine } from './answerExport'

const asked = { query: 'Annual leave?', region: 'peninsular' as const, createdAt: '2026-12-16T04:00:00.000Z' }

test('the text holds the question, territory, date, answer, every source and the disclaimer', () => {
  const text = answerAsText({ ...asked, answer: answered })
  expect(text).toContain('Question: Annual leave?')
  expect(text).toContain('Territory: Peninsular Malaysia and Labuan')
  expect(text).toContain('Asked: 16 December 2026')
  expect(text).not.toContain('Interpreted as')
  for (const c of answered.citations) expect(text).toContain(`[${c.number}] ${c.citation}`)
  expect(text.endsWith(answered.disclaimer)).toBe(true)
})

test('citation markers stay; heading and bold marks go', () => {
  const text = answerAsText({ ...asked, answer: {
    ...answered, answer: '## Leave\nYou get **8 days** [1].', interpreted_as: 'How much annual leave?', limits: 'Your service is not known.' } })
  expect(text).toContain('Leave\nYou get 8 days [1].')
  expect(text).not.toMatch(/\*\*|##/)
  expect(text).toContain('Interpreted as: How much annual leave?')
  expect(text).toContain('About your situation\nYour service is not known.')
})

test('a source line says which version of the law it is, and when it is not current', () => {
  const c = { ...sarawakMaternity.citations[0], number: 2, status: 'superseded', source_version: 'as at 1 May 2020', source_url: 'https://example.org/act.pdf' }
  const line = sourceLine(c)
  expect(line).toContain(c.citation)
  expect(line).toContain('Amended later')
  expect(line).toContain('as at 1 May 2020')
  expect(line).toContain('https://example.org/act.pdf')
})

test('an award source names the case and says it is an award', () => {
  const award = awardAnswer.citations.find((c) => c.doc_type === 'award')!
  expect(sourceLine(award)).toContain(award.case_name!)
  expect(sourceLine(award)).toContain('Industrial Court award')
})
