import { boldSegments, parseAnswer, parseInline } from './answerText'

const known = new Set([1, 2, 3])

test('a statement ends at its markers; the full stop moves before the chip', () => {
  expect(parseInline('Eight days [1]. Twelve days [2][3].', known)).toEqual([
    { text: 'Eight days.', markers: [1] },
    { text: ' Twelve days.', markers: [2, 3] },
  ])
})

test('a marker written after the full stop gives the same result', () => {
  expect(parseInline('Eight days. [1] More text.', known)).toEqual([
    { text: 'Eight days.', markers: [1] },
    { text: ' More text.', markers: [] },
  ])
})

test('an unknown marker stays as text', () => {
  expect(parseInline('Something [9].', known)).toEqual([{ text: 'Something [9].', markers: [] }])
})

test('headings, bullet lists and paragraphs become blocks', () => {
  const blocks = parseAnswer('Direct answer [1].\n\n## When it is allowed\n- First [1].\n- Second [2].\n\nClosing text.', known)
  expect(blocks.map((b) => b.type)).toEqual(['paragraph', 'heading', 'list', 'paragraph'])
  expect(blocks[1]).toEqual({ type: 'heading', inline: [{ text: 'When it is allowed', markers: [] }] })
  expect(blocks[2]).toMatchObject({ type: 'list', ordered: false, items: [[{ text: 'First.', markers: [1] }], [{ text: 'Second.', markers: [2] }]] })
})

test('numbered lists keep bold markers for the renderer', () => {
  const blocks = parseAnswer('1. One [1].\n2. **Two** [2].', known)
  expect(blocks).toEqual([{ type: 'list', ordered: true, items: [[{ text: 'One.', markers: [1] }], [{ text: '**Two**.', markers: [2] }]] }])
})

// Bold and tables (plan 2026-12-02-answer-readability-two-shot.md)

test('bold segments: paired ** become bold, a stray ** is dropped', () => {
  expect(boldSegments('You get **8 days** a year.')).toEqual([
    { text: 'You get ', bold: false }, { text: '8 days', bold: true }, { text: ' a year.', bold: false },
  ])
  expect(boldSegments('Plain text.')).toEqual([{ text: 'Plain text.', bold: false }])
  expect(boldSegments('**Broken bold.')).toEqual([{ text: 'Broken bold.', bold: false }])
})

test('a table becomes one block; markers work in each cell', () => {
  const text = 'Direct answer [1].\n\n| Length of service | Paid annual leave |\n|---|:---:|\n| Less than 2 years | **8 days** [1] |\n| 2 to 5 years | 12 days [1][2] |\n\nAfter the table.'
  const blocks = parseAnswer(text, known)
  expect(blocks.map((b) => b.type)).toEqual(['paragraph', 'table', 'paragraph'])
  expect(blocks[1]).toEqual({
    type: 'table',
    header: [[{ text: 'Length of service', markers: [] }], [{ text: 'Paid annual leave', markers: [] }]],
    rows: [
      [[{ text: 'Less than 2 years', markers: [] }], [{ text: '**8 days**', markers: [1] }]],
      [[{ text: '2 to 5 years', markers: [] }], [{ text: '12 days', markers: [1, 2] }]],
    ],
  })
})

test('a short row is padded and a long row cut to the header width', () => {
  const [table] = parseAnswer('| A | B |\n|---|---|\n| only one |\n| x | y | z |', known)
  expect(table).toMatchObject({ type: 'table' })
  if (table.type !== 'table') throw new Error('not a table')
  expect(table.rows.map((r) => r.length)).toEqual([2, 2])
  expect(table.rows[0][1]).toEqual([])
})

test('pipe lines without a separator row stay paragraphs', () => {
  const blocks = parseAnswer('| not | a table |\n| still | not |', known)
  expect(blocks.map((b) => b.type)).toEqual(['paragraph', 'paragraph'])
})
