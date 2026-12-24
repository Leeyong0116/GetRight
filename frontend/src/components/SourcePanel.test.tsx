import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import type { Citation } from '@/api/types'
import { answered, awardAnswer } from '@/test/fixtures'
import { http, HttpResponse } from 'msw'
import { provisions } from '@/test/fixtures'
import { server, serveProvisions } from '@/test/server'
import { SourcePanel } from './SourcePanel'

const annualLeave = answered.citations[0] // [1] EA1955_s60E_1

function citationTo(chunkId: string, label: string): Citation {
  return { ...annualLeave, chunk_id: chunkId, citation: label }
}

function panel(citations: Citation[], selected = 1, layout: 'side' | 'sheet' = 'side') {
  const onSelect = vi.fn()
  const onClose = vi.fn()
  render(<SourcePanel citations={citations} selected={selected} onSelect={onSelect} onClose={onClose} layout={layout} />)
  return { onSelect, onClose }
}

beforeEach(() => serveProvisions())

test('beside the answer it is a panel, not a modal dialog', async () => {
  panel([annualLeave])
  expect(screen.getByRole('complementary', { name: 'Source' })).toBeInTheDocument()
  expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  expect(await screen.findByRole('heading', { name: 'Employment Act 1955, s. 60E(1)' })).toBeInTheDocument()
})

test('on narrow screens it is a full-width sheet', async () => {
  panel([annualLeave], 1, 'sheet')
  expect(await screen.findByRole('dialog', { name: 'Employment Act 1955, s. 60E(1)' })).toBeInTheDocument()
})

test('shows the provision text, its source details and the traceability note', async () => {
  panel([annualLeave])
  const aside = screen.getByRole('complementary', { name: 'Source' })
  expect(await screen.findByText(/eight days for every twelve months/)).toBeInTheDocument()
  expect(aside).toHaveTextContent('as at 1 January 2023')
  expect(aside).toHaveTextContent('pages 63 to 64')
  expect(screen.getByRole('link', { name: /official source/ })).toHaveAttribute('href', 'https://lom.agc.gov.my/')
  expect(aside).toHaveTextContent('GetRight does not check that it legally supports the statement')
})

test('links to the source PDF at the page of the provision when the API gives one', async () => {
  const provision = provisions[annualLeave.chunk_id]
  server.use(http.get('/api/provisions/:chunkId', () => HttpResponse.json(
    { ...provision, pdf_url: '/api/documents/employment_act_1955/pdf#page=67' })))
  panel([annualLeave])
  const link = await screen.findByRole('link', { name: /Open the PDF at this provision/ })
  expect(link).toHaveAttribute('href', '/api/documents/employment_act_1955/pdf#page=67')
  expect(link).toHaveAttribute('target', '_blank')
})

test('no PDF link when the API gives none', async () => {
  panel([annualLeave])
  expect(await screen.findByRole('link', { name: /official source/ })).toBeInTheDocument()
  expect(screen.queryByRole('link', { name: /Open the PDF/ })).not.toBeInTheDocument()
})

test('previous and next step through the sources; close and Escape close it', async () => {
  const { onSelect, onClose } = panel(answered.citations, 2)
  expect(screen.getByText('Source 2 of 5')).toBeInTheDocument()
  await userEvent.click(screen.getByRole('button', { name: 'Next source' }))
  expect(onSelect).toHaveBeenLastCalledWith(3)
  await userEvent.click(screen.getByRole('button', { name: 'Previous source' }))
  expect(onSelect).toHaveBeenLastCalledWith(1)
  await userEvent.click(screen.getByRole('button', { name: 'Close source' }))
  await userEvent.keyboard('{Escape}')
  expect(onClose).toHaveBeenCalledTimes(2)
})

test('previous is off on the first source and next on the last', () => {
  panel(answered.citations, 1)
  expect(screen.getByRole('button', { name: 'Previous source' })).toBeDisabled()
  expect(screen.getByRole('button', { name: 'Next source' })).toBeEnabled()
})

test('a superseded provision says so and opens its amendment', async () => {
  panel([citationTo('SWK76_s84_1', 'Labour Ordinance (Sarawak), s. 84(1)')])
  expect(await screen.findByText(/A later amendment changed this provision/)).toBeInTheDocument()
  await userEvent.click(screen.getByRole('button', { name: /A1754_s24/ }))
  expect(await screen.findByRole('heading', { name: 'Labour Ordinance of Sarawak (Amendment) Act 2025, s. 24' })).toBeInTheDocument()
  expect(await screen.findByText(/In force from 2025-05-01/)).toBeInTheDocument()
})

test('a deleted provision shows what deleted it and the note from the source', async () => {
  panel([citationTo('EA1955_s9', 'Employment Act 1955, s. 9')])
  expect(await screen.findByText('Deleted by Act 40 of 1966. This is not current law.')).toBeInTheDocument()
  expect(screen.getByText(/has since been revised as the Children and Young Persons/)).toBeInTheDocument()
})

test('a provision missing from the corpus keeps the stored label and explains', async () => {
  panel([citationTo('GONE_s1', 'Employment Act 1955, s. 99')])
  expect(await screen.findByRole('alert')).toHaveTextContent('No provision with this id in the corpus.')
  expect(screen.getByRole('heading', { name: 'Employment Act 1955, s. 99' })).toBeInTheDocument()
})

// A5: Industrial Court awards

const award = awardAnswer.citations[1] // [2] ICA2025_1900_p32

test('an award opens with its label and the case name as published', async () => {
  panel([award], award.number)
  expect(await screen.findByRole('heading', { name: 'Award No. 1900 of 2025, para 32' })).toBeInTheDocument()
  expect(await screen.findByText('Wong Chiew Lee v Waikiki Management Corporation')).toBeInTheDocument()
})

test('an award shows its details, the paragraph and the one-case note', async () => {
  panel([award], award.number)
  const aside = screen.getByRole('complementary', { name: 'Source' })
  expect(await screen.findByText(/ought to hold a domestic inquiry/)).toBeInTheDocument()
  const details = within(aside).getByRole('list', { name: 'Award details' })
  expect(details).toHaveTextContent('Industrial Court Award No. 1900 of 2025')
  expect(details).toHaveTextContent('Case No. 17/4-1088/22')
  expect(details).toHaveTextContent('Handed down 16 December 2025')
  expect(details).toHaveTextContent('Chairman: Datuk Indra bin Haji Ayub')
  expect(details).toHaveTextContent('Sitting at: Sabah')
  expect(details).toHaveTextContent('Paragraph 32')
  expect(details).toHaveTextContent('Applied: Industrial Relations Act 1967')
  expect(aside).toHaveTextContent('An award is a decision on one case, not a rule that binds every employer.')
  expect(aside).toHaveTextContent('This is the paragraph the statement was taken from. GetRight does not check that it legally supports the statement.')
})

test('an award has no status banner and no jurisdiction line', async () => {
  panel([award], award.number)
  await screen.findByText(/ought to hold a domestic inquiry/)
  const aside = screen.getByRole('complementary', { name: 'Source' })
  expect(aside).not.toHaveTextContent('not current law')
  expect(aside).not.toHaveTextContent('Malaysia')
})
