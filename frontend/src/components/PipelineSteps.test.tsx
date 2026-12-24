import { render, screen } from '@testing-library/react'
import { PipelineSteps } from './PipelineSteps'

function steps() {
  return screen.getAllByRole('listitem').map((item) => [item.textContent, item.getAttribute('aria-current')])
}

test('before the first stage arrives, the first step is the current one', () => {
  render(<PipelineSteps stage={null} />)
  expect(steps()).toEqual([
    ['Understanding your question', 'step'],
    ['Searching the statutes', null],
    ['Writing the answer', null],
  ])
})

test('earlier steps are done and the current step is marked', () => {
  render(<PipelineSteps stage="retrieving" />)
  expect(steps()[1]).toEqual(['Searching the statutes', 'step'])
  expect(screen.getAllByRole('listitem')[0]).toHaveAttribute('data-state', 'done')
  expect(screen.getAllByRole('listitem')[2]).toHaveAttribute('data-state', 'waiting')
})
