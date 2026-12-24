import { http, HttpResponse } from 'msw'
import { server, streamReply } from '../test/server'
import { askQuestion } from './client'

describe('askQuestion', () => {
  it('sends a follow-up with the earlier turns', async () => {
    let sentBody: unknown = null
    server.use(
      http.post('/api/ask/stream', async ({ request }) => {
        sentBody = await request.json()
        return streamReply({ status: 'answered' })
      }),
    )
    const history = [{ question: 'Annual leave?', answer: 'Eight days [1].', citations: ['[1] Employment Act 1955, s. 60E(1)'] }]
    await askQuestion('What if 6 years?', 'peninsular', history)
    expect(sentBody).toEqual({ query: 'What if 6 years?', region: 'peninsular', history })
  })

  it('sends the question and region, and returns the answer', async () => {
    let sentBody: unknown = null
    server.use(
      http.post('/api/ask/stream', async ({ request }) => {
        sentBody = await request.json()
        return streamReply({ status: 'answered', answer: 'You get 8 days [1].' })
      }),
    )

    const result = await askQuestion('How many days of annual leave?', 'peninsular')

    expect(sentBody).toEqual({ query: 'How many days of annual leave?', region: 'peninsular' })
    expect(result.status).toBe('answered')
  })

  // Live pipeline steps (plan 2026-12-08): each stage is reported as it arrives.
  it('reports the pipeline stages in order before the answer', async () => {
    server.use(http.post('/api/ask/stream', () => streamReply({ status: 'answered' })))
    const stages: string[] = []
    await askQuestion('Annual leave?', 'sabah', [], (stage) => stages.push(stage))
    expect(stages).toEqual(['understanding', 'retrieving', 'generating'])
  })

  it('reads events split across network chunks', async () => {
    const text = 'event: stage\ndata: {"stage": "understanding"}\n\nevent: answer\ndata: {"status": "answered"}\n\n'
    const encoder = new TextEncoder()
    server.use(http.post('/api/ask/stream', () => new HttpResponse(new ReadableStream({
      start(controller) {
        for (const piece of [text.slice(0, 10), text.slice(10, 47), text.slice(47)]) controller.enqueue(encoder.encode(piece))
        controller.close()
      },
    }), { headers: { 'Content-Type': 'text/event-stream' } })))
    const stages: string[] = []
    const result = await askQuestion('Annual leave?', 'sabah', [], (stage) => stages.push(stage))
    expect(stages).toEqual(['understanding'])
    expect(result.status).toBe('answered')
  })

  it('throws the message of an error event', async () => {
    server.use(http.post('/api/ask/stream', () =>
      streamReply({ code: 'generator_unavailable', message: 'The answer service is temporarily unavailable.' },
                  ['understanding'], 'error')))
    await expect(askQuestion('Any question', 'sabah')).rejects.toThrow('temporarily unavailable')
  })

  it('throws a general message when the stream ends without an answer', async () => {
    server.use(http.post('/api/ask/stream', () =>
      new HttpResponse('event: stage\ndata: {"stage": "understanding"}\n\n', { headers: { 'Content-Type': 'text/event-stream' } })))
    await expect(askQuestion('Any question', 'sabah')).rejects.toThrow('could not reach')
  })

  it('throws the API message when the backend returns an error', async () => {
    server.use(
      http.post('/api/ask/stream', () =>
        HttpResponse.json(
          { code: 'generator_unavailable', message: 'The answer service is temporarily unavailable.' },
          { status: 503 },
        ),
      ),
    )
    await expect(askQuestion('Any question', 'sabah')).rejects.toThrow('temporarily unavailable')
  })

  it('throws a general message when the reply is not JSON', async () => {
    server.use(http.post('/api/ask/stream', () => HttpResponse.text('Bad gateway', { status: 502 })))
    await expect(askQuestion('Any question', 'sabah')).rejects.toThrow('could not reach')
  })

  it('throws a general message when the network fails', async () => {
    server.use(http.post('/api/ask/stream', () => HttpResponse.error()))
    await expect(askQuestion('Any question', 'sabah')).rejects.toThrow('could not reach')
  })
})
