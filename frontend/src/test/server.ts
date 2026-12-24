import { http, HttpResponse } from 'msw'
import { setupServer } from 'msw/node'
import { provisions } from './fixtures'

// Each test adds its own handlers with server.use(...).
export const server = setupServer()

// Serves the provision fixtures; an unknown id gets the API's real 404 body.
export function serveProvisions() {
  server.use(
    http.get('/api/provisions/:chunkId', ({ params }) => {
      const provision = provisions[params.chunkId as string]
      return provision
        ? HttpResponse.json(provision)
        : HttpResponse.json({ code: 'not_found', message: 'No provision with this id in the corpus.' }, { status: 404 })
    }),
  )
}

// A POST /api/ask/stream reply (src/api/stream.py): the pipeline stages, then the last event.
export function streamReply(last: unknown, stages = ['understanding', 'retrieving', 'generating'], event = 'answer') {
  const body = stages.map((stage) => `event: stage\ndata: ${JSON.stringify({ stage })}\n\n`).join('')
    + `event: ${event}\ndata: ${JSON.stringify(last)}\n\n`
  return new HttpResponse(body, { headers: { 'Content-Type': 'text/event-stream' } })
}
