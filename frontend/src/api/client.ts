import type { GeneratedAnswer, HistoryTurn, Provision, Region } from './types'

const FALLBACK_MESSAGE = 'GetRight could not reach the server. Please try again.'

/** A successful response. Every failure becomes an Error with a message a user can read:
 * the API's own message when it sent one, otherwise FALLBACK_MESSAGE. */
async function request(url: string, init?: RequestInit): Promise<Response> {
  let response: Response
  try {
    response = await fetch(url, init)
  } catch {
    throw new Error(FALLBACK_MESSAGE) // the network failed: no reply at all
  }
  if (!response.ok) {
    throw new Error(await errorMessage(response))
  }
  return response
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  return await (await request(url, init)).json()
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json()
    if (typeof body.message === 'string') return body.message
  } catch {
    // not JSON, e.g. the Vite proxy answering because FastAPI is not running
  }
  return FALLBACK_MESSAGE
}

/** The pipeline stages the server reports while it works (src/api/stream.py). */
export type Stage = 'understanding' | 'retrieving' | 'generating'

/** One server-sent event: "event: name" and "data: json" lines. */
function parseEvent(block: string): { event: string; data: { stage?: Stage; message?: string } } {
  let event = 'message'
  let data = ''
  for (const line of block.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim()
    else if (line.startsWith('data:')) data += line.slice(5).trim()
  }
  return { event, data: data ? JSON.parse(data) : {} }
}

/** Asks over the stage stream, so the page can show each pipeline step as it happens (plan
 * 2026-12-08). The answer is the same GeneratedAnswer as POST /api/ask. A first question is sent
 * exactly as before; a follow-up also carries the earlier turns. */
export async function askQuestion(query: string, region: Region, history: HistoryTurn[] = [],
                                  onStage?: (stage: Stage) => void): Promise<GeneratedAnswer> {
  const response = await request('/api/ask/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(history.length ? { query, region, history } : { query, region }),
  })
  if (!response.body) throw new Error(FALLBACK_MESSAGE)
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    let chunk: ReadableStreamReadResult<Uint8Array>
    try {
      chunk = await reader.read()
    } catch {
      throw new Error(FALLBACK_MESSAGE) // the connection dropped mid-answer
    }
    if (chunk.done) break
    buffer += decoder.decode(chunk.value, { stream: true })
    let end: number
    while ((end = buffer.indexOf('\n\n')) >= 0) {
      const { event, data } = parseEvent(buffer.slice(0, end))
      buffer = buffer.slice(end + 2)
      if (event === 'stage' && data.stage) onStage?.(data.stage)
      else if (event === 'answer') return data as GeneratedAnswer
      else if (event === 'error') throw new Error(data.message ?? FALLBACK_MESSAGE)
    }
  }
  throw new Error(FALLBACK_MESSAGE) // the stream ended without an answer
}

export function getProvision(chunkId: string): Promise<Provision> {
  return fetchJson<Provision>(`/api/provisions/${encodeURIComponent(chunkId)}`)
}
