import {
  ApiError,
  type DeleteDocumentResponse,
  type DemoBundle,
  type DocumentsResponse,
  type IngestRequest,
  type IngestResponse,
  type RagRequest,
  type RagResponse,
  type SourceType
} from './types'

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'
).replace(/\/+$/, '')

/**
 * Static demo mode (VITE_DEMO_MODE=true, used for the Vercel build): reads
 * responses recorded from a real local run (scripts/record_demo.py) from
 * /demo/*.json instead of calling the API, so no backend or API key is needed.
 */
export const DEMO_MODE = import.meta.env.VITE_DEMO_MODE === 'true'

const DEMO_DISABLED_MESSAGE =
  'Disabled in the hosted demo. Clone the repo and run it locally to ingest or delete your own documents.'

async function fetchStatic<T>(path: string): Promise<T> {
  const response = await fetch(path)
  if (!response.ok) {
    throw new ApiError(
      `Demo data ${path} not found. Record it with scripts/record_demo.py.`,
      response.status,
      null
    )
  }
  return (await response.json()) as T
}

let demoBundlePromise: Promise<DemoBundle> | null = null

export function getDemoBundle(): Promise<DemoBundle> {
  demoBundlePromise ??= fetchStatic<DemoBundle>('/demo/rag.json').catch(
    (err: unknown) => {
      demoBundlePromise = null // allow a retry after a failed load
      throw err
    }
  )
  return demoBundlePromise
}

function demoDisabled(): never {
  throw new ApiError(DEMO_DISABLED_MESSAGE, 403, null)
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers
    }
  })

  const retryAfter = response.headers.get('Retry-After')
  const rawText = await response.text()
  let parsed: unknown = null

  if (rawText) {
    try {
      parsed = JSON.parse(rawText)
    } catch {
      parsed = rawText
    }
  }

  if (!response.ok) {
    const detailMessage =
      typeof parsed === 'object' &&
      parsed !== null &&
      'detail' in parsed &&
      typeof (parsed as { detail?: unknown }).detail === 'string'
        ? (parsed as { detail: string }).detail
        : `Request failed with status ${response.status}`

    const message =
      response.status === 429 && retryAfter
        ? `${detailMessage} (Retry-After: ${retryAfter}s)`
        : detailMessage

    throw new ApiError(message, response.status, parsed, retryAfter)
  }

  return parsed as T
}

export async function getDocuments(
  sourceType?: SourceType | null
): Promise<DocumentsResponse> {
  if (DEMO_MODE) {
    const data = await fetchStatic<DocumentsResponse>('/demo/documents.json')
    return sourceType
      ? {
          ...data,
          documents: data.documents.filter((d) => d.source_type === sourceType)
        }
      : data
  }
  const query = sourceType
    ? `?source_type=${encodeURIComponent(sourceType)}`
    : ''
  return requestJson<DocumentsResponse>(`/documents${query}`)
}

export async function ingestDocument(
  payload: IngestRequest
): Promise<IngestResponse> {
  if (DEMO_MODE) demoDisabled()
  return requestJson<IngestResponse>('/ingest', {
    method: 'POST',
    body: JSON.stringify(payload)
  })
}

/** Sample corpus served from web/public. Keep in sync with eval/questions.json. */
export const SAMPLE_DOCS = [
  {
    source: 'the_origins_and_outbreak_of_world_war_ii.md',
    sourceId: 'sample-ww2',
    label: 'World War II'
  },
  {
    source: 'tourism_in_europe.md',
    sourceId: 'sample-europe-tourism',
    label: 'Tourism in Europe'
  },
  {
    source: 'marvel_cinematic_universe_phases.md',
    sourceId: 'sample-mcu-phases',
    label: 'Marvel Cinematic Universe'
  }
] as const

/** Ingests every sample doc in order; already-indexed ones add 0 chunks. */
export async function loadSampleDocuments(): Promise<IngestResponse[]> {
  if (DEMO_MODE) demoDisabled()
  const results: IngestResponse[] = []
  for (const doc of SAMPLE_DOCS) {
    const path = `/${doc.source}`
    const sampleRes = await fetch(path)
    if (!sampleRes.ok) {
      throw new ApiError(
        `Could not load ${path} from public directory.`,
        sampleRes.status,
        null
      )
    }
    results.push(
      await ingestDocument({
        text: await sampleRes.text(),
        source: doc.source,
        source_type: 'inline',
        source_id: doc.sourceId
      })
    )
  }
  return results
}

export async function askRag(payload: RagRequest): Promise<RagResponse> {
  if (DEMO_MODE) {
    const bundle = await getDemoBundle()
    const wanted = payload.question.trim()
    const match = bundle.questions.find((q) => q.question.trim() === wanted)
    if (!match) {
      throw new ApiError(
        'The hosted demo only has recorded answers for the preset questions. Pick one above, or run the project locally to ask anything.',
        404,
        null
      )
    }
    return payload.rerank === false
      ? match.responses.vector
      : match.responses.rerank
  }
  return requestJson<RagResponse>('/rag', {
    method: 'POST',
    body: JSON.stringify(payload)
  })
}

export async function deleteDocument(
  source: string
): Promise<DeleteDocumentResponse> {
  if (DEMO_MODE) demoDisabled()
  return requestJson<DeleteDocumentResponse>(
    `/documents/${encodeURIComponent(source)}`,
    { method: 'DELETE' }
  )
}

export function formatApiError(error: unknown): string {
  if (error instanceof ApiError) {
    if (DEMO_MODE) return error.message
    switch (error.status) {
      case 413:
        return `File too large: ${error.message}`
      case 404:
        return `Not found: ${error.message}`
      case 429:
        return error.retryAfter
          ? `Rate limited. Try again in ${error.retryAfter}s.`
          : `Rate limited: ${error.message}`
      default:
        return error.message
    }
  }
  if (error instanceof Error) {
    return error.message
  }
  return 'Unexpected error communicating with the API.'
}
