export type SourceType = 'local' | 'google_drive' | 'inline'

export interface DocumentSummary {
  source: string
  source_type: string
  source_id: string
  chunks: number
}

export interface DocumentsResponse {
  documents: DocumentSummary[]
  total_chunks: number
}

export interface IngestRequest {
  text?: string | null
  file_path?: string | null
  source?: string
  source_type?: SourceType | null
  source_id?: string | null
  chunk_size?: number
  chunk_overlap?: number
}

export interface IngestResponse {
  source: string
  chunks_added: number
  total_chunks: number
}

export interface RagRequest {
  question: string
  top_k?: number
  candidate_k?: number | null
  rerank?: boolean
  source_type?: SourceType | null
  sources?: string[] | null
}

export interface CandidateChunk {
  id: string
  chunk_id: string
  source: string
  source_type: string
  source_id: string
  text: string
  vector_score: number
  vector_rank: number
  score: number
}

export interface SourceChunk extends CandidateChunk {
  lexical_overlap: number
  rerank_score: number
  rerank_rank: number
  rank_delta: number
}

export interface RagTimingsMs {
  embed: number
  retrieve: number
  rerank: number
  generate: number
}

export interface RagResponse {
  answer: string
  sources: SourceChunk[]
  candidates: CandidateChunk[]
  rerank_enabled: boolean
  timings_ms: RagTimingsMs
}

export interface DemoQuestion {
  id: string
  question: string
  category: string
  /** Sample doc the question is about; missing in older recordings. */
  source?: string
  responses: {
    vector: RagResponse
    rerank: RagResponse
  }
}

export interface DemoBundle {
  recorded_at: string
  top_k: number
  candidate_k: number
  questions: DemoQuestion[]
}

export interface DeleteDocumentResponse {
  source: string
  deleted_chunks: number
}

export class ApiError extends Error {
  status: number
  retryAfter?: string | null
  detail: unknown

  constructor(
    message: string,
    status: number,
    detail: unknown,
    retryAfter?: string | null
  ) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
    this.retryAfter = retryAfter
  }
}
