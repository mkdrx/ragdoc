import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent
} from 'react'
import { BrandMark } from './BrandMark'
import { Markdown } from './Markdown'
import {
  DEMO_MODE,
  askRag,
  deleteDocument,
  formatApiError,
  getDemoBundle,
  getDocuments,
  ingestDocument,
  loadSampleDocuments,
  SAMPLE_DOCS
} from './api'
import type {
  DeleteDocumentResponse,
  DemoBundle,
  DemoQuestion,
  DocumentsResponse,
  IngestResponse,
  RagResponse
} from './types'

type NavSection = 'check' | 'ingest' | 'ask' | 'delete'

const MAX_CLIENT_CHARS = 200_000

/**
 * The biggest move where Hybrid Rerank pulls in a chunk that Vector Only left
 * out of its top results, e.g. "vec #4 → #1". Null when reranking only
 * reshuffled the same chunks.
 */
function rerankPullIn(q: DemoQuestion): string | null {
  const sources = q.responses.rerank.sources
  const pulledIn = sources
    .filter((s) => s.vector_rank > sources.length)
    .sort((a, b) => b.rank_delta - a.rank_delta)[0]
  return pulledIn
    ? `vec #${pulledIn.vector_rank} → #${pulledIn.rerank_rank}`
    : null
}

/** Groups demo questions by sample doc, keeping recording order. */
function groupBySource(questions: DemoQuestion[]) {
  const groups = new Map<string, DemoQuestion[]>()
  for (const q of questions) {
    const label =
      SAMPLE_DOCS.find((d) => d.source === q.source)?.label ?? 'Other'
    groups.set(label, [...(groups.get(label) ?? []), q])
  }
  return [...groups]
}

// (Re)start a CSS animation class on an element. Removing the class and
// forcing a reflow lets it replay even if it is already applied. One-shot
// classes are removed when the animation ends; `keep` leaves the class on so
// its end state (e.g. the answer card's steady glow) stays.
function flash(el: HTMLElement | null, className = 'flash', keep = false) {
  if (!el) return
  el.classList.remove(className)
  void el.offsetWidth
  el.classList.add(className)
  if (!keep) {
    el.addEventListener('animationend', () => el.classList.remove(className), {
      once: true
    })
  }
}

export function App() {
  const [section, setSection] = useState<NavSection>('check')
  const [docsState, setDocsState] = useState<DocumentsResponse | null>(null)
  // Starts true: the documents list is fetched on mount.
  const [docsLoading, setDocsLoading] = useState(true)

  const [ingestResult, setIngestResult] = useState<IngestResponse | null>(null)
  const [ingestLoading, setIngestLoading] = useState(false)
  const [selectedFileName, setSelectedFileName] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const [question, setQuestion] = useState('')
  const questionInputRef = useRef<HTMLTextAreaElement | null>(null)
  const [rerankMode, setRerankMode] = useState<boolean>(true)
  const [ragResult, setRagResult] = useState<RagResponse | null>(null)
  const answerCardRef = useRef<HTMLDivElement | null>(null)
  const [ragLoading, setRagLoading] = useState(false)

  // When an answer arrives, bring it into view, then pulse it once the
  // scroll settles so the eye lands on it; the pulse settles into a steady
  // glow that stays while the answer is shown.
  useEffect(() => {
    const el = answerCardRef.current
    if (!ragResult || !el) return
    const reduceMotion = window.matchMedia(
      '(prefers-reduced-motion: reduce)'
    ).matches
    let done = false
    const pulse = () => {
      if (done) return
      done = true
      flash(el, 'arrived', true)
    }
    // Where scrollIntoView would land, clamped to the page's scroll range
    // (scroll-margin-top on .answer-card clears the sticky top bar).
    const margin = parseFloat(getComputedStyle(el).scrollMarginTop) || 0
    const maxY = document.documentElement.scrollHeight - window.innerHeight
    const targetY = Math.min(
      Math.max(window.scrollY + el.getBoundingClientRect().top - margin, 0),
      maxY
    )
    if (reduceMotion || Math.abs(targetY - window.scrollY) < 2) {
      window.scrollTo({ top: targetY })
      pulse()
      return
    }
    el.scrollIntoView({ behavior: 'smooth', block: 'start' })
    // Pulse when the smooth scroll ends; the timer covers browsers without
    // scrollend.
    window.addEventListener('scrollend', pulse, { once: true })
    const timer = window.setTimeout(pulse, 900)
    return () => {
      done = true
      window.removeEventListener('scrollend', pulse)
      window.clearTimeout(timer)
    }
  }, [ragResult])

  const [selectedSource, setSelectedSource] = useState<string>('')
  const [deleteResult, setDeleteResult] =
    useState<DeleteDocumentResponse | null>(null)
  const [deleteLoading, setDeleteLoading] = useState(false)

  const [showJson, setShowJson] = useState(false)
  const [statusMessage, setStatusMessage] = useState<string | null>(null)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const [demoBundle, setDemoBundle] = useState<DemoBundle | null>(null)

  useEffect(() => {
    if (!DEMO_MODE) return
    getDemoBundle()
      .then(setDemoBundle)
      .catch((err: unknown) => setErrorMessage(formatApiError(err)))
  }, [])

  const applyDocuments = useCallback((data: DocumentsResponse) => {
    setDocsState(data)
    setSelectedSource((prev) => {
      if (prev && data.documents.some((d) => d.source === prev)) {
        return prev
      }
      return data.documents[0]?.source ?? ''
    })
  }, [])

  const refreshDocuments = useCallback(async () => {
    setDocsLoading(true)
    setErrorMessage(null)
    try {
      applyDocuments(await getDocuments())
    } catch (err) {
      setErrorMessage(formatApiError(err))
    } finally {
      setDocsLoading(false)
    }
  }, [applyDocuments])

  // Initial load: state is only set once the request settles, never
  // synchronously inside the effect.
  useEffect(() => {
    let cancelled = false
    getDocuments()
      .then((data) => {
        if (!cancelled) applyDocuments(data)
      })
      .catch((err: unknown) => {
        if (!cancelled) setErrorMessage(formatApiError(err))
      })
      .finally(() => {
        if (!cancelled) setDocsLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [applyDocuments])

  function selectSection(next: NavSection) {
    setSection(next)
    setShowJson(false)
    setErrorMessage(null)
    setStatusMessage(null)
    if (next === 'check' || next === 'delete') {
      void refreshDocuments()
    }
  }

  async function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return

    setSelectedFileName(file.name)
    setIngestLoading(true)
    setErrorMessage(null)
    setStatusMessage(null)
    setIngestResult(null)

    try {
      const text = await file.text()
      if (text.length > MAX_CLIENT_CHARS) {
        setErrorMessage(
          `File exceeds the ${MAX_CLIENT_CHARS.toLocaleString()} character limit.`
        )
        return
      }

      const result = await ingestDocument({
        text,
        source: file.name,
        source_type: 'local',
        source_id: file.name
      })
      setIngestResult(result)
      setStatusMessage(
        result.chunks_added === 0
          ? 'Document is already ingested (deduplicated).'
          : `Ingested ${result.chunks_added} new chunks from ${result.source}.`
      )
      await refreshDocuments()
    } catch (err) {
      setErrorMessage(formatApiError(err))
    } finally {
      setIngestLoading(false)
    }
  }

  async function handleLoadSample() {
    setIngestLoading(true)
    setErrorMessage(null)
    setStatusMessage(null)
    setIngestResult(null)
    setSelectedFileName('sample docs')

    try {
      const results = await loadSampleDocuments()
      const added = results.reduce((sum, r) => sum + r.chunks_added, 0)
      setIngestResult({
        source: results.map((r) => r.source).join(', '),
        chunks_added: added,
        total_chunks: results.at(-1)?.total_chunks ?? 0
      })
      setStatusMessage(
        added === 0
          ? 'Sample documents are already ingested (deduplicated).'
          : `Loaded ${results.length} sample documents (${added} chunks added).`
      )
      await refreshDocuments()
    } catch (err) {
      setErrorMessage(formatApiError(err))
    } finally {
      setIngestLoading(false)
    }
  }

  async function handleAsk() {
    const trimmed = question.trim()
    if (!trimmed) {
      setErrorMessage(
        DEMO_MODE ? 'Pick a preset question first.' : 'Enter a question first.'
      )
      return
    }

    setRagLoading(true)
    setErrorMessage(null)
    setStatusMessage(null)

    try {
      const result = await askRag({
        question: trimmed,
        top_k: 3,
        candidate_k: 6,
        rerank: rerankMode
      })
      setRagResult(result)
    } catch (err) {
      setErrorMessage(formatApiError(err))
    } finally {
      setRagLoading(false)
    }
  }

  async function handleDelete() {
    if (!selectedSource) {
      setErrorMessage('Select a source to delete.')
      return
    }

    setDeleteLoading(true)
    setErrorMessage(null)
    setStatusMessage(null)
    setDeleteResult(null)

    try {
      const result = await deleteDocument(selectedSource)
      setDeleteResult(result)
      setStatusMessage(
        `Deleted ${result.deleted_chunks} chunks for "${result.source}".`
      )
      await refreshDocuments()
    } catch (err) {
      setErrorMessage(formatApiError(err))
    } finally {
      setDeleteLoading(false)
    }
  }

  const activeJson =
    section === 'check'
      ? docsState
      : section === 'ingest'
        ? ingestResult
        : section === 'ask'
          ? ragResult
          : deleteResult

  const totalChunks = docsState?.total_chunks ?? 0
  const docCount = docsState?.documents.length ?? 0

  return (
    <div className='app-shell'>
      <header className='top-bar'>
        <div className='brand'>
          <span className='brand-mark'>
            <BrandMark />
            RAGDoc
          </span>
          <span className='brand-sub'>
            RAG Retrieval &amp; Rerank Workbench
          </span>
        </div>
        <div className='status-pills'>
          {DEMO_MODE && <span className='pill pill-accent'>demo</span>}
          <span className='pill'>{docCount} docs</span>
          <span className='pill'>{totalChunks} chunks</span>
        </div>
      </header>

      <div className='workspace'>
        <aside className='sidebar' aria-label='Workbench actions'>
          <button
            type='button'
            className={`nav-btn ${section === 'check' ? 'active' : ''}`}
            onClick={() => selectSection('check')}
          >
            CHECK DOCS
          </button>
          <button
            type='button'
            className={`nav-btn ${section === 'ingest' ? 'active' : ''}`}
            onClick={() => selectSection('ingest')}
          >
            INGEST DOCS
            {DEMO_MODE && <span className='off-tag'>off</span>}
          </button>
          <button
            type='button'
            className={`nav-btn ${section === 'ask' ? 'active' : ''}`}
            onClick={() => selectSection('ask')}
          >
            ASK A QUESTION
          </button>
          <button
            type='button'
            className={`nav-btn ${section === 'delete' ? 'active' : ''}`}
            onClick={() => selectSection('delete')}
          >
            DELETE DOCS
            {DEMO_MODE && <span className='off-tag'>off</span>}
          </button>

          <div className='sidebar-divider' />

          <button
            type='button'
            className='secondary-btn'
            onClick={() => void handleLoadSample()}
            disabled={ingestLoading || DEMO_MODE}
          >
            {ingestLoading ? 'Loading...' : 'Load Sample Docs'}
          </button>
          <p className='sidebar-note'>
            {DEMO_MODE
              ? 'Hosted demo: responses recorded from a real local run.'
              : 'Backend-indexed vector store (SHA-256 deduplicated).'}
          </p>
        </aside>

        <main className='main-pane'>
          <div className='pane-toolbar'>
            <h1 className='pane-title'>
              {section === 'check' && 'Indexed Documents'}
              {section === 'ingest' && 'Ingest Document'}
              {section === 'ask' && 'Ask & Inspect Ranking'}
              {section === 'delete' && 'Delete Document'}
            </h1>
            {activeJson !== null && (
              <button
                type='button'
                className='ghost-btn'
                onClick={() => setShowJson((prev) => !prev)}
              >
                {showJson ? 'Human View' : 'View JSON'}
              </button>
            )}
          </div>

          {DEMO_MODE && (
            <div className='banner demo'>
              <strong>Hosted demo.</strong> These are real responses recorded
              from a local run, so the demo needs no backend or API key.
              Ingesting and deleting are turned off here. Run the project
              locally with your own Gemini API key for the full app.
            </div>
          )}
          {errorMessage && (
            <div className='banner error' role='alert'>
              {errorMessage}
            </div>
          )}
          {statusMessage && (
            <div className='banner info' role='status'>
              {statusMessage}
            </div>
          )}

          {showJson && activeJson !== null ? (
            <pre className='json-box'>
              {JSON.stringify(activeJson, null, 2)}
            </pre>
          ) : (
            <>
              {section === 'check' && (
                <section className='card'>
                  <div className='card-header'>
                    <span>Stored on backend</span>
                    <button
                      type='button'
                      className='ghost-btn'
                      onClick={() => void refreshDocuments()}
                      disabled={docsLoading}
                    >
                      {docsLoading ? 'Refreshing...' : 'Refresh'}
                    </button>
                  </div>

                  {!docsState || docsState.documents.length === 0 ? (
                    <p className='empty-state'>
                      Nothing is added so far. Click{' '}
                      <strong>INGEST DOCS</strong> or{' '}
                      <strong>Load Sample Docs</strong> to index a Markdown/text
                      file.
                    </p>
                  ) : (
                    <ul className='doc-list'>
                      {docsState.documents.map((doc) => (
                        <li key={doc.source} className='doc-row'>
                          <div>
                            <div className='doc-name'>{doc.source}</div>
                            <div className='doc-meta'>
                              type: <code>{doc.source_type}</code>
                              {doc.source_id ? (
                                <>
                                  {' '}
                                  · id: <code>{doc.source_id}</code>
                                </>
                              ) : null}
                            </div>
                          </div>
                          <span className='chunk-badge'>
                            {doc.chunks} chunks
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                </section>
              )}

              {section === 'ingest' && (
                <section className='card stack'>
                  <p className='helper-text'>
                    Click <strong>Add files</strong> to open your OS file picker
                    for <code>.md</code> or <code>.txt</code> (up to 200 KB).
                  </p>

                  <div className='row'>
                    <input
                      ref={fileInputRef}
                      type='file'
                      accept='.md,.txt'
                      className='sr-only'
                      onChange={(e) => void handleFileChange(e)}
                    />
                    <button
                      type='button'
                      className='primary-btn'
                      onClick={() => fileInputRef.current?.click()}
                      disabled={ingestLoading || DEMO_MODE}
                    >
                      {ingestLoading ? 'Ingesting...' : 'Add files'}
                    </button>
                    <button
                      type='button'
                      className='secondary-btn'
                      onClick={() => void handleLoadSample()}
                      disabled={ingestLoading || DEMO_MODE}
                    >
                      Load Sample Docs
                    </button>
                  </div>

                  {selectedFileName && (
                    <div className='muted-line'>
                      Selected: {selectedFileName}
                    </div>
                  )}

                  {ingestResult && (
                    <div className='result-box'>
                      <div>
                        <strong>Source:</strong> {ingestResult.source}
                      </div>
                      <div>
                        <strong>Chunks added:</strong>{' '}
                        {ingestResult.chunks_added}
                      </div>
                      <div>
                        <strong>Total chunks:</strong>{' '}
                        {ingestResult.total_chunks}
                      </div>
                    </div>
                  )}
                </section>
              )}

              {section === 'ask' && (
                <section className='stack'>
                  <div className='card stack'>
                    <label htmlFor='rag-question' className='field-label'>
                      Question
                    </label>
                    {DEMO_MODE && demoBundle && (
                      <div className='preset-list' aria-label='Preset questions'>
                        {groupBySource(demoBundle.questions).map(
                          ([label, questions]) => (
                            <div key={label} className='preset-group'>
                              <div className='preset-group-title'>{label}</div>
                              {questions.map((q) => {
                                const pullIn = rerankPullIn(q)
                                return (
                                  <button
                                    key={q.id}
                                    type='button'
                                    className={`preset-chip ${question === q.question ? 'selected' : ''}`}
                                    onClick={() => {
                                      setQuestion(q.question)
                                      setErrorMessage(null)
                                      flash(questionInputRef.current)
                                    }}
                                  >
                                    <span>{q.question}</span>
                                    {pullIn && (
                                      <span
                                        className='chip-badge'
                                        title='Hybrid Rerank brings in a chunk that Vector Only missed'
                                      >
                                        rerank: {pullIn}
                                      </span>
                                    )}
                                  </button>
                                )
                              })}
                            </div>
                          )
                        )}
                      </div>
                    )}
                    <textarea
                      id='rag-question'
                      ref={questionInputRef}
                      className='chat-input'
                      rows={3}
                      placeholder={
                        DEMO_MODE
                          ? 'Pick a preset question above...'
                          : 'Ask something grounded in your indexed documents...'
                      }
                      value={question}
                      readOnly={DEMO_MODE}
                      onChange={(e) => setQuestion(e.target.value)}
                      onKeyDown={(e) => {
                        // Ctrl/Cmd+Enter sends, plain Enter adds a new line.
                        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
                          e.preventDefault()
                          if (!ragLoading) void handleAsk()
                        }
                      }}
                    />

                    <div className='ask-bar'>
                      <div
                        className='segmented'
                        role='radiogroup'
                        aria-label='Retrieval mode'
                      >
                        <button
                          type='button'
                          role='radio'
                          aria-checked={!rerankMode}
                          className={`mode-btn ${!rerankMode ? 'selected' : ''}`}
                          onClick={() => setRerankMode(false)}
                          disabled={ragLoading}
                        >
                          Vector Only
                        </button>
                        <button
                          type='button'
                          role='radio'
                          aria-checked={rerankMode}
                          className={`mode-btn ${rerankMode ? 'selected' : ''}`}
                          onClick={() => setRerankMode(true)}
                          disabled={ragLoading}
                        >
                          Hybrid Rerank
                        </button>
                      </div>
                      <button
                        type='button'
                        className='primary-btn'
                        onClick={() => void handleAsk()}
                        disabled={ragLoading || !question.trim()}
                      >
                        {ragLoading ? 'Asking...' : 'Ask Question'}
                      </button>
                    </div>
                    <p className='helper-text'>
                      <strong>Hybrid Rerank</strong> blends lexical term overlap
                      with cosine similarity after vector retrieval to surface
                      exact names, dates, and terms;{' '}
                      <strong>Vector Only</strong> keeps raw cosine order.
                    </p>
                  </div>

                  {ragResult && (
                    <>
                      <div
                        className='card stack answer-card'
                        ref={answerCardRef}
                      >
                        <div className='card-header'>
                          <span>Answer</span>
                          <span className='pill pill-accent'>
                            {ragResult.rerank_enabled
                              ? 'rerank: on'
                              : 'rerank: off'}
                          </span>
                        </div>
                        <Markdown className='answer-text' text={ragResult.answer} />
                        <div className='timings-strip'>
                          <span>embed: {ragResult.timings_ms.embed} ms</span>
                          <span>
                            retrieve: {ragResult.timings_ms.retrieve} ms
                          </span>
                          <span>rerank: {ragResult.timings_ms.rerank} ms</span>
                          <span>
                            generate: {ragResult.timings_ms.generate} ms
                          </span>
                        </div>
                      </div>

                      <div className='card stack'>
                        <div className='card-header'>
                          <span>Sources &amp; Rank Shifts</span>
                          <span className='muted-line'>
                            {ragResult.sources.length} returned ·{' '}
                            {ragResult.candidates.length} candidates
                          </span>
                        </div>

                        {ragResult.sources.map((src) => {
                          const deltaLabel =
                            src.rank_delta > 0
                              ? `+${src.rank_delta}`
                              : `${src.rank_delta}`
                          return (
                            <div key={src.id} className='source-card'>
                              <div className='source-top'>
                                <code>{src.chunk_id}</code>
                                <div className='metrics'>
                                  <span>vec #{src.vector_rank}</span>
                                  <span>rerank #{src.rerank_rank}</span>
                                  <span
                                    className={
                                      src.rank_delta > 0
                                        ? 'delta-pos'
                                        : src.rank_delta < 0
                                          ? 'delta-neg'
                                          : ''
                                    }
                                  >
                                    delta {deltaLabel}
                                  </span>
                                </div>
                              </div>
                              <p className='source-text'>{src.text}</p>
                              <div className='source-scores'>
                                vec_score: {src.vector_score} · lexical:{' '}
                                {src.lexical_overlap} · rerank_score:{' '}
                                {src.rerank_score}
                              </div>
                            </div>
                          )
                        })}
                      </div>
                    </>
                  )}
                </section>
              )}

              {section === 'delete' && (
                <section className='card stack'>
                  {!docsState || docsState.documents.length === 0 ? (
                    <p className='empty-state'>
                      No indexed documents available to delete.
                    </p>
                  ) : (
                    <>
                      <label htmlFor='delete-source' className='field-label'>
                        Select source to remove
                      </label>
                      <select
                        id='delete-source'
                        className='select-input'
                        value={selectedSource}
                        onChange={(e) => setSelectedSource(e.target.value)}
                      >
                        {docsState.documents.map((doc) => (
                          <option key={doc.source} value={doc.source}>
                            {doc.source} ({doc.chunks} chunks)
                          </option>
                        ))}
                      </select>

                      <div className='row'>
                        <button
                          type='button'
                          className='danger-btn'
                          onClick={() => void handleDelete()}
                          disabled={
                            deleteLoading || !selectedSource || DEMO_MODE
                          }
                        >
                          {deleteLoading ? 'Deleting...' : 'Delete'}
                        </button>
                      </div>
                    </>
                  )}

                  {deleteResult && (
                    <div className='result-box'>
                      Removed <strong>{deleteResult.deleted_chunks}</strong>{' '}
                      chunks for <code>{deleteResult.source}</code>.
                    </div>
                  )}
                </section>
              )}
            </>
          )}
        </main>
      </div>
    </div>
  )
}

export default App
