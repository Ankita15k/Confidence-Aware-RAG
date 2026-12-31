import { useState } from 'react'
import {
  Send,
  Loader2,
  ShieldCheck,
  ShieldAlert,
  SlidersHorizontal,
  ChevronDown,
  ChevronUp,
  Clock,
  Layers,
  CheckCircle2,
  AlertTriangle,
  BookOpen,
  Info,
} from 'lucide-react'
import { getApiErrorMessage, ragApi } from '../api/client'
import ConfidenceGauge from '../components/ConfidenceGauge'
import { getConfidenceMeta } from '../utils/confidence'

const STRATEGIES = [
  { id: 'confidence_aware', label: 'Confidence-Aware (E3)', desc: '5 indicators + adaptive retrieval + abstention' },
  { id: 'threshold', label: 'Threshold (E2)', desc: 'Fixed similarity score cutoff' },
  { id: 'traditional', label: 'Traditional (E1)', desc: 'Standard top-K baseline' },
]

const COMPONENT_LABELS = {
  semantic_similarity: 'Semantic Similarity (S)',
  evidence_relevance: 'Evidence Relevance (R)',
  evidence_agreement: 'Evidence Agreement (A)',
  evidence_coverage: 'Evidence Coverage (C)',
  retrieval_stability: 'Retrieval Stability (Q)',
}

const SAMPLE_PROMPTS = [
  'What is Confidence-Aware RAG?',
  'How does adaptive retrieval work?',
  'What metrics evaluate retrieval performance?',
]

export default function QueryPage() {
  const [question, setQuestion] = useState('')
  const [strategy, setStrategy] = useState('confidence_aware')
  const [topK, setTopK] = useState(5)
  const [maxTopK, setMaxTopK] = useState(20)
  const [similarityThreshold, setSimilarityThreshold] = useState(0.55)
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.65)
  const [showSettings, setShowSettings] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)

  const handleSubmit = async (e) => {
    e.preventDefault()
    const trimmed = question.trim()
    if (!trimmed) {
      setError('Please enter a question.')
      return
    }
    setLoading(true)
    setError(null)
    try {
      const payload = {
        question: trimmed,
        strategy,
        top_k: Number(topK),
        max_top_k: Number(maxTopK),
        similarity_threshold: Number(similarityThreshold),
        confidence_threshold: Number(confidenceThreshold),
        include_debug: true,
      }
      const data = await ragApi.query(payload)
      setResult(data)
    } catch (err) {
      setError(getApiErrorMessage(err, 'Query failed.'))
    } finally {
      setLoading(false)
    }
  }

  const confidence = result?.confidence
  const score = confidence?.confidence_score ?? 0
  const meta = getConfidenceMeta(score, result?.abstained)

  return (
    <div className="space-y-7">
      {/* Query Composer Card */}
      <section className="rounded-2xl bg-white border border-slate-200/90 shadow-xs p-6 space-y-5">
        {/* Strategy Selector */}
        <div>
          <label className="block text-xs font-semibold uppercase tracking-wider text-slate-600 mb-3">
            Retrieval Strategy
          </label>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
            {STRATEGIES.map((s) => {
              const active = strategy === s.id
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => setStrategy(s.id)}
                  className={`text-left rounded-xl p-4 border transition-all ${
                    active
                      ? 'border-indigo-500 bg-indigo-50/80 ring-1 ring-indigo-500/30 shadow-xs'
                      : 'border-slate-200 bg-slate-50/60 hover:bg-slate-50 hover:border-slate-300'
                  }`}
                >
                  <p className={`text-sm font-semibold ${active ? 'text-indigo-950' : 'text-slate-900'}`}>
                    {s.label}
                  </p>
                  <p className="text-xs text-slate-600 mt-1 leading-snug">{s.desc}</p>
                </button>
              )
            })}
          </div>
        </div>

        {/* Question Form */}
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="relative">
            <textarea
              rows={3}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a question grounded in your indexed documents..."
              className="w-full rounded-xl border border-slate-300 bg-slate-50/50 px-4 py-3.5 text-[15px] text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500/20 resize-none transition-all leading-relaxed"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              {SAMPLE_PROMPTS.map((sample) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => setQuestion(sample)}
                  className="rounded-full bg-slate-100 hover:bg-indigo-50 hover:text-indigo-700 px-3.5 py-1.5 text-xs font-medium text-slate-700 transition-colors"
                >
                  {sample}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-3 ml-auto">
              <button
                type="button"
                onClick={() => setShowSettings((v) => !v)}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-200 px-4 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-50 transition-colors"
              >
                <SlidersHorizontal className="w-4 h-4" />
                Parameters
                {showSettings ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>

              <button
                type="submit"
                disabled={loading}
                className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition-colors"
              >
                {loading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Evaluating...
                  </>
                ) : (
                  <>
                    <Send className="w-4 h-4" />
                    Submit Query
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Advanced Parameters Drawer */}
          {showSettings && (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5 pt-5 border-t border-slate-200/80">
              <label className="text-sm font-medium text-slate-700 space-y-2">
                <span>Initial Top-K: <strong className="tabular-nums text-slate-900">{topK}</strong></span>
                <input
                  type="range"
                  min={1}
                  max={20}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="w-full accent-indigo-600"
                />
              </label>

              <label className="text-sm font-medium text-slate-700 space-y-2">
                <span>Max Top-K: <strong className="tabular-nums text-slate-900">{maxTopK}</strong></span>
                <input
                  type="range"
                  min={Math.max(1, topK)}
                  max={50}
                  value={Math.max(maxTopK, topK)}
                  onChange={(e) => setMaxTopK(Number(e.target.value))}
                  className="w-full accent-indigo-600"
                />
              </label>

              <label className="text-sm font-medium text-slate-700 space-y-2">
                <span>Similarity Threshold: <strong className="tabular-nums text-slate-900">{similarityThreshold.toFixed(2)}</strong></span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={similarityThreshold}
                  onChange={(e) => setSimilarityThreshold(Number(e.target.value))}
                  className="w-full accent-amber-500"
                />
              </label>

              <label className="text-sm font-medium text-slate-700 space-y-2">
                <span>Confidence Threshold: <strong className="tabular-nums text-slate-900">{confidenceThreshold.toFixed(2)}</strong></span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={confidenceThreshold}
                  onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                  className="w-full accent-emerald-600"
                />
              </label>
            </div>
          )}
        </form>

        {error && (
          <div className="flex items-start gap-2.5 rounded-xl bg-rose-50 px-4 py-3.5 text-sm text-rose-900 ring-1 ring-inset ring-rose-200">
            <AlertTriangle className="w-4.5 h-4.5 text-rose-600 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {/* Results View */}
      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Answer + Sources (2 cols) */}
          <div className="lg:col-span-2 space-y-6">
            {/* Answer Card */}
            <section className="rounded-2xl bg-white border border-slate-200/90 shadow-xs overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-200/80 flex flex-wrap items-center justify-between gap-2 bg-slate-50/80">
                <div className="flex items-center gap-2.5">
                  {result.abstained ? (
                    <ShieldAlert className="w-5 h-5 text-rose-600" />
                  ) : (
                    <ShieldCheck className="w-5 h-5 text-emerald-600" />
                  )}
                  <span className="text-base font-semibold text-slate-900">
                    {result.abstained ? 'Abstained — Insufficient Evidence' : 'Grounded Answer'}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-xs font-semibold">
                  <span className="rounded-full bg-indigo-50 text-indigo-700 px-3 py-1 ring-1 ring-inset ring-indigo-200">
                    {result.strategy}
                  </span>
                  {result.citations && (
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-3 py-1 ring-1 ring-inset ${
                        result.citations.citations_valid
                          ? 'bg-emerald-50 text-emerald-700 ring-emerald-200'
                          : 'bg-rose-50 text-rose-700 ring-rose-200'
                      }`}
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      {result.citations.citations_valid ? 'Citations Valid' : 'Invalid Citation'}
                    </span>
                  )}
                </div>
              </div>

              <div className="p-6 space-y-5">
                {result.abstained ? (
                  <div className="rounded-xl bg-rose-50 border border-rose-200/80 p-4.5 text-[15px] text-rose-900">
                    <p className="font-medium leading-relaxed">{result.answer}</p>
                    {result.decision_reason && (
                      <p className="text-sm text-rose-700 mt-1.5 leading-relaxed">{result.decision_reason}</p>
                    )}
                  </div>
                ) : (
                  <p className="text-[15px] leading-relaxed text-slate-800 whitespace-pre-wrap">
                    {result.answer}
                  </p>
                )}

                {/* Timing & Rounds pills */}
                <div className="flex flex-wrap items-center gap-2.5 pt-4 border-t border-slate-100 text-xs text-slate-700 tabular-nums">
                  <span className="inline-flex items-center gap-1.5 rounded-lg bg-slate-100 px-3 py-1.5">
                    <Clock className="w-3.5 h-3.5 text-slate-500" />
                    Retrieval: <strong>{result.timings_ms?.retrieval ?? 0} ms</strong>
                  </span>
                  <span className="inline-flex items-center gap-1.5 rounded-lg bg-slate-100 px-3 py-1.5">
                    <Clock className="w-3.5 h-3.5 text-slate-500" />
                    Generation: <strong>{result.timings_ms?.generation ?? 0} ms</strong>
                  </span>
                  <span className="inline-flex items-center gap-1.5 rounded-lg bg-slate-100 px-3 py-1.5">
                    <Clock className="w-3.5 h-3.5 text-slate-500" />
                    Total: <strong>{result.timings_ms?.total ?? 0} ms</strong>
                  </span>
                  <span className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-50 text-indigo-700 px-3 py-1.5">
                    <Layers className="w-3.5 h-3.5" />
                    Rounds: <strong>{result.retrieval_rounds}</strong>
                  </span>
                </div>
              </div>
            </section>

            {/* Evidence Sources */}
            <section className="rounded-2xl bg-white border border-slate-200/90 shadow-xs p-6">
              <div className="flex items-center gap-2.5 mb-4">
                <BookOpen className="w-5 h-5 text-indigo-600" />
                <h3 className="text-base font-semibold text-slate-900">
                  Supporting Evidence ({result.sources?.length || 0})
                </h3>
              </div>

              {!result.sources?.length ? (
                <p className="text-sm text-slate-600">No passages passed retrieval criteria.</p>
              ) : (
                <div className="space-y-3.5">
                  {result.sources.map((src) => (
                    <div
                      key={`${src.source_id}-${src.chunk_id || 'x'}`}
                      className="rounded-xl bg-slate-50 border border-slate-200/80 p-4.5 hover:border-indigo-200 transition-colors"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
                        <div className="flex flex-wrap items-center gap-2.5 text-sm">
                          <span className="inline-flex items-center rounded-md bg-indigo-600 px-2.5 py-0.5 text-xs font-semibold text-white">
                            Source {src.source_id}
                          </span>
                          <span className="font-semibold text-slate-900">
                            {src.filename || src.document_id || 'Indexed Document'}
                          </span>
                          {src.page_number != null && (
                            <span className="text-slate-600">p. {src.page_number}</span>
                          )}
                        </div>
                        {src.score != null && (
                          <span className="rounded-full bg-white border border-slate-200 px-3 py-1 text-xs font-semibold text-slate-700 tabular-nums">
                            sim {Number(src.score).toFixed(3)}
                          </span>
                        )}
                      </div>
                      <p className="text-sm text-slate-700 leading-relaxed whitespace-pre-wrap">
                        {src.passage}
                      </p>
                      {src.chunk_id && (
                        <p className="mt-2.5 text-xs font-mono text-slate-500">
                          chunk_id: {src.chunk_id}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>

          {/* Confidence Inspector (1 col) */}
          <div className="space-y-6">
            <section className="rounded-2xl bg-white border border-slate-200/90 shadow-xs p-6 space-y-5 sticky top-24">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-base font-semibold text-slate-900">Confidence Inspector</h3>
                <span className={`inline-flex rounded-full px-3 py-1 text-xs font-semibold ring-1 ring-inset ${meta.badge}`}>
                  {confidence ? meta.label : result.evidence_status}
                </span>
              </div>

              {confidence ? (
                <>
                  <div className="flex justify-center py-2">
                    <ConfidenceGauge score={score} abstained={result.abstained} />
                  </div>

                  {/* Component Breakdown */}
                  <div className="space-y-3.5">
                    {Object.entries(confidence.components || {}).map(([key, value]) => {
                      const pct = Math.max(0, Math.min(100, Number(value) * 100))
                      return (
                        <div key={key} className="space-y-1.5">
                          <div className="flex items-center justify-between text-sm">
                            <span className="text-slate-700 font-medium">
                              {COMPONENT_LABELS[key] || key}
                            </span>
                            <span className="font-semibold text-slate-900 tabular-nums">
                              {Number(value).toFixed(3)}
                            </span>
                          </div>
                          <div className="h-2.5 rounded-full bg-slate-100 overflow-hidden">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-violet-500 transition-all duration-500"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      )
                    })}
                  </div>

                  {result.decision_reason && (
                    <div className="rounded-xl bg-slate-50 border border-slate-200/80 p-3.5 text-xs text-slate-700 leading-relaxed">
                      <strong className="text-slate-900 block mb-1">Decision Reason</strong>
                      {result.decision_reason}
                    </div>
                  )}

                  <div className="flex items-start gap-2.5 rounded-xl bg-indigo-50/80 border border-indigo-100 p-3.5 text-xs text-indigo-900 leading-relaxed">
                    <Info className="w-4 h-4 shrink-0 mt-0.5 text-indigo-600" />
                    <span>
                      Composite indicator score (not a calibrated probability of factual correctness).
                    </span>
                  </div>
                </>
              ) : (
                <div className="rounded-xl bg-slate-50 border border-slate-200/80 p-4 text-sm text-slate-700 leading-relaxed">
                  Confidence component breakdown is calculated when using the{' '}
                  <strong className="text-slate-900">Confidence-Aware (E3)</strong> strategy.
                </div>
              )}
            </section>
          </div>
        </div>
      )}
    </div>
  )
}
