import { useEffect, useState } from 'react'
import { Link, useOutletContext } from 'react-router-dom'
import {
  FileText,
  Layers,
  FlaskConical,
  ShieldCheck,
  ArrowRight,
  Sparkles,
  Scale,
  Gauge,
  Activity,
  CheckCircle2,
  AlertCircle,
} from 'lucide-react'
import { ragApi } from '../api/client'

const STRATEGIES = [
  {
    id: 'E1',
    name: 'Traditional RAG',
    desc: 'Standard fixed top-K semantic retrieval passed directly to the generator without an evidence acceptance gate.',
    accent: 'text-slate-700 bg-slate-100 ring-slate-200',
    icon: Layers,
  },
  {
    id: 'E2',
    name: 'Threshold RAG',
    desc: 'Filters retrieved chunks using a fixed cosine similarity threshold, abstaining when no passage clears the bar.',
    accent: 'text-amber-700 bg-amber-50 ring-amber-200',
    icon: Scale,
  },
  {
    id: 'E3',
    name: 'Confidence-Aware RAG',
    desc: 'Evaluates 5 evidence indicators (S, R, A, C, Q), expands retrieval adaptively, and abstains if insufficient.',
    accent: 'text-indigo-700 bg-indigo-50 ring-indigo-200',
    icon: ShieldCheck,
  },
]

const INDICATORS = [
  { code: 'S', label: 'Semantic Similarity', desc: 'Query–passage cosine proximity' },
  { code: 'R', label: 'Evidence Relevance', desc: 'Cross-encoder answerability signal' },
  { code: 'A', label: 'Evidence Agreement', desc: 'Consensus across unique passages' },
  { code: 'C', label: 'Evidence Coverage', desc: 'Support for required question facets' },
  { code: 'Q', label: 'Retrieval Stability', desc: 'Consistency across query variants' },
]

export default function DashboardPage() {
  const { apiOnline } = useOutletContext()
  const [stats, setStats] = useState({ docs: 0, chunks: 0, experiments: 0 })
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let active = true
    async function load() {
      try {
        const [docsRes, expRes] = await Promise.all([
          ragApi.listDocuments(),
          ragApi.listExperiments(),
        ])
        if (!active) return
        const docs = docsRes.documents || []
        const totalChunks = docs.reduce((sum, d) => sum + (Number(d.total_chunks) || 0), 0)
        setStats({
          docs: docs.length,
          chunks: totalChunks,
          experiments: (expRes.experiments || []).length,
        })
      } catch {
        if (active) setStats({ docs: 0, chunks: 0, experiments: 0 })
      } finally {
        if (active) setLoading(false)
      }
    }
    load()
    return () => {
      active = false
    }
  }, [])

  const kpis = [
    {
      label: 'Uploaded Documents',
      value: loading ? '—' : stats.docs,
      icon: FileText,
      color: 'text-indigo-600 bg-indigo-50 ring-indigo-100',
    },
    {
      label: 'Indexed Text Chunks',
      value: loading ? '—' : stats.chunks,
      icon: Layers,
      color: 'text-violet-600 bg-violet-50 ring-violet-100',
    },
    {
      label: 'Recorded Experiments',
      value: loading ? '—' : stats.experiments,
      icon: FlaskConical,
      color: 'text-sky-600 bg-sky-50 ring-sky-100',
    },
    {
      label: 'System Health',
      value: apiOnline === true ? 'Online' : apiOnline === false ? 'Offline' : '...',
      icon: apiOnline === false ? AlertCircle : CheckCircle2,
      color:
        apiOnline === true
          ? 'text-emerald-600 bg-emerald-50 ring-emerald-100'
          : apiOnline === false
          ? 'text-rose-600 bg-rose-50 ring-rose-100'
          : 'text-slate-600 bg-slate-100 ring-slate-200',
    },
  ]

  return (
    <div className="space-y-7">
      {/* Hero Banner */}
      <section className="relative overflow-hidden rounded-2xl bg-gradient-to-br from-[#0B1120] via-slate-900 to-indigo-950 p-7 sm:p-8 text-white shadow-sm">
        <div className="absolute -right-16 -top-16 h-64 w-64 rounded-full bg-indigo-500/20 blur-3xl pointer-events-none" />
        <div className="absolute -bottom-20 left-1/3 h-56 w-56 rounded-full bg-violet-500/15 blur-3xl pointer-events-none" />

        <div className="relative z-10 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-6">
          <div className="max-w-2xl">
            <span className="inline-flex items-center gap-2 rounded-full bg-white/10 px-3.5 py-1.5 text-xs font-medium text-indigo-100 ring-1 ring-inset ring-white/20 mb-4">
              <Gauge className="w-4 h-4" />
              Evidence-First Question Answering
            </span>
            <h2 className="text-2xl sm:text-3xl font-bold tracking-tight">
              Confidence-Aware RAG Studio
            </h2>
            <p className="mt-3 text-[15px] text-slate-200 leading-relaxed">
              Evaluate retrieved evidence before generation using five quality indicators,
              bounded adaptive retrieval, explicit abstention, and verifiable source citations.
            </p>
          </div>
          <div className="flex flex-wrap gap-3 shrink-0">
            <Link
              to="/query"
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-500 hover:bg-indigo-400 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-950/40 transition-colors"
            >
              <Sparkles className="w-4 h-4" />
              Ask a Question
            </Link>
            <Link
              to="/documents"
              className="inline-flex items-center gap-2 rounded-xl bg-white/10 hover:bg-white/15 px-5 py-2.5 text-sm font-semibold text-white ring-1 ring-inset ring-white/20 transition-colors"
            >
              Manage Documents
              <ArrowRight className="w-4 h-4" />
            </Link>
          </div>
        </div>
      </section>

      {/* KPI Grid */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
        {kpis.map(({ label, value, icon: Icon, color }) => (
          <div
            key={label}
            className="rounded-2xl bg-white border border-slate-200/90 p-6 shadow-xs hover:border-slate-300 transition-colors"
          >
            <div className="flex items-center justify-between mb-3.5">
              <span className="text-sm font-medium text-slate-600">{label}</span>
              <span className={`p-2.5 rounded-xl ring-1 ring-inset ${color}`}>
                <Icon className="w-5 h-5" />
              </span>
            </div>
            <p className="text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
              {value}
            </p>
          </div>
        ))}
      </section>

      {/* Retrieval Strategies */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Comparative Retrieval Strategies
            </h3>
            <p className="text-sm text-slate-600 mt-0.5">
              All three strategies share the same corpus, embeddings, and evaluation harness.
            </p>
          </div>
          <Link
            to="/experiments"
            className="text-sm font-medium text-indigo-600 hover:text-indigo-700 inline-flex items-center gap-1.5"
          >
            Open Research Lab
            <ArrowRight className="w-4 h-4" />
          </Link>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {STRATEGIES.map(({ id, name, desc, accent, icon: Icon }) => (
            <div
              key={id}
              className="rounded-2xl bg-white border border-slate-200/90 p-6 shadow-xs hover:shadow-sm transition-all flex flex-col justify-between"
            >
              <div>
                <div className="flex items-center justify-between mb-3.5">
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-3 py-1 text-xs font-semibold ring-1 ring-inset ${accent}`}
                  >
                    {id}
                  </span>
                  <Icon className="w-5 h-5 text-slate-400" />
                </div>
                <h4 className="text-base font-semibold text-slate-900">{name}</h4>
                <p className="mt-2 text-sm text-slate-600 leading-relaxed">{desc}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Five Indicators Strip */}
      <section className="rounded-2xl bg-white border border-slate-200/90 p-6 shadow-xs">
        <div className="flex items-center gap-2.5 mb-4">
          <Activity className="w-5 h-5 text-indigo-600" />
          <h3 className="text-base font-semibold text-slate-900">
            Five-Indicator Composite Confidence Model
          </h3>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
          {INDICATORS.map(({ code, label, desc }) => (
            <div
              key={code}
              className="rounded-xl bg-slate-50 border border-slate-200/80 p-4"
            >
              <div className="flex items-center gap-2.5 mb-2">
                <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-indigo-600 text-xs font-bold text-white">
                  {code}
                </span>
                <span className="text-sm font-semibold text-slate-900 leading-tight">
                  {label}
                </span>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
