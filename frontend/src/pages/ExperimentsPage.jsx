import { useEffect, useState } from 'react'
import {
  Play,
  Loader2,
  FlaskConical,
  AlertCircle,
  CheckCircle2,
  BarChart3,
  Clock,
} from 'lucide-react'
import { getApiErrorMessage, ragApi } from '../api/client'

const STRATEGY_COLORS = {
  traditional: { label: 'Traditional (E1)', bar: 'bg-slate-600', pill: 'bg-slate-100 text-slate-700' },
  threshold: { label: 'Threshold (E2)', bar: 'bg-amber-500', pill: 'bg-amber-50 text-amber-700' },
  confidence_aware: { label: 'Confidence-Aware (E3)', bar: 'bg-indigo-600', pill: 'bg-indigo-50 text-indigo-700' },
}

export default function ExperimentsPage() {
  const [experiments, setExperiments] = useState([])
  const [selected, setSelected] = useState(null)
  const [loading, setLoading] = useState(true)
  const [running, setRunning] = useState(false)
  const [feedback, setFeedback] = useState(null)

  const [name, setName] = useState('squad_val_eval')
  const [limit, setLimit] = useState(10)
  const [includeUnanswerable, setIncludeUnanswerable] = useState(true)
  const [enableGeneration, setEnableGeneration] = useState(false)

  const loadExperiments = async () => {
    setLoading(true)
    try {
      const data = await ragApi.listExperiments()
      const list = data.experiments || []
      setExperiments(list)
      if (!selected && list.length > 0) setSelected(list[0])
    } catch (error) {
      setFeedback({ type: 'error', text: getApiErrorMessage(error, 'Failed to load experiments.') })
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    let active = true
    async function fetchInitial() {
      try {
        const data = await ragApi.listExperiments()
        if (!active) return
        const list = data.experiments || []
        setExperiments(list)
        if (list.length > 0) setSelected(list[0])
      } catch (error) {
        if (active) {
          setFeedback({ type: 'error', text: getApiErrorMessage(error, 'Failed to load experiments.') })
        }
      } finally {
        if (active) setLoading(false)
      }
    }
    fetchInitial()
    return () => {
      active = false
    }
  }, [])

  const handleRun = async (e) => {
    e.preventDefault()
    setRunning(true)
    setFeedback(null)
    try {
      const res = await ragApi.runExperiment({
        experiment_name: name.trim() || 'evaluation_run',
        limit: Number(limit),
        include_unanswerable: includeUnanswerable,
        enable_generation: enableGeneration,
      })
      setFeedback({
        type: 'success',
        text: `Experiment "${res.experiment_name}" completed and saved to disk.`,
      })
      await loadExperiments()
      setSelected(res)
    } catch (error) {
      setFeedback({ type: 'error', text: getApiErrorMessage(error, 'Experiment run failed.') })
    } finally {
      setRunning(false)
    }
  }

  const metricsByStrategy = selected?.metrics || {}
  const strategies = Object.keys(metricsByStrategy)

  const chartMetrics = [
    { key: 'precision@5', label: 'Precision@5' },
    { key: 'recall@5', label: 'Recall@5' },
    { key: 'mrr', label: 'MRR' },
    { key: 'ndcg@5', label: 'NDCG@5' },
    { key: 'abstention_rate', label: 'Abstention Rate' },
  ].filter(({ key }) => strategies.some((s) => metricsByStrategy[s]?.[key] != null))

  return (
    <div className="space-y-6">
      {feedback && (
        <div
          className={`flex items-start gap-2.5 rounded-xl px-4 py-3 text-sm ring-1 ring-inset ${
            feedback.type === 'success'
              ? 'bg-emerald-50 text-emerald-800 ring-emerald-200'
              : 'bg-rose-50 text-rose-800 ring-rose-200'
          }`}
        >
          {feedback.type === 'success' ? (
            <CheckCircle2 className="w-4.5 h-4.5 shrink-0 mt-0.5 text-emerald-600" />
          ) : (
            <AlertCircle className="w-4.5 h-4.5 shrink-0 mt-0.5 text-rose-600" />
          )}
          <span>{feedback.text}</span>
        </div>
      )}

      {/* Run New Experiment Card */}
      <section className="rounded-2xl bg-white border border-slate-200/80 shadow-xs p-5 sm:p-6">
        <div className="flex items-center gap-2 mb-4">
          <FlaskConical className="w-4.5 h-4.5 text-indigo-600" />
          <h2 className="text-sm font-semibold text-slate-900">Run New Evaluation (E1 vs E2 vs E3)</h2>
        </div>

        <form onSubmit={handleRun} className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
          <div className="md:col-span-4 space-y-1">
            <label className="text-xs font-medium text-slate-600">Experiment Name</label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            />
          </div>

          <div className="md:col-span-2 space-y-1">
            <label className="text-xs font-medium text-slate-600">Record Limit</label>
            <input
              type="number"
              min={1}
              max={500}
              value={limit}
              onChange={(e) => setLimit(e.target.value)}
              className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm tabular-nums focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            />
          </div>

          <div className="md:col-span-4 flex flex-wrap gap-4 pb-2">
            <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={includeUnanswerable}
                onChange={(e) => setIncludeUnanswerable(e.target.checked)}
                className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
              />
              Include Unanswerable
            </label>
            <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={enableGeneration}
                onChange={(e) => setEnableGeneration(e.target.checked)}
                className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
              />
              Enable LLM Gen (EM/F1)
            </label>
          </div>

          <div className="md:col-span-2">
            <button
              type="submit"
              disabled={running}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 px-4 py-2 text-sm font-semibold text-white shadow-xs transition-colors"
            >
              {running ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Running...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" />
                  Run
                </>
              )}
            </button>
          </div>
        </form>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Saved Runs List */}
        <section className="rounded-2xl bg-white border border-slate-200/80 shadow-xs overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200/80">
            <h3 className="text-sm font-semibold text-slate-900">
              Recorded Runs ({experiments.length})
            </h3>
          </div>
          {loading ? (
            <div className="p-8 text-center text-xs text-slate-500">
              <Loader2 className="w-5 h-5 animate-spin mx-auto mb-2 text-indigo-500" />
              Loading runs...
            </div>
          ) : experiments.length === 0 ? (
            <div className="p-8 text-center text-xs text-slate-500">
              No experiment runs recorded yet. Launch one above.
            </div>
          ) : (
            <div className="divide-y divide-slate-100">
              {experiments.map((exp) => {
                const isSelected = selected?.experiment_id === exp.experiment_id
                return (
                  <button
                    key={exp.experiment_id}
                    type="button"
                    onClick={() => setSelected(exp)}
                    className={`w-full text-left px-5 py-3.5 transition-colors ${
                      isSelected ? 'bg-indigo-50/70' : 'hover:bg-slate-50'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-medium text-slate-900 truncate">
                        {exp.experiment_name}
                      </span>
                      <span className="rounded-full bg-emerald-50 text-emerald-700 px-2 py-0.5 text-[10px] font-semibold">
                        {exp.status}
                      </span>
                    </div>
                    <p className="text-[11px] font-mono text-slate-400 mt-0.5 truncate">
                      {exp.experiment_id}
                    </p>
                  </button>
                )
              })}
            </div>
          )}
        </section>

        {/* Selected Experiment Charts & Table */}
        <section className="lg:col-span-2 rounded-2xl bg-white border border-slate-200/80 shadow-xs p-5 sm:p-6 space-y-6">
          {!selected ? (
            <div className="py-12 text-center">
              <BarChart3 className="w-8 h-8 text-slate-300 mx-auto mb-2" />
              <p className="text-sm font-medium text-slate-700">Select an experiment run</p>
              <p className="text-xs text-slate-500 mt-1">
                Comparative strategy charts and metric tables will appear here.
              </p>
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
                <div>
                  <h3 className="text-base font-semibold text-slate-900">
                    {selected.experiment_name}
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Records: {selected.config?.evaluation_records ?? selected.config?.limit ?? '—'}
                    {selected.run_dir ? ` • Saved to ${selected.run_dir}` : ''}
                  </p>
                </div>
              </div>

              {/* Visual Bar Chart */}
              {chartMetrics.length > 0 && (
                <div className="space-y-4">
                  <div className="flex flex-wrap gap-3 text-[11px] font-medium">
                    {strategies.map((s) => (
                      <span key={s} className="inline-flex items-center gap-1.5 text-slate-700">
                        <span className={`w-2.5 h-2.5 rounded-xs ${STRATEGY_COLORS[s]?.bar || 'bg-slate-500'}`} />
                        {STRATEGY_COLORS[s]?.label || s}
                      </span>
                    ))}
                  </div>

                  <div className="space-y-4">
                    {chartMetrics.map(({ key, label }) => (
                      <div key={key} className="space-y-1.5">
                        <p className="text-xs font-semibold text-slate-800">{label}</p>
                        <div className="space-y-1.5">
                          {strategies.map((s) => {
                            const val = Number(metricsByStrategy[s]?.[key] ?? 0)
                            const pct = Math.max(0, Math.min(100, val * 100))
                            return (
                              <div key={s} className="flex items-center gap-3">
                                <span className="w-28 text-[11px] text-slate-500 truncate">
                                  {STRATEGY_COLORS[s]?.label || s}
                                </span>
                                <div className="flex-1 h-2.5 rounded-full bg-slate-100 overflow-hidden">
                                  <div
                                    className={`h-full rounded-full transition-all duration-500 ${STRATEGY_COLORS[s]?.bar || 'bg-slate-500'}`}
                                    style={{ width: `${pct}%` }}
                                  />
                                </div>
                                <span className="w-12 text-right text-xs font-semibold text-slate-900 tabular-nums">
                                  {val.toFixed(3)}
                                </span>
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Latency Comparison Table */}
              <div className="overflow-x-auto pt-2">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 uppercase tracking-wider text-[10px]">
                      <th className="py-2 pr-4">Strategy</th>
                      <th className="py-2 px-3">Abstention</th>
                      <th className="py-2 px-3">Mean Rounds</th>
                      <th className="py-2 pl-3 text-right">
                        <span className="inline-flex items-center gap-1">
                          <Clock className="w-3 h-3" /> Mean Latency
                        </span>
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {strategies.map((s) => {
                      const m = metricsByStrategy[s] || {}
                      return (
                        <tr key={s}>
                          <td className="py-2.5 pr-4">
                            <span className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-medium ${STRATEGY_COLORS[s]?.pill || 'bg-slate-100 text-slate-700'}`}>
                              {STRATEGY_COLORS[s]?.label || s}
                            </span>
                          </td>
                          <td className="py-2.5 px-3 font-medium text-slate-800">
                            {m.abstention_rate != null ? `${(m.abstention_rate * 100).toFixed(1)}%` : '—'}
                          </td>
                          <td className="py-2.5 px-3 text-slate-700">
                            {m.mean_retrieval_rounds != null ? m.mean_retrieval_rounds.toFixed(2) : '—'}
                          </td>
                          <td className="py-2.5 pl-3 text-right font-semibold text-slate-900">
                            {m.mean_latency_seconds != null ? `${(m.mean_latency_seconds * 1000).toFixed(1)} ms` : '—'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  )
}
