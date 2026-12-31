import { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import {
  LayoutDashboard,
  FileText,
  Sparkles,
  FlaskConical,
  ShieldCheck,
  Menu,
  X,
  Activity,
} from 'lucide-react'
import { ragApi } from '../api/client'

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/documents', label: 'Documents', icon: FileText },
  { to: '/query', label: 'Ask & Verify', icon: Sparkles },
  { to: '/experiments', label: 'Research Lab', icon: FlaskConical },
]

const PAGE_META = {
  '/': {
    title: 'Overview',
    subtitle: 'Confidence-aware evidence evaluation workspace',
  },
  '/documents': {
    title: 'Document Library',
    subtitle: 'Upload, inspect, delete, and index PDF / TXT sources into FAISS',
  },
  '/query': {
    title: 'Ask & Verify',
    subtitle: 'Compare retrieval strategies with live confidence & citation inspection',
  },
  '/experiments': {
    title: 'Research Lab',
    subtitle: 'Run reproducible E1 / E2 / E3 evaluations and inspect metrics',
  },
}

export default function Layout() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [apiOnline, setApiOnline] = useState(null)
  const location = useLocation()
  const meta = PAGE_META[location.pathname] || PAGE_META['/']

  useEffect(() => {
    let active = true
    const check = async () => {
      try {
        await ragApi.health()
        if (active) setApiOnline(true)
      } catch {
        if (active) setApiOnline(false)
      }
    }
    check()
    const timer = setInterval(check, 20000)
    return () => {
      active = false
      clearInterval(timer)
    }
  }, [])

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-950/60 backdrop-blur-xs lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Dark Slate Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-68 bg-[#0B1120] text-slate-200 flex flex-col transition-transform duration-200 ease-out lg:static lg:translate-x-0 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between px-6 h-18 border-b border-slate-800/80">
          <div className="flex items-center gap-3.5">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shadow-lg shadow-indigo-950/50">
              <ShieldCheck className="w-5 h-5 text-white" />
            </div>
            <div>
              <p className="text-[15px] font-semibold tracking-tight text-white leading-snug">
                ConfAware RAG
              </p>
              <p className="text-xs text-slate-400 leading-snug">
                Research Prototype
              </p>
            </div>
          </div>
          <button
            className="lg:hidden p-2 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav className="flex-1 px-4 py-6 space-y-1.5">
          <p className="px-3.5 mb-2.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
            Workspace
          </p>
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={() => setSidebarOpen(false)}
              className={({ isActive }) =>
                `group flex items-center gap-3.5 px-3.5 py-3 rounded-xl text-[15px] font-medium transition-all duration-150 ${
                  isActive
                    ? 'bg-indigo-600/25 text-white ring-1 ring-inset ring-indigo-500/40 shadow-xs'
                    : 'text-slate-300 hover:text-white hover:bg-slate-800/75'
                }`
              }
            >
              {({ isActive }) => (
                <>
                  <Icon
                    className={`w-5 h-5 transition-colors ${
                      isActive
                        ? 'text-indigo-400'
                        : 'text-slate-400 group-hover:text-slate-200'
                    }`}
                  />
                  <span>{label}</span>
                </>
              )}
            </NavLink>
          ))}
        </nav>

        {/* Backend status footer */}
        <div className="p-5 border-t border-slate-800/80">
          <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-4">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-sm font-medium text-slate-200 flex items-center gap-2">
                <Activity className="w-4 h-4 text-slate-400" />
                Backend API
              </span>
              <span
                className={`inline-flex items-center gap-1.5 text-xs font-semibold ${
                  apiOnline === true
                    ? 'text-emerald-400'
                    : apiOnline === false
                    ? 'text-rose-400'
                    : 'text-slate-400'
                }`}
              >
                <span
                  className={`w-2 h-2 rounded-full ${
                    apiOnline === true
                      ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]'
                      : apiOnline === false
                      ? 'bg-rose-400'
                      : 'bg-slate-500 animate-pulse'
                  }`}
                />
                {apiOnline === true ? 'Online' : apiOnline === false ? 'Offline' : 'Checking'}
              </span>
            </div>
            <p className="text-xs text-slate-400 font-mono truncate">
              FastAPI • /api
            </p>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-20 h-18 bg-white/90 backdrop-blur-md border-b border-slate-200/90 px-5 sm:px-7 lg:px-9 flex items-center justify-between">
          <div className="flex items-center gap-3.5 min-w-0">
            <button
              className="lg:hidden p-2 -ml-2 rounded-lg text-slate-600 hover:bg-slate-100"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="min-w-0">
              <h1 className="text-lg sm:text-xl font-semibold text-slate-900 tracking-tight truncate">
                {meta.title}
              </h1>
              <p className="text-sm text-slate-600 truncate hidden sm:block">
                {meta.subtitle}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span className="hidden md:inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-3.5 py-1.5 text-xs font-semibold text-indigo-700 ring-1 ring-inset ring-indigo-200/80">
              <ShieldCheck className="w-4 h-4" />
              SRS v1.0 Aligned
            </span>
          </div>
        </header>

        <main className="flex-1 px-5 sm:px-7 lg:px-9 py-7 max-w-7xl w-full mx-auto">
          <Outlet context={{ apiOnline }} />
        </main>
      </div>
    </div>
  )
}
