import { useEffect, useRef, useState } from 'react'
import {
  UploadCloud,
  FileText,
  Trash2,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  Loader2,
  Eye,
  X,
  Database,
} from 'lucide-react'
import { getApiErrorMessage, ragApi } from '../api/client'

export default function DocumentsPage() {
  const [documents, setDocuments] = useState([])
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [indexing, setIndexing] = useState(false)
  const [deletingId, setDeletingId] = useState(null)
  const [dragActive, setDragActive] = useState(false)
  const [feedback, setFeedback] = useState(null)
  const [selectedDoc, setSelectedDoc] = useState(null)
  const [loadingChunks, setLoadingChunks] = useState(false)
  const fileInputRef = useRef(null)

  const loadDocuments = async () => {
    setLoading(true)
    try {
      const data = await ragApi.listDocuments()
      setDocuments(data.documents || [])
    } catch (error) {
      setFeedback({ type: 'error', text: getApiErrorMessage(error, 'Failed to load documents.') })
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    let active = true
    async function fetchInitial() {
      try {
        const data = await ragApi.listDocuments()
        if (active) setDocuments(data.documents || [])
      } catch (error) {
        if (active) {
          setFeedback({ type: 'error', text: getApiErrorMessage(error, 'Failed to load documents.') })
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

  const handleUpload = async (file) => {
    if (!file) return
    const ext = file.name.split('.').pop()?.toLowerCase()
    if (!['pdf', 'txt'].includes(ext)) {
      setFeedback({ type: 'error', text: 'Only PDF and TXT files are supported.' })
      return
    }
    if (file.size > 10 * 1024 * 1024) {
      setFeedback({ type: 'error', text: 'File exceeds the 10 MB upload limit.' })
      return
    }

    setUploading(true)
    setFeedback(null)
    try {
      const res = await ragApi.uploadDocument(file)
      setFeedback({
        type: 'success',
        text: `Uploaded "${res.document.original_filename}" (${res.processing_report.total_chunks} chunks). Click "Rebuild Index" to make it searchable.`,
      })
      await loadDocuments()
    } catch (error) {
      setFeedback({ type: 'error', text: getApiErrorMessage(error, 'Upload failed.') })
    } finally {
      setUploading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const handleRebuildIndex = async () => {
    setIndexing(true)
    setFeedback(null)
    try {
      const res = await ragApi.indexDocuments({ index_name: 'rag_index' })
      setFeedback({
        type: 'success',
        text: `FAISS index rebuilt successfully with ${res.indexed_chunks} vector(s).`,
      })
    } catch (error) {
      setFeedback({ type: 'error', text: getApiErrorMessage(error, 'Indexing failed.') })
    } finally {
      setIndexing(false)
    }
  }

  const handleDelete = async (doc) => {
    setDeletingId(doc.document_id)
    setFeedback(null)
    try {
      const res = await ragApi.deleteDocument(doc.document_id)
      setFeedback({
        type: 'success',
        text: `Deleted "${doc.original_filename}" and rebuilt FAISS index (${res.index?.indexed_chunks ?? 0} vectors remaining).`,
      })
      if (selectedDoc?.document?.document_id === doc.document_id) {
        setSelectedDoc(null)
      }
      await loadDocuments()
    } catch (error) {
      setFeedback({ type: 'error', text: getApiErrorMessage(error, 'Delete failed.') })
    } finally {
      setDeletingId(null)
    }
  }

  const handleInspect = async (documentId) => {
    setLoadingChunks(true)
    setSelectedDoc({ loading: true })
    try {
      const data = await ragApi.getDocument(documentId)
      setSelectedDoc(data)
    } catch (error) {
      setSelectedDoc(null)
      setFeedback({ type: 'error', text: getApiErrorMessage(error, 'Could not load document chunks.') })
    } finally {
      setLoadingChunks(false)
    }
  }

  return (
    <div className="space-y-7">
      {/* Feedback banner */}
      {feedback && (
        <div
          className={`flex items-start gap-3 rounded-xl px-4 py-3.5 text-sm ring-1 ring-inset ${
            feedback.type === 'success'
              ? 'bg-emerald-50 text-emerald-900 ring-emerald-200'
              : 'bg-rose-50 text-rose-900 ring-rose-200'
          }`}
        >
          {feedback.type === 'success' ? (
            <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0 mt-0.5" />
          ) : (
            <AlertCircle className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
          )}
          <span className="flex-1 leading-relaxed">{feedback.text}</span>
          <button
            onClick={() => setFeedback(null)}
            className="text-slate-500 hover:text-slate-700"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Upload Dropzone */}
      <section
        onDragOver={(e) => {
          e.preventDefault()
          setDragActive(true)
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragActive(false)
          const file = e.dataTransfer.files?.[0]
          handleUpload(file)
        }}
        className={`rounded-2xl border-2 border-dashed p-9 text-center transition-all ${
          dragActive
            ? 'border-indigo-500 bg-indigo-50/70'
            : 'border-slate-300 bg-white hover:border-indigo-400'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.txt"
          className="hidden"
          onChange={(e) => handleUpload(e.target.files?.[0])}
        />
        <div className="mx-auto mb-4 flex h-13 w-13 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-600 ring-1 ring-inset ring-indigo-100">
          {uploading ? (
            <Loader2 className="w-6 h-6 animate-spin" />
          ) : (
            <UploadCloud className="w-6 h-6" />
          )}
        </div>
        <h2 className="text-base font-semibold text-slate-900">
          {uploading ? 'Processing document...' : 'Upload PDF or TXT Document'}
        </h2>
        <p className="mt-1.5 text-sm text-slate-600">
          Drag and drop a file here, or click to browse (max 10 MB per document).
        </p>
        <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
          <button
            type="button"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition-colors"
          >
            <UploadCloud className="w-4 h-4" />
            Choose File
          </button>
          <button
            type="button"
            disabled={indexing || documents.length === 0}
            onClick={handleRebuildIndex}
            className="inline-flex items-center gap-2 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:opacity-50 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition-colors"
          >
            {indexing ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Database className="w-4 h-4" />
            )}
            {indexing ? 'Indexing...' : 'Rebuild FAISS Index'}
          </button>
        </div>
      </section>

      {/* Documents Table */}
      <section className="rounded-2xl bg-white border border-slate-200/90 shadow-xs overflow-hidden">
        <div className="px-6 py-4.5 border-b border-slate-200/80 flex items-center justify-between">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              Stored Documents ({documents.length})
            </h3>
            <p className="text-sm text-slate-600 mt-0.5">
              Deleting a document removes its chunks and rebuilds the active FAISS index.
            </p>
          </div>
          <button
            type="button"
            onClick={loadDocuments}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-200 px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 transition-colors"
          >
            <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>

        {loading ? (
          <div className="p-12 text-center text-sm text-slate-600">
            <Loader2 className="w-6 h-6 animate-spin mx-auto mb-2.5 text-indigo-500" />
            Loading documents...
          </div>
        ) : documents.length === 0 ? (
          <div className="p-14 text-center">
            <FileText className="w-9 h-9 text-slate-300 mx-auto mb-3" />
            <p className="text-base font-medium text-slate-800">No documents uploaded yet</p>
            <p className="text-sm text-slate-600 mt-1">
              Upload a PDF or TXT file above to begin indexing and querying.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="bg-slate-50 text-xs font-semibold uppercase tracking-wider text-slate-600 border-b border-slate-200/80">
                  <th className="px-6 py-3.5">Document</th>
                  <th className="px-6 py-3.5">Type</th>
                  <th className="px-6 py-3.5">Pages</th>
                  <th className="px-6 py-3.5">Chunks</th>
                  <th className="px-6 py-3.5">Status</th>
                  <th className="px-6 py-3.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-sm">
                {documents.map((doc) => (
                  <tr key={doc.document_id} className="hover:bg-slate-50/80 transition-colors">
                    <td className="px-6 py-4">
                      <div className="flex items-center gap-3">
                        <span className="p-2.5 rounded-xl bg-slate-100 text-slate-600">
                          <FileText className="w-4 h-4" />
                        </span>
                        <div className="min-w-0">
                          <p className="font-semibold text-slate-900 truncate max-w-xs">
                            {doc.original_filename}
                          </p>
                          <p className="text-xs font-mono text-slate-500 truncate max-w-xs">
                            {doc.document_id}
                          </p>
                        </div>
                      </div>
                    </td>
                    <td className="px-6 py-4">
                      <span className="inline-flex rounded-md bg-slate-100 px-2.5 py-1 text-xs font-semibold uppercase text-slate-700">
                        {doc.file_type}
                      </span>
                    </td>
                    <td className="px-6 py-4 tabular-nums text-slate-700 font-medium">{doc.page_count}</td>
                    <td className="px-6 py-4 tabular-nums text-slate-700 font-medium">{doc.total_chunks}</td>
                    <td className="px-6 py-4">
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700 ring-1 ring-inset ring-emerald-200">
                        {doc.status}
                      </span>
                    </td>
                    <td className="px-6 py-4">
                      <div className="flex items-center justify-end gap-2.5">
                        <button
                          type="button"
                          onClick={() => handleInspect(doc.document_id)}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 transition-colors"
                        >
                          <Eye className="w-3.5 h-3.5" />
                          Chunks
                        </button>
                        <button
                          type="button"
                          disabled={deletingId === doc.document_id}
                          onClick={() => handleDelete(doc)}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100 disabled:opacity-50 transition-colors"
                        >
                          {deletingId === doc.document_id ? (
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          ) : (
                            <Trash2 className="w-3.5 h-3.5" />
                          )}
                          Delete
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Chunk Inspector Modal */}
      {selectedDoc && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 backdrop-blur-xs p-5"
          onClick={() => setSelectedDoc(null)}
        >
          <div
            className="w-full max-w-2xl max-h-[82vh] flex flex-col rounded-2xl bg-white shadow-2xl border border-slate-200 overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-6 py-4.5 border-b border-slate-200 flex items-center justify-between">
              <div>
                <h4 className="text-base font-semibold text-slate-900">
                  {selectedDoc.document?.original_filename || 'Document Chunks'}
                </h4>
                <p className="text-sm text-slate-600">
                  {selectedDoc.chunks ? `${selectedDoc.chunks.length} extracted chunk(s)` : 'Loading...'}
                </p>
              </div>
              <button
                onClick={() => setSelectedDoc(null)}
                className="p-2 rounded-lg text-slate-500 hover:text-slate-800 hover:bg-slate-100"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="p-6 overflow-y-auto space-y-4">
              {loadingChunks ? (
                <div className="py-12 text-center text-sm text-slate-600">
                  <Loader2 className="w-6 h-6 animate-spin mx-auto mb-2.5 text-indigo-500" />
                  Loading chunks...
                </div>
              ) : (
                (selectedDoc.chunks || []).map((chunk) => (
                  <div
                    key={chunk.chunk_id}
                    className="rounded-xl bg-slate-50 border border-slate-200/80 p-4"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5 text-xs text-slate-600">
                      <span className="font-mono font-semibold text-indigo-700">
                        {chunk.chunk_id}
                      </span>
                      <span>
                        Page {chunk.page_number} • {chunk.word_count} words
                      </span>
                    </div>
                    <p className="text-sm text-slate-700 leading-relaxed whitespace-pre-wrap">
                      {chunk.text}
                    </p>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
