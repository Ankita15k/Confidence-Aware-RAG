import axios from 'axios'

const baseURL = import.meta.env.VITE_API_BASE_URL || '/api'

export const apiClient = axios.create({
  baseURL,
  timeout: 120000,
  headers: {
    'Content-Type': 'application/json',
  },
})

export function getApiErrorMessage(error, fallback = 'An unexpected error occurred.') {
  if (error?.response?.data?.detail) {
    const detail = error.response.data.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) {
      return detail.map((item) => item.msg || JSON.stringify(item)).join(' • ')
    }
  }
  if (error?.message === 'Network Error') {
    return 'Cannot reach the FastAPI backend. Ensure uvicorn is running on port 8000.'
  }
  return error?.message || fallback
}

export const ragApi = {
  async health() {
    const { data } = await apiClient.get('/health')
    return data
  },

  async listDocuments() {
    const { data } = await apiClient.get('/documents')
    return data
  },

  async getDocument(documentId) {
    const { data } = await apiClient.get(`/documents/${documentId}`)
    return data
  },

  async uploadDocument(file) {
    const formData = new FormData()
    formData.append('file', file)
    const { data } = await apiClient.post('/documents/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
    return data
  },

  async deleteDocument(documentId) {
    const { data } = await apiClient.delete(`/documents/${documentId}`)
    return data
  },

  async indexDocuments(payload = {}) {
    const { data } = await apiClient.post('/documents/index', payload)
    return data
  },

  async query(payload) {
    const { data } = await apiClient.post('/query', payload)
    return data
  },

  async listExperiments() {
    const { data } = await apiClient.get('/experiments')
    return data
  },

  async getExperiment(experimentId) {
    const { data } = await apiClient.get(`/experiments/${experimentId}`)
    return data
  },

  async runExperiment(payload) {
    const { data } = await apiClient.post('/experiments/run', payload)
    return data
  },
}
