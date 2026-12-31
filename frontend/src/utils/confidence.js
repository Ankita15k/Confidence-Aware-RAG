export function getConfidenceMeta(score, abstained = false) {
  if (abstained) {
    return {
      label: 'Insufficient Evidence',
      ring: '#e11d48',
      track: '#ffe4e6',
      badge: 'bg-rose-50 text-rose-700 ring-rose-200',
      bar: 'bg-rose-500',
    }
  }
  if (score >= 0.65) {
    return {
      label: 'High Indicator',
      ring: '#059669',
      track: '#d1fae5',
      badge: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
      bar: 'bg-emerald-500',
    }
  }
  if (score >= 0.4) {
    return {
      label: 'Medium Indicator',
      ring: '#d97706',
      track: '#fef3c7',
      badge: 'bg-amber-50 text-amber-700 ring-amber-200',
      bar: 'bg-amber-500',
    }
  }
  return {
    label: 'Low Indicator',
    ring: '#e11d48',
    track: '#ffe4e6',
    badge: 'bg-rose-50 text-rose-700 ring-rose-200',
    bar: 'bg-rose-500',
  }
}
