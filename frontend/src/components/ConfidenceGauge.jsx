import { getConfidenceMeta } from '../utils/confidence'

export default function ConfidenceGauge({ score = 0, abstained = false, size = 112 }) {
  const clamped = Math.max(0, Math.min(1, Number(score) || 0))
  const meta = getConfidenceMeta(clamped, abstained)
  const stroke = 9
  const radius = (size - stroke) / 2
  const circumference = 2 * Math.PI * radius
  const offset = circumference * (1 - clamped)

  return (
    <div className="relative inline-flex items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={meta.track}
          strokeWidth={stroke}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={meta.ring}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          className="transition-all duration-700 ease-out"
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
          {clamped.toFixed(2)}
        </span>
        <span className="text-[10px] font-medium uppercase tracking-wider text-slate-500">
          Score
        </span>
      </div>
    </div>
  )
}
