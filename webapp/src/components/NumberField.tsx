import { useEffect, useState } from 'react'

type Props = {
  value: number
  min: number
  max: number
  step?: number
  disabled?: boolean
  onCommit: (value: number) => void
}

// Keep intermediate values local so clearing the field never changes the tuning.
export default function NumberField({ value, min, max, step = 1, disabled, onCommit }: Props) {
  const [draft, setDraft] = useState(String(value))
  useEffect(() => setDraft(String(value)), [value])
  return (
    <input
      type="number"
      disabled={disabled}
      min={min}
      max={max}
      step={step}
      value={draft}
      onChange={(e) => setDraft(e.currentTarget.value)}
      onBlur={() => {
        const next = Number(draft)
        if (!draft.trim() || !Number.isFinite(next)) {
          setDraft(String(value))
          return
        }
        const valid = Math.min(max, Math.max(min, step === 1 ? Math.round(next) : next))
        setDraft(String(valid))
        if (valid !== value) onCommit(valid)
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') e.currentTarget.blur()
        if (e.key === 'Escape') setDraft(String(value))
      }}
    />
  )
}
