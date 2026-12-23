import { degreeToFrequency, type Tuning } from './audioMath'

export type Scale = { doHz: number; tuning: Tuning; keySemitone: number }

export function median(values: number[]): number {
  const sorted = values.slice().sort((a, b) => a - b)
  const i = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[i] : (sorted[i - 1] + sorted[i]) / 2
}

// Express pitch in fractional scale degrees. Middle 1 sits at y=7.
export function pitchPosition(hz: number, scale: Scale): number {
  const { doHz, tuning, keySemitone } = scale
  const tonic = degreeToFrequency(1, 0, doHz, tuning, keySemitone)
  const octave = Math.floor(Math.log2(hz / tonic))
  const pitch = hz / 2 ** octave
  let lower = tonic
  for (let i = 1; i <= 7; i++) {
    const upper = i === 7 ? 2 * tonic : degreeToFrequency(i + 1, 0, doHz, tuning, keySemitone)
    if (pitch <= upper) {
      return (octave + 1) * 7 + i - 1 + Math.log(pitch / lower) / Math.log(upper / lower)
    }
    lower = upper
  }
  return (octave + 2) * 7
}

// Keep the original samples and sample clock. Only the correlation calculation
// uses a smaller window of block averages, with the exact effective sample rate.
export class PitchDetector {
  private readonly stride: number
  private readonly rate: number
  private readonly buffer: Float32Array
  private readonly signal: Float64Array
  private readonly correlation: Float64Array
  private filled = 0
  private recent: number[] = []

  constructor(sampleRate: number) {
    this.stride = Math.max(1, Math.round(sampleRate / 12000))
    this.rate = sampleRate / this.stride
    this.signal = new Float64Array(Math.ceil(this.rate * 0.048))
    this.buffer = new Float32Array(this.signal.length * this.stride)
    this.correlation = new Float64Array(Math.ceil(this.rate / 58) + 2)
  }

  reset() {
    this.filled = 0
    this.recent = []
  }

  process(block: Float32Array) {
    let energy = 0
    for (let i = 0; i < block.length; i++) energy += block[i] * block[i]
    const rms = Math.sqrt(energy / block.length)
    // A quiet onset or a dip between vowels shouldn't discard the previous
    // 48 ms. Keep a continuous window but require clearer periodicity at low
    // levels, and suppress silent frames immediately.
    if (rms < 0.002) {
      this.reset()
      return { rms, hz: null }
    }
    const n = Math.min(block.length, this.buffer.length)
    this.buffer.copyWithin(0, n)
    this.buffer.set(block.subarray(block.length - n), this.buffer.length - n)
    this.filled = Math.min(this.filled + n, this.buffer.length)
    if (this.filled < this.buffer.length) return { rms, hz: null }
    const hz = rms < 0.0075 ? null : this.detect(rms < 0.015 ? 0.85 : 0.55)
    if (hz === null) {
      this.recent = []
      return { rms, hz }
    }
    this.recent.push(hz)
    if (this.recent.length > 3) this.recent.shift()
    return { rms, hz: median(this.recent) }
  }

  private detect(minConfidence: number): number | null {
    const x = this.signal
    let mean = 0
    for (let i = 0, j = 0; i < x.length; i++) {
      let sum = 0
      for (let k = 0; k < this.stride; k++) sum += this.buffer[j++]
      x[i] = sum
      mean += sum
    }
    mean /= x.length
    for (let i = 0; i < x.length; i++) x[i] -= mean

    // Normalized cross-correlation over a constant overlap. Weighting every
    // lag equally prevents a systematic sharp bias on low notes.
    const r = this.correlation
    const lo = Math.floor(this.rate / 1000)
    const start = r.length - 1
    let energy = 0
    for (let i = start; i < x.length; i++) energy += x[i] * x[i]
    if (energy < 1e-8) return null
    for (let lag = lo - 1; lag < r.length; lag++) {
      let dot = 0
      let other = 0
      for (let i = start; i < x.length; i++) {
        const prev = x[i - lag]
        dot += prev * x[i]
        other += prev * prev
      }
      r[lag] = dot / Math.sqrt(energy * other + 1e-20)
    }
    let best = 0
    for (let i = lo; i < r.length - 1; i++) {
      if (r[i] > r[i - 1] && r[i] >= r[i + 1]) best = Math.max(best, r[i])
    }
    if (best < minConfidence) return null
    for (let i = lo; i < r.length - 1; i++) {
      if (r[i] < best * 0.94 || r[i] <= r[i - 1] || r[i] < r[i + 1]) continue
      const shift = (r[i - 1] - r[i + 1]) / (2 * (r[i - 1] - 2 * r[i] + r[i + 1]))
      // At high pitches a fraction of one decimated sample matters. Refine
      // just the winning peak at the original rate instead of scanning it all.
      const lag = Math.round((i + shift) * this.stride)
      const a = this.fullRateCorrelation(lag - 1)
      const b = this.fullRateCorrelation(lag)
      const c = this.fullRateCorrelation(lag + 1)
      const delta = b > a && b > c ? (a - c) / (2 * (a - 2 * b + c)) : 0
      const hz = this.rate * this.stride / (lag + delta)
      return hz >= 58 && hz <= 1000 ? hz : null
    }
    return null
  }

  private fullRateCorrelation(lag: number) {
    let dot = 0
    let energy = 0
    const x = this.buffer
    for (let i = (this.correlation.length - 1) * this.stride; i < x.length; i++) {
      const prev = x[i - lag]
      dot += prev * x[i]
      energy += prev * prev
    }
    return dot / Math.sqrt(energy + 1e-20)
  }
}

type Observation = { t: number; hz: number; rms: number }

function calibrationBase(samples: Observation[], keySemitone: number, hop: number) {
  let score = 0
  let best: number | null = null
  for (let i = 0; i < samples.length; i++) {
    const pitches: number[] = []
    let strength = 0
    for (let j = i; j < samples.length && samples[j].t - samples[i].t < 1; j++) {
      pitches.push(samples[j].hz)
      strength += samples[j].rms
    }
    if (pitches.length * hop < 0.5 || strength <= score) continue
    const center = median(pitches)
    if (median(pitches.map(hz => Math.abs(12 * Math.log2(hz / center)))) > 0.45) continue
    score = strength
    best = center / 2 ** (keySemitone / 12)
  }
  return best !== null && best >= 50 && best <= 800 ? best : null
}

export class BrowserPitch {
  private detector: PitchDetector
  private samples = 0
  private calibration: { end: number; readings: Observation[] } | null = null
  private previous: number | null = null
  private candidate: number | null = null

  constructor(private sampleRate: number) {
    this.detector = new PitchDetector(sampleRate)
  }

  reset() {
    this.detector.reset()
    this.candidate = this.previous = null
    this.calibration = null
  }

  calibrate() {
    this.reset()
    this.calibration = { end: this.samples + 4 * this.sampleRate, readings: [] }
  }

  process(block: Float32Array, scale: Scale) {
    this.samples += block.length
    const t = this.samples / this.sampleRate
    const { rms, hz } = this.detector.process(block)
    if (this.calibration) {
      const { readings, end } = this.calibration
      if (hz && rms >= 0.021) readings.push({ t, rms, hz })
      if (this.samples >= end) {
        this.calibration = null
        const base = calibrationBase(readings, scale.keySemitone, block.length / this.sampleRate)
        return base === null
          ? { type: 'error', message: 'Calibration failed. Previous base C kept.' }
          : { type: 'calibration_done', doHz: base }
      }
    }
    const centY = hz ? pitchPosition(hz, scale) : null
    const note = centY === null ? null : Math.round(centY)
    const y = note !== null && note >= 0 && note <= 20 ? note : null
    if (this.previous === null || y === null || this.candidate === y) this.previous = y
    this.candidate = y
    return { type: 'pitch_update', t, rms, hz, voiced: hz !== null, centY, y: this.previous }
  }
}
