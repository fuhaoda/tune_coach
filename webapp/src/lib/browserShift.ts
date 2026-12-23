import { degreeToFrequency, shiftDegree } from './audioMath'
import { median, pitchPosition, type Scale } from './browserPitch'

export function shiftRatio(pitches: number[], scale: Scale, steps: number) {
  if (!steps) return 1
  if (!pitches.length) return 2 ** (steps / 6)
  const base = median(pitches)
  const position = Math.round(pitchPosition(base, scale))
  const octave = Math.floor(position / 7) - 1
  const { degree, octaveShift } = shiftDegree(position - 7 * (octave + 1) + 1, steps)
  return degreeToFrequency(degree, octave + octaveShift, scale.doHz, scale.tuning, scale.keySemitone) / base
}

// Windowed sinc interpolation, including a low-pass filter when shifting up.
function resample(input: Float32Array, ratio: number) {
  const cutoff = Math.min(1, 1 / ratio)
  const phases = 256
  const radius = 8
  const table = new Float32Array(phases * radius * 2)
  for (let p = 0; p < phases; p++) {
    let norm = 0
    const offset = p * radius * 2
    for (let j = 0; j < 2 * radius; j++) {
      const t = Math.PI * (j - radius + 1 - p / phases)
      const sinc = t ? Math.sin(cutoff * t) / t : cutoff
      const weight = sinc * (1 + Math.cos(t / radius))
      table[offset + j] = weight
      norm += weight
    }
    for (let j = 0; j < 2 * radius; j++) table[offset + j] /= norm
  }
  const output = new Float32Array(Math.ceil(input.length / ratio))
  for (let i = 0; i < output.length; i++) {
    const x = i * ratio
    const start = Math.floor(x) - radius + 1
    const offset = Math.floor((x - Math.floor(x)) * phases) * 2 * radius
    let value = 0
    for (let j = Math.max(0, -start); j < Math.min(2 * radius, input.length - start); j++) {
      value += input[start + j] * table[offset + j]
    }
    output[i] = value
  }
  return output
}

// WSOLA: keep each grain close to its intended time but align its phase with
// the previous grain. Resampling sets pitch; overlapping restores the duration.
export function shiftAudio(audio: Float32Array, sampleRate: number, ratio: number) {
  if (!(ratio >= 0.5 && ratio <= 2)) throw new Error('Shift exceeds one octave')
  if (ratio === 1) return audio.slice()
  const source = resample(audio, ratio)
  const out = new Float32Array(audio.length)
  const hop = Math.round(sampleRate * 0.02)
  const radius = Math.ceil(sampleRate * 0.01 / ratio)
  const stride = Math.max(1, Math.round(sampleRate / 10000))
  const fade = Float32Array.from({ length: hop }, (_, i) => 0.5 - 0.5 * Math.cos(Math.PI * i / hop))
  out.set(source.subarray(0, Math.min(2 * hop, out.length)))
  for (let pos = hop; pos < out.length; pos += hop) {
    const expected = Math.round(pos / ratio)
    const length = Math.min(hop, out.length - pos)
    const low = Math.max(0, expected - radius)
    const high = Math.min(source.length - length, expected + radius)
    let best = Math.max(0, Math.min(high, expected))
    let score = -Infinity
    function compare(start: number) {
      let dot = 0
      let energy = 0
      for (let i = 0; i < length; i += stride) {
        const value = source[start + i]
        dot += value * out[pos + i]
        energy += value * value
      }
      const match = dot / Math.sqrt(energy + 1e-10) - 1e-5 * Math.abs(start - expected) / radius
      if (match > score) {
        best = start
        score = match
      }
    }
    for (let j = low; j <= high; j += stride) compare(j)
    const coarse = best
    for (let j = Math.max(low, coarse - stride); j <= Math.min(high, coarse + stride); j++) compare(j)
    for (let i = 0; i < length; i++) {
      out[pos + i] += ((source[best + i] ?? 0) - out[pos + i]) * fade[i]
    }
    if (pos + hop < out.length) {
      out.set(source.subarray(best + hop, best + hop + Math.min(hop, out.length - pos - hop)), pos + hop)
    }
  }
  const edge = Math.min(Math.round(sampleRate * 0.005), Math.floor(out.length / 2))
  for (let i = 0; i < edge; i++) {
    out[i] *= i / edge
    out[out.length - 1 - i] *= i / edge
  }
  return out
}
