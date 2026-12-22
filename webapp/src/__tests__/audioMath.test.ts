import { describe, expect, it } from 'vitest'

import { degreeToFrequency, metronomeBeat, shiftDegree } from '../lib/audioMath'

describe('audio math', () => {
  it('computes a valid major scale degree frequency', () => {
    const f = degreeToFrequency(5, 0, 130.8, 'Just Intonation', 0)
    expect(f).toBeGreaterThan(190)
    expect(f).toBeLessThan(200)
  })

  it.each([[44100, 113], [48000, 120], [96000, 159]])('keeps the beat at %i Hz and %i BPM', (sr, bpm) => {
    const { samples, playbackRate } = metronomeBeat(sr, bpm)
    expect(samples.length / playbackRate / sr).toBeCloseTo(60 / bpm, 10)
    expect(samples.some(v => v > 0.1)).toBe(true)
    expect(samples.subarray(Math.round(sr * 0.03)).every(v => v === 0)).toBe(true)
  })

  it('wraps degree shift across octaves', () => {
    expect(shiftDegree(7, 1)).toEqual({ degree: 1, octaveShift: 1 })
    expect(shiftDegree(1, -1)).toEqual({ degree: 7, octaveShift: -1 })
  })
})
