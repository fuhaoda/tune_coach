import { describe, expect, it } from 'vitest'
import { BrowserPitch, PitchDetector, median, pitchPosition, type Scale } from '../lib/browserPitch'
import { shiftAudio, shiftRatio } from '../lib/browserShift'

const scale: Scale = { doHz: 130.8, tuning: 'Just Intonation', keySemitone: 0 }

function tone(rate: number, hz: number, seconds: number) {
  return Float32Array.from({ length: Math.round(rate * seconds) }, (_, i) => {
    const t = 2 * Math.PI * hz * i / rate
    return 0.2 * (Math.sin(t) + 0.5 * Math.sin(2 * t) + 0.25 * Math.sin(3 * t))
  })
}

function track(audio: Float32Array, rate: number) {
  const detector = new PitchDetector(rate)
  const frequencies: number[] = []
  const hop = Math.round(rate / 48000 * 4) * 128
  let first = Infinity
  for (let i = 0; i + hop <= audio.length; i += hop) {
    const { hz } = detector.process(audio.subarray(i, i + hop))
    if (hz) {
      first = Math.min(first, (i + hop) / rate)
      frequencies.push(hz)
    }
  }
  return { first, frequencies }
}

describe('on-device live audio', () => {
  it.each([44100, 48000, 96000])('tracks at %i Hz without a server or sample-rate drift', rate => {
    for (const hz of [65.4, 73.575, 130.8, 146.82, 220, 261.6, 440, 880]) {
      const { first, frequencies } = track(tone(rate, hz, 0.35), rate)
      expect(first).toBeLessThan(0.065)
      expect(Math.abs(1200 * Math.log2(median(frequencies) / hz))).toBeLessThan(1)
    }
    const session = new BrowserPitch(rate)
    const block = new Float32Array(512)
    for (let i = 1; i <= 1000; i++) {
      const result = session.process(block, scale)
      expect(result.t).toBe(i * block.length / rate)
      expect(result.hz).toBeNull()
    }
  })

  it('detects a quiet onset and ignores a brief dip without refilling the full window', () => {
    const detector = new PitchDetector(48000)
    const audio = tone(48000, 130.8, 0.2).map(x => x * 0.065)
    const frames = Array.from({ length: 12 }, (_, i) => audio.subarray(i * 512, (i + 1) * 512))
    const readings = frames.map((frame, i) => detector.process(i === 7 ? frame.map(x => 0.6 * x) : frame))
    expect(readings[4].hz).toBeCloseTo(130.8, 1)
    expect(readings[8].hz).toBeCloseTo(130.8, 0)
    expect(detector.process(new Float32Array(512)).hz).toBeNull()
  })

  it('maps both tunings and excludes notes outside the chart', () => {
    expect(Math.round(pitchPosition(169, scale))).toBe(10)
    expect(Math.round(pitchPosition(169, { ...scale, tuning: 'Equal Temperament' }))).toBe(9)
    const session = new BrowserPitch(48000)
    expect(session.process(tone(48000, 660, 0.1), scale).y).toBeNull()
  })

  it('keeps Base C when the D tonic is sung and reports a failed silent calibration', () => {
    const session = new BrowserPitch(48000)
    const key = { ...scale, keySemitone: 2 }
    for (const hz of [130.8 * 2 ** (2 / 12), 0]) {
      session.calibrate()
      const audio = tone(48000, hz, 4)
      const events = []
      for (let i = 0; i < audio.length; i += 512) events.push(session.process(audio.subarray(i, i + 512), key))
      const last = events[events.length - 1]
      expect(last.type).toBe(hz ? 'calibration_done' : 'error')
      if (hz) expect(last.doHz).toBeCloseTo(130.8, 2)
      else expect(last.doHz).toBeUndefined()
    }
  })

  it('rejects silence and does not invent a note from unvoiced noise', () => {
    let seed = 13
    const noise = Float32Array.from({ length: 24000 }, () => {
      seed = (seed * 16807) % 2147483647
      return 0.2 * (seed / 2147483647 - 0.5)
    })
    expect(track(noise, 48000).frequencies).toHaveLength(0)
  })
})

describe('on-device playback', () => {
  it.each([1, -1, 5, -5])('shifts %i degrees and keeps the original length', steps => {
    const input = tone(48000, 130.8, 0.3)
    const ratio = shiftRatio([130.8], scale, steps)
    const output = shiftAudio(input, 48000, ratio)
    expect(output.length).toBe(input.length)
    expect(output.every(Number.isFinite)).toBe(true)
    expect(median(track(output, 48000).frequencies)).toBeCloseTo(130.8 * ratio, 0)
  })
  it('wraps to the previous octave, handles silence and rejects extreme ratios', () => {
    expect(shiftRatio([130.8], scale, -1)).toBeCloseTo(15 / 16)
    expect(shiftRatio([130.8], scale, 1)).toBeCloseTo(9 / 8)
    expect(shiftAudio(new Float32Array(512), 44100, 1.25).every(x => x === 0)).toBe(true)
    expect(() => shiftAudio(new Float32Array(0), 48000, Infinity)).toThrow()
  })
})
