import { useCallback, useEffect, useRef, useState } from 'react'

import NumberField from './components/NumberField'
import PitchChart from './components/PitchChart'
import TouchPad from './components/TouchPad'
import { degreeToFrequency, metronomeBeat, type Tuning } from './lib/audioMath'
import { isVoiceActivity, shouldAutoPause } from './lib/idle'
import { resolveOctave } from './lib/keypad'
import { encodeWav } from './lib/wav'
import { BrowserPitch } from './lib/browserPitch'
import { localPlayback } from './lib/localPlayback'
import micProcessor from '../public/audio-worklet-processor.js?raw'

const onDevice = import.meta.env.MODE === 'pages'

type PitchPoint = {
  t: number
  y: number | null
  centY: number | null
  hz: number | null
}

type SavedClip = {
  id: number
  audio: Float32Array
  sampleRate: number
  points: PitchPoint[]
  duration: number
}

type ClipSlot = 'best' | 'current'

type PitchEvent = {
  type: string
  [key: string]: unknown
}

type Instrument = 'Piano' | 'Guitar'
type BrowserWindow = Window &
  typeof globalThis & {
    webkitAudioContext?: {
      new (): AudioContext
    }
  }

const TUNINGS: Tuning[] = ['Equal Temperament', 'Just Intonation']
const KEY_OPTIONS = [
  ['1=C', 0],
  ['1=C#/Db', 1],
  ['1=D', 2],
  ['1=D#/Eb', 3],
  ['1=E', 4],
  ['1=F', 5],
  ['1=F#/Gb', 6],
  ['1=G', 7],
  ['1=G#/Ab', 8],
  ['1=A', 9],
  ['1=A#/Bb', 10],
  ['1=B', 11]
] as const

const EMPTY_POINTS: PitchPoint[] = []
const DEFAULT_DO = 130.8
const FEMALE_DO = 261.6
const WINDOW_SECONDS = 24
const IDLE_PAUSE_MS = 60_000
const IDLE_CHECK_MS = 1_000
const VOICE_ACTIVITY_RMS_THRESHOLD = 0.02
const CHART_FRAME_INTERVAL_MS = onDevice ? 16 : 33
const BRIDGE_GAP_SEC = 0.22

function bridgeShortGap(points: PitchPoint[], maxGapSec: number): PitchPoint[] {
  if (points.length < 3) {
    return points
  }
  const rightIdx = points.length - 1
  const right = points[rightIdx]
  if (right.y === null) {
    return points
  }

  let leftIdx = rightIdx - 1
  while (leftIdx >= 0 && points[leftIdx].y === null) {
    leftIdx -= 1
  }
  if (leftIdx < 0 || leftIdx === rightIdx - 1) {
    return points
  }
  const left = points[leftIdx]
  if (left.y === null || right.t - left.t > maxGapSec) {
    return points
  }

  for (let i = leftIdx + 1; i < rightIdx; i += 1) {
    if (points[i].y !== null) {
      return points
    }
  }

  const next = points.slice()
  for (let i = leftIdx + 1; i < rightIdx; i += 1) {
    next[i] = {
      ...next[i],
      y: left.y,
      centY: next[i].centY ?? left.centY
    }
  }
  return next
}

function clipSlotLabel(slot: ClipSlot): string {
  return slot === 'best' ? 'Best' : 'Current'
}

export default function App(): JSX.Element {
  const [status, setStatus] = useState(onDevice ? 'Press Start to use your microphone' : 'Ready to listen')
  const [connected, setConnected] = useState(false)
  const [listening, setListening] = useState(false)
  const [paused, setPaused] = useState(false)

  const [doHz, setDoHz] = useState(DEFAULT_DO)
  const [tuning, setTuning] = useState<Tuning>('Just Intonation')
  const [keySemitone, setKeySemitone] = useState(0)
  const [instrument, setInstrument] = useState<Instrument>('Guitar')

  const [centCurve, setCentCurve] = useState(true)
  const [metronomeEnabled, setMetronomeEnabled] = useState(false)
  const [bpm, setBpm] = useState(96)

  const [shiftSteps, setShiftSteps] = useState(0)
  const [isRecording, setIsRecording] = useState(false)
  const [hasRecording, setHasRecording] = useState(false)
  const [hasPendingClip, setHasPendingClip] = useState(false)
  const [calibrating, setCalibrating] = useState(false)
  const [starting, setStarting] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [currentClip, setCurrentClip] = useState<SavedClip | null>(null)
  const [bestClip, setBestClip] = useState<SavedClip | null>(null)
  const [clipPlayback, setClipPlayback] = useState<{
    slot: ClipSlot | null
    playing: boolean
    paused: boolean
  }>({ slot: null, playing: false, paused: false })

  const [shiftPressed, setShiftPressed] = useState(false)
  const [controlPressed, setControlPressed] = useState(false)

  const [points, setPoints] = useState<PitchPoint[]>([])
  const [chartNowSec, setChartNowSec] = useState(0)
  const [currentHz, setCurrentHz] = useState<number | null>(null)

  const localPitch = useRef<BrowserPitch | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const mediaStreamRef = useRef<MediaStream | null>(null)
  const sourceNodeRef = useRef<MediaStreamAudioSourceNode | null>(null)
  const workletNodeRef = useRef<AudioWorkletNode | null>(null)
  const muteGainRef = useRef<GainNode | null>(null)
  const workletLoad = useRef<Promise<void> | null>(null)

  const listeningRef = useRef(false)
  const recordingRef = useRef(false)
  const recordedChunksRef = useRef<Float32Array[]>([])
  const pendingClipRef = useRef<SavedClip | null>(null)
  const recordStartSecRef = useRef(0)
  const nextClipIdRef = useRef(1)
  const sampleRateRef = useRef(44_100)
  const pointsRef = useRef<PitchPoint[]>([])

  const metronomeSource = useRef<AudioBufferSourceNode | null>(null)
  const chartRafRef = useRef<number | null>(null)
  const lastChartFrameAtMsRef = useRef(0)
  const chartNowSecRef = useRef(0)
  const serverOffset = useRef(0)
  const samplesRecorded = useRef(0)
  const startToken = useRef(0)
  const warmingAllowed = useRef(true)
  const reconnectTimer = useRef<number | null>(null)
  const retryCount = useRef(0)
  const config = useRef({ tuning, keySemitone, doHz })
  config.current = { tuning, keySemitone, doHz }
  const pendingShift = useRef<AbortController | null>(null)
  const shiftedSource = useRef<AudioBufferSourceNode | null>(null)
  const shiftCache = useRef(new Map<string, AudioBuffer>())
  const pendingTraceEnd = useRef(0)
  const recordingPointer = useRef<number | null>(null)
  const heldNotes = useRef(new Set<string>())
  const lastActivityAtMsRef = useRef(performance.now())

  const activeNotesRef = useRef<Map<string, { osc: OscillatorNode; gain: GainNode }>>(new Map())
  const clipSourceRef = useRef<AudioBufferSourceNode | null>(null)
  const clipPlaybackRef = useRef<{
    slot: ClipSlot | null
    playing: boolean
    paused: boolean
    offset: number
    startedAt: number
  }>({ slot: null, playing: false, paused: false, offset: 0, startedAt: 0 })

  const sendJson = useCallback((payload: object) => {
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload))
    }
  }, [])

  const markUserActivity = useCallback(() => {
    lastActivityAtMsRef.current = performance.now()
  }, [])

  const getAudioContext = useCallback((): AudioContext => {
    if (!audioContextRef.current || audioContextRef.current.state === 'closed') {
      const win = window as BrowserWindow
      const AudioContextCtor = win.AudioContext ?? win.webkitAudioContext
      if (!AudioContextCtor) {
        throw new Error('AudioContext is not supported')
      }
      audioContextRef.current = new AudioContextCtor()
      workletLoad.current = null
      sampleRateRef.current = audioContextRef.current.sampleRate
    }
    return audioContextRef.current
  }, [])

  const ensureAudioContext = useCallback(async (): Promise<AudioContext> => {
    const ctx = getAudioContext()
    if (ctx.state !== 'running') await ctx.resume()
    return ctx
  }, [getAudioContext])

  const loadWorklet = useCallback((ctx: AudioContext) => {
    if (!workletLoad.current) {
      const url = onDevice
        ? URL.createObjectURL(new Blob([micProcessor], { type: 'text/javascript' }))
        : '/audio-worklet-processor.js'
      workletLoad.current = Promise.resolve().then(() => ctx.audioWorklet.addModule(url))
        .catch(error => {
          if (audioContextRef.current === ctx) workletLoad.current = null
          throw error
        })
        .finally(() => { if (onDevice) URL.revokeObjectURL(url) })
    }
    return workletLoad.current
  }, [])

  useEffect(() => {
    if (!onDevice || !navigator.mediaDevices?.getUserMedia) return
    let cancelled = false
    let timer: number
    const unused = () => !cancelled && warmingAllowed.current && !document.hidden && !audioContextRef.current
    const warm = async () => {
      if (!unused()) return
      const ctx = getAudioContext()
      if (ctx.audioWorklet) await loadWorklet(ctx)
    }
    const prepare = async () => {
      if (!unused()) return
      // Discard the list. Discovery wakes the browser's audio service
      // without requesting a stream. On a cold Mac a synchronous context
      // constructor can still block for ~700 ms just after discovery.
      await navigator.mediaDevices.enumerateDevices?.()
      if (unused()) timer = window.setTimeout(() => void warm().catch(() => {}), 800)
    }
    // An immediate Start takes priority over optional background work.
    timer = window.setTimeout(() => void prepare().catch(() => {}), 120)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [getAudioContext, loadWorklet])

  const primeAudioContext = useCallback(() => {
    void ensureAudioContext().catch(() => {
      setStatus('Audio unavailable in browser')
    })
  }, [ensureAudioContext])

  const handlePitchEvent = useCallback((event: PitchEvent) => {
    if (event.type === 'status' && typeof event.message === 'string') {
      if (!['Connected.', 'Config updated.', 'Session initialized.', 'Calibration started.'].includes(event.message)) {
        setStatus(event.message)
      }
      return
    }

    if (event.type === 'error' && typeof event.message === 'string') {
      setCalibrating(false)
      setStatus(event.message)
      return
    }

    if (event.type === 'calibration_done' && typeof event.doHz === 'number') {
      setCalibrating(false)
      setDoHz(event.doHz)
      setStatus(`Calibrated base C to ${event.doHz.toFixed(1)} Hz`)
      return
    }

    if (event.type === 'pitch_update' && typeof event.t === 'number') {
      const voiced = event.voiced === true
      const rms = typeof event.rms === 'number' ? event.rms : 0
      const active = isVoiceActivity(voiced, rms, VOICE_ACTIVITY_RMS_THRESHOLD)
      if (active) {
        markUserActivity()
      }
      const displayT = serverOffset.current + event.t
      let nextY = typeof event.y === 'number' ? event.y : null
      let nextCentY = typeof event.centY === 'number' ? event.centY : null
      if (nextY === null) {
        nextCentY = null
      }
      const point: PitchPoint = {
        t: displayT,
        y: nextY,
        centY: nextCentY,
        hz: typeof event.hz === 'number' ? event.hz : null
      }
      const minT = displayT - WINDOW_SECONDS
      const previous = pointsRef.current
      const next = bridgeShortGap([...previous, point], BRIDGE_GAP_SEC)
      let firstValid = 0
      while (firstValid < next.length && next[firstValid].t < minT) firstValid++
      pointsRef.current = firstValid ? next.slice(firstValid) : next
      const pending = pendingClipRef.current
      if (pending && pendingTraceEnd.current >= displayT && !recordingRef.current) {
        const t = displayT - recordStartSecRef.current
        if (t > 0 && t <= pending.duration && t > (pending.points[pending.points.length - 1]?.t ?? 0)) {
          pending.points.push({ ...point, t })
        }
      }
    }
  }, [markUserActivity])

  const closeSession = useCallback(() => {
    localPitch.current = null
    if (reconnectTimer.current !== null) window.clearTimeout(reconnectTimer.current)
    reconnectTimer.current = null
    const ws = wsRef.current
    wsRef.current = null
    ws?.close()
    retryCount.current = 0
    setConnected(false)
    setCalibrating(false)
  }, [])

  const connectSession = useCallback(function connect(): Promise<void> {
    if (onDevice) {
      serverOffset.current = chartNowSecRef.current
      localPitch.current = new BrowserPitch(sampleRateRef.current)
      return Promise.resolve()
    }
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${protocol}://${window.location.host}/ws/realtime`)
    wsRef.current = ws
    return new Promise((resolve, reject) => {
      const timeout = window.setTimeout(() => ws.close(), 8000)
      ws.onopen = () => {
        window.clearTimeout(timeout)
        if (wsRef.current !== ws) {
          ws.close()
          reject(new Error('Connection cancelled'))
          return
        }
        serverOffset.current = chartNowSecRef.current
        ws.send(JSON.stringify({ type: 'init', sampleRate: sampleRateRef.current, ...config.current }))
        setConnected(true)
        retryCount.current = 0
        if (listeningRef.current) setStatus('Listening...')
        resolve()
      }
      ws.onclose = () => {
        window.clearTimeout(timeout)
        reject(new Error('Cannot connect to Tune Coach'))
        if (wsRef.current !== ws) return
        wsRef.current = null
        pointsRef.current = [...pointsRef.current, { t: chartNowSecRef.current, y: null, centY: null, hz: null }]
        setConnected(false)
        setCalibrating(false)
        if (!listeningRef.current) return
        setStatus('Reconnecting...')
        const delay = Math.min(5000, 300 * 2 ** retryCount.current++)
        reconnectTimer.current = window.setTimeout(() => {
          if (listeningRef.current) void connect().catch(() => {})
        }, delay)
      }
      ws.onmessage = (message) => {
        if (wsRef.current !== ws || typeof message.data !== 'string') return
        try {
          handlePitchEvent(JSON.parse(message.data) as PitchEvent)
        } catch {
          setStatus('Invalid server event')
        }
      }
    })
  }, [handlePitchEvent])

  const stopMetronome = useCallback(() => {
    metronomeSource.current?.stop()
    metronomeSource.current = null
  }, [])

  const startMetronome = useCallback(() => {
    stopMetronome()
    const ctx = audioContextRef.current
    if (!ctx) return
    // The audio thread repeats one beat even when background timers are throttled.
    const { samples, playbackRate } = metronomeBeat(ctx.sampleRate, bpm)
    const buffer = ctx.createBuffer(1, samples.length, ctx.sampleRate)
    buffer.getChannelData(0).set(samples)
    const source = ctx.createBufferSource()
    source.buffer = buffer
    source.loop = true
    source.playbackRate.value = playbackRate
    source.connect(ctx.destination)
    source.start()
    metronomeSource.current = source
  }, [bpm, stopMetronome])

  const stopAllNotes = useCallback(() => {
    heldNotes.current.clear()
    const active = activeNotesRef.current
    for (const [key, note] of active.entries()) {
      note.gain.gain.cancelScheduledValues(note.gain.context.currentTime)
      note.gain.gain.setTargetAtTime(0.0001, note.gain.context.currentTime, 0.02)
      note.osc.stop(note.gain.context.currentTime + 0.08)
      active.delete(key)
    }
  }, [])

  const playNote = useCallback(
    async (noteId: string, degree: number, octave: number) => {
      heldNotes.current.add(noteId)
      const ctx = await ensureAudioContext()
      if (!heldNotes.current.has(noteId) || activeNotesRef.current.has(noteId)) {
        return
      }
      const freq = degreeToFrequency(degree, octave, doHz, tuning, keySemitone)
      if (freq <= 0) {
        return
      }
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.type = instrument === 'Guitar' ? 'triangle' : 'sine'
      osc.frequency.value = freq
      const peakGain = instrument === 'Guitar' ? 0.18 : 0.14
      const attack = instrument === 'Guitar' ? 0.02 : 0.015
      gain.gain.setValueAtTime(0.0001, ctx.currentTime)
      gain.gain.exponentialRampToValueAtTime(peakGain, ctx.currentTime + attack)
      osc.connect(gain)
      gain.connect(ctx.destination)
      osc.start()
      activeNotesRef.current.set(noteId, { osc, gain })
    },
    [doHz, ensureAudioContext, instrument, keySemitone, tuning]
  )

  const stopNote = useCallback((noteId: string) => {
    heldNotes.current.delete(noteId)
    const note = activeNotesRef.current.get(noteId)
    if (!note) {
      return
    }
    const now = note.gain.context.currentTime
    note.gain.gain.cancelScheduledValues(now)
    note.gain.gain.setTargetAtTime(0.0001, now, 0.03)
    note.osc.stop(now + 0.1)
    activeNotesRef.current.delete(noteId)
  }, [])

  const cloneSavedClip = useCallback((clip: SavedClip): SavedClip => {
    return {
      id: nextClipIdRef.current,
      audio: new Float32Array(clip.audio),
      sampleRate: clip.sampleRate,
      points: clip.points.map((point) => ({ ...point })),
      duration: clip.duration
    }
  }, [])

  const setSavedPlaybackState = useCallback(
    (state: { slot: ClipSlot | null; playing: boolean; paused: boolean; offset: number; startedAt: number }) => {
      clipPlaybackRef.current = state
      setClipPlayback({ slot: state.slot, playing: state.playing, paused: state.paused })
    },
    []
  )

  const stopSavedPlayback = useCallback(
    (resetState = true) => {
      const source = clipSourceRef.current
      if (source) {
        source.onended = null
        try {
          source.stop()
        } catch {
          // The source may have already ended.
        }
        source.disconnect()
      }
      clipSourceRef.current = null
      if (resetState) {
        setSavedPlaybackState({ slot: null, playing: false, paused: false, offset: 0, startedAt: 0 })
      }
    },
    [setSavedPlaybackState]
  )

  const getSavedClip = useCallback(
    (slot: ClipSlot): SavedClip | null => {
      return slot === 'best' ? bestClip : currentClip
    },
    [bestClip, currentClip]
  )

  const stopShifted = useCallback(() => {
    pendingShift.current?.abort()
    pendingShift.current = null
    const source = shiftedSource.current
    if (source) {
      source.onended = null
      source.stop()
      source.disconnect()
    }
    shiftedSource.current = null
    setPlaying(false)
  }, [])

  const startSavedPlayback = useCallback(
    async (slot: ClipSlot, clip: SavedClip, offsetSec = 0) => {
      if (clip.audio.length === 0) {
        setStatus('Saved recording is empty')
        return
      }
      const ctx = await ensureAudioContext()
      stopShifted()
      stopSavedPlayback(false)
      const buffer = ctx.createBuffer(1, clip.audio.length, clip.sampleRate)
      buffer.getChannelData(0).set(clip.audio)
      const source = ctx.createBufferSource()
      source.buffer = buffer
      source.connect(ctx.destination)
      const safeOffset = Math.max(0, Math.min(offsetSec, Math.max(0, clip.duration - 0.001)))
      const label = clipSlotLabel(slot)
      clipSourceRef.current = source
      setSavedPlaybackState({
        slot,
        playing: true,
        paused: false,
        offset: safeOffset,
        startedAt: ctx.currentTime - safeOffset
      })
      source.onended = () => {
        if (clipSourceRef.current !== source) {
          return
        }
        source.disconnect()
        clipSourceRef.current = null
        setSavedPlaybackState({ slot: null, playing: false, paused: false, offset: 0, startedAt: 0 })
        setStatus(`${label} playback finished`)
      }
      source.start(0, safeOffset)
      setStatus(`Playing ${label}`)
    },
    [ensureAudioContext, setSavedPlaybackState, stopSavedPlayback, stopShifted]
  )

  const replaySavedClip = useCallback(
    async (slot: ClipSlot) => {
      const clip = getSavedClip(slot)
      if (!clip) {
        setStatus('No saved recording in this slot')
        return
      }
      await startSavedPlayback(slot, clip, 0)
    },
    [getSavedClip, startSavedPlayback]
  )

  const toggleSavedClipPlayback = useCallback(
    async (slot: ClipSlot) => {
      const clip = getSavedClip(slot)
      if (!clip) {
        setStatus('No saved recording in this slot')
        return
      }
      const state = clipPlaybackRef.current
      const label = clipSlotLabel(slot)
      if (state.slot === slot && state.playing) {
        const ctx = audioContextRef.current
        const offset = ctx ? Math.min(clip.duration, Math.max(0, ctx.currentTime - state.startedAt)) : state.offset
        stopSavedPlayback(false)
        setSavedPlaybackState({
          slot,
          playing: false,
          paused: true,
          offset: offset >= clip.duration ? 0 : offset,
          startedAt: 0
        })
        setStatus(`${label} playback paused`)
        return
      }
      const offset = state.slot === slot && state.paused ? state.offset : 0
      await startSavedPlayback(slot, clip, offset)
    },
    [getSavedClip, setSavedPlaybackState, startSavedPlayback, stopSavedPlayback]
  )

  const saveToCurrent = useCallback(() => {
    const clip = pendingClipRef.current
    if (!clip) {
      setStatus('Record something first')
      return
    }
    if (clipPlaybackRef.current.slot === 'current') {
      stopSavedPlayback()
    }
    const nextCurrent = cloneSavedClip(clip)
    nextClipIdRef.current += 1
    setCurrentClip(nextCurrent)
    if (!bestClip) {
      const nextBest = cloneSavedClip(nextCurrent)
      nextClipIdRef.current += 1
      setBestClip(nextBest)
    }
    setStatus('Saved to Current')
  }, [bestClip, cloneSavedClip, stopSavedPlayback])

  const promoteCurrentToBest = useCallback(() => {
    if (!currentClip) {
      setStatus('Save a Current recording first')
      return
    }
    if (clipPlaybackRef.current.slot === 'best') {
      stopSavedPlayback()
    }
    const nextBest = cloneSavedClip(currentClip)
    nextClipIdRef.current += 1
    setBestClip(nextBest)
    setStatus('Promoted Current to Best')
  }, [cloneSavedClip, currentClip, stopSavedPlayback])

  const stopRecording = useCallback(() => {
    recordingPointer.current = null
    if (!recordingRef.current) return
    recordingRef.current = false
    setIsRecording(false)
    const chunks = recordedChunksRef.current
    if (samplesRecorded.current === 0) {
      setStatus('No recording captured')
      return
    }
    const merged = new Float32Array(samplesRecorded.current)
    let offset = 0
    for (const chunk of chunks) {
      merged.set(chunk, offset)
      offset += chunk.length
    }
    recordedChunksRef.current = []
    const sampleRate = sampleRateRef.current
    const duration = merged.length / sampleRate
    const start = recordStartSecRef.current
    pendingTraceEnd.current = start + duration
    pendingClipRef.current = {
      id: nextClipIdRef.current,
      audio: merged,
      sampleRate,
      points: pointsRef.current.filter(p => p.t > start && p.t <= start + duration)
        .map(p => ({ ...p, t: p.t - start })),
      duration
    }
    setHasRecording(true)
    setHasPendingClip(true)
    setStatus('Recording saved')
  }, [])

  const startRecording = useCallback(() => {
    if (!listeningRef.current || recordingRef.current) return
    stopSavedPlayback()
    stopShifted()
    shiftCache.current.clear()
    samplesRecorded.current = 0
    recordedChunksRef.current = []
    pendingClipRef.current = null
    recordStartSecRef.current = chartNowSecRef.current
    setHasRecording(false)
    setHasPendingClip(false)
    recordingRef.current = true
    setIsRecording(true)
    setStatus('Recording...')
  }, [stopSavedPlayback, stopShifted])

  const stopCaptureGraph = useCallback(() => {
    startToken.current++
    setStarting(false)
    listeningRef.current = false
    closeSession()
    if (workletNodeRef.current) workletNodeRef.current.port.onmessage = null
    workletNodeRef.current?.disconnect()
    sourceNodeRef.current?.disconnect()
    muteGainRef.current?.disconnect()
    workletNodeRef.current = null
    sourceNodeRef.current = null
    muteGainRef.current = null
    mediaStreamRef.current?.getTracks().forEach(track => track.stop())
    mediaStreamRef.current = null
    stopRecording()
    stopShifted()
    stopSavedPlayback()
    stopAllNotes()
  }, [closeSession, stopAllNotes, stopRecording, stopSavedPlayback, stopShifted])

  const startListening = useCallback(async (): Promise<boolean> => {
    if (listeningRef.current) return true
    if (starting) return false
    warmingAllowed.current = false
    const token = ++startToken.current
    setStarting(true)
    setStatus('Connecting microphone...')
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Microphone needs HTTPS or localhost and a compatible browser.')
      }
      // Request input during the gesture, independently of audio playback.
      const capture = navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
      }).then(stream => {
        if (token !== startToken.current) {
          stream.getTracks().forEach(track => track.stop())
        } else {
          mediaStreamRef.current = stream
        }
        return stream
      })
      // An immediate click can beat preflight. Let capture bring up the
      // audio service asynchronously before calling the blocking constructor.
      if (onDevice && !audioContextRef.current) {
        await capture
        if (token !== startToken.current) return false
      }
      const prepareAudio = async () => {
        const ctx = getAudioContext()
        if (!ctx.audioWorklet) throw new Error('This browser does not support AudioWorklet.')
        await Promise.all([ensureAudioContext(), loadWorklet(ctx)])
        return ctx
      }
      const [stream, ctx] = await Promise.all([capture, prepareAudio()])
      if (token !== startToken.current) return false
      sampleRateRef.current = ctx.sampleRate
      await connectSession()
      if (token !== startToken.current) return false
      const source = ctx.createMediaStreamSource(stream)
      const worklet = new AudioWorkletNode(ctx, 'mic-forwarder')
      const muteGain = ctx.createGain()
      muteGain.gain.value = 0
      sourceNodeRef.current = source
      workletNodeRef.current = worklet
      muteGainRef.current = muteGain
      worklet.port.onmessage = (event: MessageEvent<Float32Array>) => {
        const frame = event.data
        if (!listeningRef.current || token !== startToken.current || !(frame instanceof Float32Array)) return
        chartNowSecRef.current += frame.length / ctx.sampleRate
        if (recordingRef.current) {
          const limit = ctx.sampleRate * 10
          const chunk = frame.subarray(0, limit - samplesRecorded.current)
          recordedChunksRef.current.push(chunk)
          samplesRecorded.current += chunk.length
          if (samplesRecorded.current >= limit) stopRecording()
        }
        if (localPitch.current) {
          handlePitchEvent(localPitch.current.process(frame, config.current))
          return
        }
        const ws = wsRef.current
        if (ws?.readyState === WebSocket.OPEN) {
          // Discard a stalled connection instead of replaying seconds of stale audio.
          if (ws.bufferedAmount > ctx.sampleRate * 4 * 0.4) ws.close()
          else ws.send(frame.buffer)
        }
      }
      stream.getAudioTracks().forEach(track => {
        track.onended = () => {
          if (token !== startToken.current) return
          stopCaptureGraph()
          setListening(false)
          setPaused(true)
          setStatus('Microphone disconnected. Press Resume to retry.')
        }
      })
      source.connect(worklet)
      worklet.connect(muteGain)
      muteGain.connect(ctx.destination)
      lastChartFrameAtMsRef.current = 0
      lastActivityAtMsRef.current = performance.now()
      listeningRef.current = true
      setListening(true)
      setPaused(false)
      setStatus('Listening...')
      return true
    } catch (error) {
      if (token !== startToken.current) return false
      stopCaptureGraph()
      setListening(false)
      const denied = error instanceof DOMException && error.name === 'NotAllowedError'
      setStatus(denied ? 'Microphone blocked. Allow microphone access and press Start again.'
        : error instanceof Error ? error.message : 'Microphone unavailable')
      return false
    } finally {
      if (token === startToken.current) setStarting(false)
    }
  }, [starting, getAudioContext, ensureAudioContext, loadWorklet, connectSession, stopCaptureGraph, stopRecording, handlePitchEvent])

  const pauseListening = useCallback((reason = 'Paused') => {
    stopCaptureGraph()
    stopMetronome()
    setListening(false)
    setPaused(true)
    setStatus(reason)
  }, [stopCaptureGraph, stopMetronome])

  const stopListening = useCallback(() => {
    stopCaptureGraph()
    stopMetronome()
    setListening(false)
    setPaused(false)
    setCurrentHz(null)
    pendingTraceEnd.current = 0
    chartNowSecRef.current = 0
    setChartNowSec(0)
    pointsRef.current = []
    setPoints([])
    setStatus('Ready to listen')
  }, [stopCaptureGraph, stopMetronome])

  const playShifted = useCallback(async () => {
    const clip = pendingClipRef.current
    if (!clip || pendingShift.current || shiftedSource.current) return
    stopSavedPlayback()
    const request = new AbortController()
    pendingShift.current = request
    setPlaying(true)
    setStatus('Processing...')
    try {
      const ctx = await ensureAudioContext()
      const key = JSON.stringify([shiftSteps, doHz, tuning, keySemitone])
      let decoded = shiftCache.current.get(key)
      if (!decoded) {
        if (!shiftSteps || onDevice) {
          const samples = onDevice && shiftSteps
            ? await localPlayback(clip, { doHz, tuning, keySemitone }, shiftSteps, request.signal)
            : clip.audio
          decoded = ctx.createBuffer(1, samples.length, clip.sampleRate)
          decoded.getChannelData(0).set(samples)
        } else {
          const form = new FormData()
          form.append('audio', encodeWav(clip.audio, clip.sampleRate), 'recording.wav')
          form.append('steps', String(shiftSteps))
          form.append('do_hz', String(doHz))
          form.append('tuning', tuning)
          form.append('key_semitone', String(keySemitone))
          const response = await fetch('/api/voice/shift', { method: 'POST', body: form, signal: request.signal })
          if (!response.ok) throw new Error('Cannot shift recording. Try again.')
          decoded = await ctx.decodeAudioData(await response.arrayBuffer())
        }
        if (request.signal.aborted) return
        if (shiftCache.current.size >= 5) shiftCache.current.clear()
        shiftCache.current.set(key, decoded)
      }
      if (request.signal.aborted) return
      const source = ctx.createBufferSource()
      source.buffer = decoded
      source.connect(ctx.destination)
      source.onended = () => {
        if (shiftedSource.current !== source) return
        shiftedSource.current = null
        source.disconnect()
        setPlaying(false)
        setStatus(listeningRef.current ? 'Listening...' : 'Playback finished')
      }
      shiftedSource.current = source
      source.start()
      setStatus('Playing...')
    } catch (error) {
      if (!request.signal.aborted) {
        setPlaying(false)
        shiftedSource.current = null
        setStatus(error instanceof Error ? error.message : 'Playback failed')
      }
    } finally {
      if (pendingShift.current === request) pendingShift.current = null
    }
  }, [doHz, ensureAudioContext, keySemitone, shiftSteps, tuning, stopSavedPlayback])

  const calibrate = useCallback(async () => {
    try {
      if (!listeningRef.current && !(await startListening())) return
      if (localPitch.current) {
        localPitch.current.calibrate()
      } else {
        if (wsRef.current?.readyState !== WebSocket.OPEN) return
        sendJson({ type: 'calibrate_start', seconds: 4.0 })
      }
      setCalibrating(true)
      setStatus('Sing 1 in the selected key (4s)...')
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Calibration failed'
      setStatus(message)
    }
  }, [sendJson, startListening])

  const handleTouchDigitDown = useCallback(
    (digit: number, pointerId: number) => {
      markUserActivity()
      const octave = resolveOctave(shiftPressed, controlPressed)
      const noteId = `touch-${pointerId}`
      void playNote(noteId, digit, octave).catch(() => setStatus('Audio unavailable in browser'))
    },
    [controlPressed, markUserActivity, playNote, shiftPressed]
  )

  const handleTouchDigitUp = useCallback((_digit: number, pointerId: number) => {
    markUserActivity()
    stopNote(`touch-${pointerId}`)
  }, [markUserActivity, stopNote])

  useEffect(() => {
    if (onDevice) return
    const unlock = () => {
      primeAudioContext()
    }
    window.addEventListener('pointerdown', unlock, { passive: true, once: true })
    window.addEventListener('keydown', unlock, { once: true })
    return () => {
      window.removeEventListener('pointerdown', unlock)
      window.removeEventListener('keydown', unlock)
    }
  }, [primeAudioContext])

  useEffect(() => {
    const codeDigits: Record<string, number> = {
      Digit1: 1,
      Digit2: 2,
      Digit3: 3,
      Digit4: 4,
      Digit5: 5,
      Digit6: 6,
      Digit7: 7,
      Numpad1: 1,
      Numpad2: 2,
      Numpad3: 3,
      Numpad4: 4,
      Numpad5: 5,
      Numpad6: 6,
      Numpad7: 7
    }
    const getNoteId = (event: KeyboardEvent): string => {
      const base = event.code || `${event.key}-${event.location}`
      return `kbd-${base}`
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLElement && event.target.closest('input,select,textarea,[contenteditable]')) return
      if (event.repeat || event.metaKey || event.altKey) {
        return
      }

      const shiftedSymbols: Record<string, number> = {
        '!': 1,
        '@': 2,
        '#': 3,
        '$': 4,
        '%': 5,
        '^': 6,
        '&': 7
      }

      let degree: number | null = null
      if (/^[1-7]$/.test(event.key)) {
        degree = Number(event.key)
      } else if (event.key in shiftedSymbols) {
        degree = shiftedSymbols[event.key]
      } else if (event.code in codeDigits) {
        degree = codeDigits[event.code]
      } else {
        const legacy = (event as KeyboardEvent & { keyCode?: number }).keyCode
        if (typeof legacy === 'number') {
          if (legacy >= 49 && legacy <= 55) {
            degree = legacy - 48
          } else if (legacy >= 97 && legacy <= 103) {
            degree = legacy - 96
          }
        }
      }

      if (degree === null) {
        return
      }

      markUserActivity()
      primeAudioContext()
      const octave = event.shiftKey ? 1 : event.ctrlKey ? -1 : 0
      const noteId = getNoteId(event)
      if (activeNotesRef.current.has(noteId)) {
        return
      }
      void playNote(noteId, degree, octave).catch(() => setStatus('Audio unavailable in browser'))
      event.preventDefault()
    }

    const onKeyUp = (event: KeyboardEvent) => {
      markUserActivity()
      stopNote(getNoteId(event))
    }

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
    }
  }, [markUserActivity, playNote, primeAudioContext, stopNote])

  useEffect(() => {
    localPitch.current?.reset()
    sendJson({
      type: 'set_config',
      tuning,
      keySemitone,
      doHz
    })
  }, [doHz, keySemitone, sendJson, tuning])

  useEffect(() => {
    stopAllNotes()
    stopShifted()
    pendingTraceEnd.current = 0
    pointsRef.current = []
    setPoints([])
    setCurrentHz(null)
  }, [doHz, keySemitone, tuning, stopAllNotes, stopShifted])

  useEffect(() => {
    const release = () => {
      stopAllNotes()
      stopRecording()
      setControlPressed(false)
      setShiftPressed(false)
    }
    const visibility = () => {
      if (document.hidden) release()
      else if (listeningRef.current) primeAudioContext()
    }
    window.addEventListener('blur', release)
    document.addEventListener('visibilitychange', visibility)
    return () => {
      window.removeEventListener('blur', release)
      document.removeEventListener('visibilitychange', visibility)
    }
  }, [primeAudioContext, stopAllNotes, stopRecording])

  useEffect(() => {
    if (metronomeEnabled && listening && !calibrating) {
      startMetronome()
    } else {
      stopMetronome()
    }
  }, [bpm, calibrating, listening, metronomeEnabled, startMetronome, stopMetronome])

  useEffect(() => {
    if (!listening || paused) {
      if (chartRafRef.current !== null) {
        window.cancelAnimationFrame(chartRafRef.current)
        chartRafRef.current = null
      }
      return
    }
    const tick = (nowMs: number) => {
      if (!listeningRef.current) {
        chartRafRef.current = null
        return
      }
      if (
        lastChartFrameAtMsRef.current === 0 ||
        nowMs - lastChartFrameAtMsRef.current >= CHART_FRAME_INTERVAL_MS
      ) {
        const history = pointsRef.current
        setChartNowSec(chartNowSecRef.current)
        setPoints(history)
        setCurrentHz(history[history.length - 1]?.hz ?? null)
        lastChartFrameAtMsRef.current = nowMs
      }
      chartRafRef.current = window.requestAnimationFrame(tick)
    }
    chartRafRef.current = window.requestAnimationFrame(tick)
    return () => {
      if (chartRafRef.current !== null) {
        window.cancelAnimationFrame(chartRafRef.current)
        chartRafRef.current = null
      }
    }
  }, [listening, paused])

  useEffect(() => {
    if (!listening || paused) {
      return
    }
    const timer = window.setInterval(() => {
      const now = performance.now()
      if (shouldAutoPause(lastActivityAtMsRef.current, now, IDLE_PAUSE_MS)) {
        pauseListening('Auto-paused after 60s inactivity')
      }
    }, IDLE_CHECK_MS)
    return () => window.clearInterval(timer)
  }, [listening, pauseListening, paused])

  useEffect(() => {
    const onUserActivity = () => {
      if (listeningRef.current) {
        markUserActivity()
      }
    }
    window.addEventListener('pointerdown', onUserActivity, { passive: true })
    window.addEventListener('keydown', onUserActivity)
    window.addEventListener('change', onUserActivity)
    return () => {
      window.removeEventListener('pointerdown', onUserActivity)
      window.removeEventListener('keydown', onUserActivity)
      window.removeEventListener('change', onUserActivity)
    }
  }, [markUserActivity])

  const togglePauseFromChart = useCallback(() => {
    markUserActivity()
    if (listening) {
      pauseListening()
    } else if (paused) {
      void startListening()
    }
  }, [listening, markUserActivity, pauseListening, paused, startListening])

  useEffect(() => {
    return () => {
      stopSavedPlayback()
      stopListening()
      stopMetronome()
      stopAllNotes()
      wsRef.current?.close()
      void audioContextRef.current?.close()
      audioContextRef.current = null
      workletLoad.current = null
    }
  }, [stopAllNotes, stopListening, stopMetronome, stopSavedPlayback])

  const renderSavedPanel = (slot: ClipSlot, clip: SavedClip | null): JSX.Element => {
    const isActiveSlot = clipPlayback.slot === slot
    const windowSeconds = Math.max(10, clip?.duration ?? 10)
    const playLabel = isActiveSlot && clipPlayback.playing ? 'Pause' : isActiveSlot && clipPlayback.paused ? 'Resume' : 'Play'
    return (
      <section className="memory-panel" aria-label={`${clipSlotLabel(slot)} recording`}>
        <header className="memory-panel-header">
          <h2>{clipSlotLabel(slot)}</h2>
          <div className="memory-actions">
            <button type="button" className="btn" disabled={!clip} onClick={() => void replaySavedClip(slot)}>
              Replay
            </button>
            <button type="button" className="btn" disabled={!clip} onClick={() => void toggleSavedClipPlayback(slot)}>
              {playLabel}
            </button>
            {slot === 'current' ? (
              <button type="button" className="btn promote" disabled={!clip} onClick={promoteCurrentToBest}>
                Promote to Best
              </button>
            ) : null}
          </div>
        </header>
        <PitchChart
          points={clip?.points ?? EMPTY_POINTS}
          showCentCurve={true}
          nowSec={clip?.duration ?? windowSeconds}
          windowSeconds={windowSeconds}
          showTimeAxis={false}
        />
      </section>
    )
  }

  return (
    <div className={onDevice ? 'app-shell on-device' : 'app-shell'}>
      {onDevice && (
        <div className="app-title">
          <h1>Tune Coach</h1>
          <span>Sing to see your pitch. Compare your recordings below.</span>
        </div>
      )}
      <header className="top-controls">
        <button type="button" className="btn" disabled={starting || isRecording || calibrating} onClick={() => void calibrate()}>
          Calibrate (4s)
        </button>

        <div className="field-group radios">
          <button
            type="button"
            className={`btn ${Math.abs(doHz - DEFAULT_DO) <= 0.1 ? 'active' : ''}`}
            disabled={calibrating || isRecording}
            onClick={() => setDoHz(DEFAULT_DO)}
          >
            Male
          </button>
          <button
            type="button"
            className={`btn ${Math.abs(doHz - FEMALE_DO) <= 0.1 ? 'active' : ''}`}
            disabled={calibrating || isRecording}
            onClick={() => setDoHz(FEMALE_DO)}
          >
            Female
          </button>
        </div>

        <button type="button" className="btn start" disabled={listening || starting} onClick={() => void startListening()}>
          {starting ? 'Starting…' : 'Start'}
        </button>
        <button
          type="button"
          className="btn pause"
          disabled={starting || (!listening && !paused)}
          onClick={() => {
            if (listening) {
              pauseListening()
            } else if (paused) {
              void startListening()
            }
          }}
        >
          {paused ? 'Resume' : 'Pause'}
        </button>
        <button type="button" className="btn stop" disabled={!listening && !paused && !starting && !playing && !clipPlayback.slot} onClick={stopListening}>
          Stop
        </button>

        <label className="field-group field-tuning">
          <span>Tuning</span>
          <select value={tuning} disabled={calibrating || isRecording} onChange={(e) => setTuning(e.target.value as Tuning)}>
            {TUNINGS.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </label>

        <label className="field-group field-instrument">
          <span>Instrument</span>
          <select value={instrument} onChange={(e) => setInstrument(e.target.value as Instrument)}>
            <option value="Piano">Piano</option>
            <option value="Guitar">Guitar</option>
          </select>
        </label>

      </header>

      <section className="sub-controls">
        <label className="checkbox">
          <input type="checkbox" checked={centCurve} onChange={(e) => setCentCurve(e.target.checked)} />
          Cent Curve
        </label>

        <label className="checkbox">
          <input
            type="checkbox"
            checked={metronomeEnabled}
            onChange={(e) => setMetronomeEnabled(e.target.checked)}
          />
          Metronome
        </label>

        <label className="field-group compact">
          <span>BPM</span>
          <NumberField value={bpm} min={50} max={160} onCommit={setBpm} />
        </label>

        <button
          type="button"
          className={`btn record ${isRecording ? 'active' : ''}`}
          disabled={!listening || calibrating}
          onPointerDown={(e) => {
            if (recordingRef.current || e.button !== 0) return
            e.currentTarget.setPointerCapture(e.pointerId)
            recordingPointer.current = e.pointerId
            startRecording()
          }}
          onPointerUp={e => { if (e.pointerId === recordingPointer.current) stopRecording() }}
          onPointerCancel={e => { if (e.pointerId === recordingPointer.current) stopRecording() }}
          onLostPointerCapture={e => { if (e.pointerId === recordingPointer.current) stopRecording() }}
          onKeyDown={e => { if (!e.repeat && [' ', 'Enter'].includes(e.key)) startRecording() }}
          onKeyUp={e => { if ([' ', 'Enter'].includes(e.key)) stopRecording() }}
        >
          {onDevice ? (isRecording ? 'Recording…' : 'Hold to record') : 'Recording'}
        </button>

        <label className="field-group compact">
          <span title="Scale degrees">Shift</span>
          <NumberField value={shiftSteps} min={-5} max={5} onCommit={setShiftSteps} />
        </label>

        <button type="button" className="btn" disabled={!hasRecording || playing} onClick={() => void playShifted()}>
          Play
        </button>

        <button type="button" className="btn save-current" disabled={!hasPendingClip} onClick={saveToCurrent}>
          Save to Current
        </button>
      </section>

      <section className="status-row">
        <div className="status">{status}</div>
        <div className="status-meta">
          {onDevice ? (
            <span className="meta-pill online" title="Audio stays on this device">On-device audio</span>
          ) : (
            <span className={`meta-pill ${connected ? 'online' : 'offline'}`} title="WebSocket connection">
              {connected ? 'WS Connected' : 'WS Offline'}
            </span>
          )}
          <span className="meta-pill">{currentHz === null ? 'Hz --' : `Hz ${currentHz.toFixed(1)}`}</span>
          <span className="meta-pill">1 = {degreeToFrequency(1, 0, doHz, tuning, keySemitone).toFixed(1)} Hz</span>
          <label className="field-group compact field-key">
            <span>Key</span>
            <select
              disabled={calibrating || isRecording}
              value={String(keySemitone)}
              onChange={(e) => {
                setKeySemitone(Number(e.target.value))
                e.currentTarget.blur()
              }}
              aria-label="Key"
            >
              {KEY_OPTIONS.map(([label, semitone]) => (
                <option key={label} value={semitone}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <label className="field-group compact field-do">
            <span>Base C</span>
            <NumberField disabled={calibrating || isRecording} min={50} max={800} step={0.1} value={Number(doHz.toFixed(1))} onCommit={setDoHz} />
          </label>
        </div>
      </section>

      <section className="chart-section">
        <PitchChart
          points={points}
          showCentCurve={centCurve}
          nowSec={chartNowSec}
          onTogglePause={togglePauseFromChart}
        />
      </section>

      <section className="memory-grid">
        {renderSavedPanel('best', bestClip)}
        {renderSavedPanel('current', currentClip)}
      </section>

      <section className="touchpad-section">
        <TouchPad
          shiftPressed={shiftPressed}
          controlPressed={controlPressed}
          onShiftDown={() => setShiftPressed(true)}
          onShiftUp={() => setShiftPressed(false)}
          onControlDown={() => setControlPressed(true)}
          onControlUp={() => setControlPressed(false)}
          onDigitDown={handleTouchDigitDown}
          onDigitUp={handleTouchDigitUp}
        />
      </section>
    </div>
  )
}
