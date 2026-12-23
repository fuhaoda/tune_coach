import ShiftWorker from './shift.worker?worker&inline'
import { shiftRatio } from './browserShift'
import type { Scale } from './browserPitch'

type Recording = { audio: Float32Array; sampleRate: number; points: { hz: number | null }[] }

export function localPlayback(clip: Recording, scale: Scale, steps: number, signal: AbortSignal) {
  const pitches = clip.points.flatMap(p => p.hz ? [p.hz] : [])
  const ratio = shiftRatio(pitches, scale, steps)
  return new Promise<Float32Array>((resolve, reject) => {
    signal.throwIfAborted()
    const worker = new ShiftWorker()
    function finish() {
      worker.terminate()
      signal.removeEventListener('abort', abort)
    }
    function abort() {
      finish()
      reject(signal.reason)
    }
    signal.addEventListener('abort', abort)
    worker.onmessage = event => {
      finish()
      resolve(event.data)
    }
    worker.onerror = () => {
      finish()
      reject(new Error('Could not shift recording on this device.'))
    }
    // Structured cloning keeps the original available for replay.
    worker.postMessage({ audio: clip.audio, sampleRate: clip.sampleRate, ratio })
  })
}
