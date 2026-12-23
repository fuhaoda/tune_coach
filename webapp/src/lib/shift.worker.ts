import { shiftAudio } from './browserShift'

self.onmessage = ({ data }) => {
  const result = shiftAudio(data.audio, data.sampleRate, data.ratio)
  self.postMessage(result, { transfer: [result.buffer] })
}
