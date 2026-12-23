class MicForwarderProcessor extends AudioWorkletProcessor {
  constructor() {
    super()
    // Batch four render quanta at 48 kHz, about 11 ms per message.
    this.size = Math.min(1024, Math.max(128, Math.round(sampleRate / 48000 * 4) * 128))
    this.buffer = new Float32Array(this.size)
    this.filled = 0
  }
  process(inputs) {
    const mono = inputs[0]?.[0]
    if (!mono) return true
    let offset = 0
    while (offset < mono.length) {
      const n = Math.min(this.size - this.filled, mono.length - offset)
      this.buffer.set(mono.subarray(offset, offset + n), this.filled)
      offset += n
      this.filled += n
      if (this.filled === this.size) {
        this.port.postMessage(this.buffer, [this.buffer.buffer])
        this.buffer = new Float32Array(this.size)
        this.filled = 0
      }
    }
    return true
  }
}

registerProcessor('mic-forwarder', MicForwarderProcessor)
