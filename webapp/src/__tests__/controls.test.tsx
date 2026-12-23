import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import NumberField from '../components/NumberField'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('practice controls', () => {
  it('commits BPM only after editing and clamps at the end', () => {
    const onCommit = vi.fn()
    render(<NumberField min={50} max={160} value={96} onCommit={onCommit} />)
    const input = screen.getByRole('spinbutton')
    input.focus()
    for (const value of ['1', '12', '120']) fireEvent.change(input, { target: { value } })
    expect(onCommit).not.toHaveBeenCalled()
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(onCommit).toHaveBeenCalledWith(120)
    fireEvent.change(input, { target: { value: '300' } })
    fireEvent.blur(input)
    expect(onCommit).toHaveBeenCalledWith(160)
  })

  it('keeps C unchanged when switching key and while typing a draft', () => {
    render(<App />)
    const input = screen.getByRole('spinbutton', { name: 'Base C' })
    fireEvent.change(screen.getByRole('combobox', { name: 'Key' }), { target: { value: '2' } })
    expect(screen.getByText('1 = 146.8 Hz')).toBeInTheDocument()
    expect(input).toHaveValue(130.8)
    fireEvent.change(input, { target: { value: '1' } })
    expect(screen.getByText('1 = 146.8 Hz')).toBeInTheDocument()
    fireEvent.change(input, { target: { value: '' } })
    fireEvent.blur(input)
    expect(input).toHaveValue(130.8)
  })

  it('stops a late microphone stream if Stop wins the permission race', async () => {
    let resolveMic!: (stream: MediaStream) => void
    const capture = new Promise<MediaStream>(resolve => { resolveMic = resolve })
    const getUserMedia = vi.fn(() => capture)
    const stop = vi.fn()
    vi.stubGlobal('navigator', { mediaDevices: { getUserMedia } })
    vi.stubGlobal('AudioContext', class {
      sampleRate = 48000
      state = 'running'
      audioWorklet = { addModule: vi.fn() }
      close = vi.fn()
    })
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Start' }))
    expect(getUserMedia).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    await act(async () => {
      resolveMic({ getTracks: () => [{ stop }] } as unknown as MediaStream)
    })
    expect(stop).toHaveBeenCalledOnce()
    expect(screen.getByRole('button', { name: 'Start' })).toBeEnabled()
    expect(screen.queryByText('Listening...')).toBeNull()
  })

  it('only the Pages build preloads the worklet and never opens input before Start', async () => {
    vi.useFakeTimers()
    const getUserMedia = vi.fn().mockRejectedValue(new DOMException('Denied', 'NotAllowedError'))
    const enumerateDevices = vi.fn().mockResolvedValue([])
    const addModule = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal('URL', { createObjectURL: () => 'blob:test', revokeObjectURL: vi.fn() })
    vi.stubGlobal('navigator', { mediaDevices: { enumerateDevices, getUserMedia } })
    vi.stubGlobal('AudioContext', class {
      sampleRate = 48000
      state = 'suspended'
      resume = vi.fn(() => new Promise(() => {}))
      audioWorklet = { addModule }
      close = vi.fn()
    })
    render(<App />)
    await act(async () => { await vi.advanceTimersByTimeAsync(2000) })
    const pages = import.meta.env.MODE === 'pages'
    expect(enumerateDevices).toHaveBeenCalledTimes(pages ? 1 : 0)
    expect(addModule).toHaveBeenCalledTimes(pages ? 1 : 0)
    expect(getUserMedia).not.toHaveBeenCalled()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Start' })) })
    expect(getUserMedia).toHaveBeenCalledOnce()
    expect(addModule).toHaveBeenCalledOnce()
    expect(screen.getByText(/Microphone blocked/)).toBeInTheDocument()
  })

  it('reports denied mic access and allows retry', async () => {
    vi.stubGlobal('AudioContext', class {
      sampleRate = 48000
      state = 'running'
      audioWorklet = { addModule: vi.fn() }
      close = vi.fn()
    })
    const denied = vi.fn().mockRejectedValue(new DOMException('Denied', 'NotAllowedError'))
    vi.stubGlobal('navigator', { mediaDevices: { getUserMedia: denied } })
    render(<App />)
    const start = screen.getByRole('button', { name: 'Start' })
    fireEvent.click(start)
    await waitFor(() => expect(screen.getByText(/Microphone blocked/)).toBeInTheDocument())
    expect(start).toBeEnabled()
    expect(denied).toHaveBeenCalledTimes(1)
  })
})
