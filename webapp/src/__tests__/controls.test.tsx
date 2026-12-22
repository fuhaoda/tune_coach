import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import NumberField from '../components/NumberField'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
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
