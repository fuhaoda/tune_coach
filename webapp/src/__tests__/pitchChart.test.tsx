import { fireEvent, render } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import PitchChart, { computeTimeWindow, mapPitchYToDisplay } from '../components/PitchChart'

describe('pitch chart helpers', () => {
  it('computes scrolling time window from nowSec', () => {
    expect(computeTimeWindow(24, 24)).toEqual({ minT: 0, maxT: 24 })
    expect(computeTimeWindow(3, 24)).toEqual({ minT: -21, maxT: 3 })
  })

  it('maps pitch to display coordinates', () => {
    expect(mapPitchYToDisplay(6)).toBeCloseTo(6)
    expect(mapPitchYToDisplay(7)).toBeCloseTo(7)
    expect(mapPitchYToDisplay(20)).toBeCloseTo(20)
  })

  it('rescales the pitch rows when a saved or paused chart changes size', () => {
    const { getByLabelText } = render(
      <PitchChart points={[]} showCentCurve={false} nowSec={5} showTimeAxis={false} />
    )
    const canvas = getByLabelText('Pitch chart') as HTMLCanvasElement
    const ctx = canvas.getContext('2d')!
    const labels = vi.spyOn(ctx, 'fillText')
    vi.spyOn(canvas, 'getContext').mockImplementation(() => ctx)
    vi.spyOn(canvas, 'clientWidth', 'get').mockReturnValue(720)
    const height = vi.spyOn(canvas, 'clientHeight', 'get')
    for (const pixels of [648, 460]) {
      height.mockReturnValue(pixels)
      labels.mockClear()
      fireEvent.resize(window)
      expect(canvas.height).toBe(pixels * window.devicePixelRatio)
      expect(labels).toHaveBeenCalledTimes(21)
      const gap = labels.mock.calls[0][2] - labels.mock.calls[1][2]
      expect(gap).toBeCloseTo(pixels === 648 ? 29.9 : 21.0, 1)
    }
  })

  it('toggles pause when chart is clicked', () => {
    const onTogglePause = vi.fn()
    const { getByLabelText } = render(
      <PitchChart points={[]} showCentCurve={false} nowSec={5} onTogglePause={onTogglePause} />
    )

    fireEvent.click(getByLabelText('Pitch chart'))
    expect(onTogglePause).toHaveBeenCalledTimes(1)
  })
})
