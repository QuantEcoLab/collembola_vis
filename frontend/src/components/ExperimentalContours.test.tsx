import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { WorkspaceSidebar } from './WorkspaceSidebar'
import ExperimentalContourAction from './ExperimentalContourAction'
import MeasurementTable from './MeasurementTable'
import VolumeSummary from './VolumeSummary'
import { CENTERLINE_METHOD } from '../api/types'

describe('Experimental contour controls and measurement presentation', () => {
  it('keeps the new button after every original left-column control, including Reset', () => {
    const { container } = render(<WorkspaceSidebar
      imageFilename="photo.jpg" imageWidth={100} imageHeight={80} umPerPixel={8.57} setUmPerPixel={vi.fn()}
      calibrated={false} calibrationMode={false} calibrationPointCount={0} calibrationError={null} calibrationMessage={null}
      onStartCalibration={vi.fn()} onCancelCalibration={vi.fn()} detectionDone={true} detectionJob={null}
      detectionError={null} onRunDetection={vi.fn()} onAdvancedSettings={vi.fn()} annotationsSaved={false} boxCount={3}
      measurementDone={true} measureJob={null} measureError={null}
      onRunMeasurement={vi.fn()} csvDataLength={2} onReset={vi.fn()}
      contourBusy={false} contourJob={null} contourError={null} onRunContours={vi.fn()}
      volumeSummary={null}
    />)
    const buttons = Array.from(container.querySelectorAll('button'))
    expect(buttons.at(-1)).toHaveTextContent('Generate Contours')
    const reset = screen.getByRole('button', { name: /Reset Workspace/ }) as HTMLButtonElement
    expect(buttons.indexOf(reset)).toBeLessThan(buttons.length - 1)
    expect(screen.getByRole('button', { name: /Advanced Settings/ })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /View Results/ })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Re-run Measurement' })).toBeInTheDocument()
    expect(screen.getByText('2 organisms measured')).toBeInTheDocument()
    expect(screen.queryByText('Fast Ellipse')).not.toBeInTheDocument()
  })

  it('disables repeat clicks and keeps errors above the final button', () => {
    const run = vi.fn()
    const { container } = render(<ExperimentalContourAction busy={true} job={null} error="Processing failed" onRun={run} />)
    const button = screen.getByRole('button')
    expect(button).toBeDisabled()
    fireEvent.click(button)
    expect(run).not.toHaveBeenCalled()
    expect(container.firstElementChild?.lastElementChild).toBe(button)
    expect(screen.getByRole('alert')).toHaveTextContent('Processing failed')
  })

  it('shows pixel measurements and unavailable volume without calibration', () => {
    render(<MeasurementTable data={[{ detection_id: 17, segmentation_confidence: .9, volume_mm3: null, volume_unit: 'unavailable',
      length_px: 20, width_px: 6, area_px: 100, perimeter_px: 45, length_mm: null, width_mm: null,
      calibration_um_per_px: null, dedup_status: 'kept', touches_crop_edge: true, warning: 'Rub', model_name: 'exp03_no_os', measurement_method: CENTERLINE_METHOD }]} />)
    expect(screen.getByText('Curved length (px)')).toBeInTheDocument()
    expect(screen.queryByText('Curved length (mm)')).not.toBeInTheDocument()
    expect(screen.getByText('Unavailable')).toBeInTheDocument()
    expect(screen.queryByText('Dodir ruba cropa')).not.toBeInTheDocument()
  })

  it('emphasizes calibrated volume and maps row selection to the original data index after sorting', () => {
    const click = vi.fn()
    render(<MeasurementTable onRowClick={click} data={[
      { detection_id: 17, segmentation_confidence: .9, volume_mm3: .00000234, calibration_um_per_px: 8.57, model_name: 'exp03_no_os', measurement_method: CENTERLINE_METHOD },
      { detection_id: 4, segmentation_confidence: .9, volume_mm3: .00000123, calibration_um_per_px: 8.57, model_name: 'exp03_no_os', measurement_method: CENTERLINE_METHOD },
    ]} />)
    expect(screen.getByText('0.00000234').closest('td')).toHaveClass('text-gray-900')
    fireEvent.click(screen.getByText('Detection ID'))
    fireEvent.click(screen.getByText('Detection ID'))
    fireEvent.click(screen.getByText('5').closest('tr')!)
    expect(click).toHaveBeenCalledWith(1)
  })

  it('shows only final mask count, formula and total without inventing an uncalibrated volume', () => {
    render(<VolumeSummary summary={{ count: 2, total: null }} />)
    expect(screen.getByText(/Final organisms with masks:/)).toHaveTextContent('Final organisms with masks: 2')
    expect(screen.getByText('V = Σ π × (wᵢ / 2)² × Δlᵢ')).toBeInTheDocument()
    expect(screen.getByText(/Total estimated organism volume:/)).toHaveTextContent('— mm³')
    expect(screen.getByTestId('volume-summary')).not.toHaveTextContent(/reliable|mean|median|minimum|maximum|calibration/i)
    expect(screen.queryByText('0 mm³')).not.toBeInTheDocument()
  })

  it('does not render archived-method values and clearly marks an excluded current-method candidate', () => {
    const { rerender } = render(<MeasurementTable data={[{ volume_mm3: 98765, model_name: 'exp03_no_os', length_mm: 321 }]} />)
    expect(screen.queryByText('98765')).not.toBeInTheDocument()
    expect(screen.getByText('Run centerline measurement to view results.')).toBeInTheDocument()
    rerender(<MeasurementTable data={[{ detection_id: 8, volume_mm3: .25, calibration_um_per_px: 8,
      measurement_method: CENTERLINE_METHOD, measurement_reliable: false, measurement_status: 'nepouzdano',
      volume_included: false, warning: 'Maska dodiruje rub cropa' }]} />)
    expect(screen.getByText('0.25').closest('tr')).toHaveClass('bg-white', 'text-gray-900')
    expect(screen.queryByText('nepouzdano')).not.toBeInTheDocument()
    expect(screen.queryByText('U ukupnom volumenu')).not.toBeInTheDocument()
  })

  it('shows one-based IDs with neutral selected borders and no status or volume coloring', () => {
    const click = vi.fn()
    const rows = [{ detection_id: 0, volume_mm3: .25, calibration_um_per_px: 8,
      measurement_method: CENTERLINE_METHOD, measurement_reliable: false },
    { detection_id: 17, volume_mm3: .5, calibration_um_per_px: 8,
      measurement_method: CENTERLINE_METHOD, measurement_reliable: true }]
    const { container } = render(<MeasurementTable data={rows} selectedIndex={0} onRowClick={click} />)
    const selected = screen.getByText('1').closest('tr')!
    expect(selected).toHaveAttribute('aria-selected', 'true')
    expect(selected).toHaveClass('bg-white', 'outline-gray-400', 'hover:bg-gray-50')
    expect(screen.getByText('18')).toBeInTheDocument()
    fireEvent.click(screen.getByText('1'))
    expect(click).toHaveBeenCalledWith(0)
    expect(rows[0].detection_id).toBe(0)
    expect(container.querySelector('table')!.className).not.toMatch(/violet|amber|orange|blue|red/)
    for (const cell of container.querySelectorAll('td, th, tbody tr')) {
      expect(cell.className).not.toMatch(/violet|amber|orange|blue|red|yellow/)
      expect(cell).toHaveClass('text-gray-900')
    }
  })

  it('omits the five presentation-only fields from Columns even after All and Default, preserving original data', () => {
    const row = Object.freeze({ detection_id: 8, volume_mm3: .25, calibration_um_per_px: 8,
      measurement_method: CENTERLINE_METHOD, measurement_reliable: false, measurement_status: 'nepouzdano',
      volume_included: false, warning: 'Rub', dedup_status: 'kept', touches_crop_edge: true,
      segmentation_confidence: .9 })
    render(<MeasurementTable data={[row]} />)
    const removed = ['Pouzdanost', 'U ukupnom volumenu', 'Upozorenje', 'Dedup', 'Dodir ruba cropa',
      'measurement_status', 'measurement_reliable', 'volume_included', 'warning', 'dedup_status', 'touches_crop_edge']
    const checkRemoved = () => removed.forEach(label => expect(screen.queryByText(label)).not.toBeInTheDocument())
    checkRemoved()
    fireEvent.click(screen.getByRole('button', { name: 'Columns' }))
    checkRemoved()
    expect(screen.getByRole('checkbox', { name: 'segmentation_confidence' })).toBeInTheDocument()
    expect(screen.queryByRole('checkbox', { name: 'measurement_reliable' })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'All' }))
    checkRemoved()
    expect(screen.getByText('Seg. confidence')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Default' }))
    checkRemoved()
    expect(row).toMatchObject({ measurement_status: 'nepouzdano', volume_included: false,
      warning: 'Rub', dedup_status: 'kept', touches_crop_edge: true })
  })
})
