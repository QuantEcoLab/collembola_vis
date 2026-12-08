import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import WorkspacePage from './WorkspacePage'
import { useWorkspaceStore } from '../store/workspaceStore'
import { useCalibrationStore } from '../store/calibrationStore'
import { useJobStore } from '../store/jobStore'
import { useProjectStore } from '../store/projectStore'
import type { Job } from '../api/types'
import { CENTERLINE_METHOD } from '../api/types'
import * as api from '../api/client'

vi.mock('../api/client', () => ({
  runContours: vi.fn(), getJob: vi.fn(), getCalibration: vi.fn(), getProject: vi.fn(), getImage: vi.fn(), downloadMeasurementExport: vi.fn(),
  getContourSource: vi.fn(),
  getContourOverview: vi.fn(),
  runDetection: vi.fn(), runMeasurement: vi.fn(), manualCalibrate: vi.fn(), updateProjectImageJobs: vi.fn(),
  imageUrl: (_id: string, name: string) => '/image/' + name,
  outputFileUrl: (id: string, name: string) => '/outputs/' + id + '/' + name,
}))
vi.mock('../hooks/useJob', async () => {
  const { useJobStore: store } = await import('../store/jobStore')
  return { useJobProgress: (id: string | null) => store(s => id ? s.jobs[id] : undefined) }
})
vi.mock('../hooks/useRefinement', () => ({ useRefinement: () => ({ boxes: [], selectedId: null, annotationsSaved: false,
  restoredSourceJobId: null, selectBox: vi.fn(), toggleBox: vi.fn(), removeBox: vi.fn(), saveAnnotations: vi.fn(),
  acceptedCount: 0, rejectedCount: 0, addedCount: 0, drawingBox: null,
}) }))
vi.mock('../components/ImageUploader', () => ({ default: () => <div>Image uploader</div> }))
vi.mock('../components/ImageViewer', () => ({ default: ({ transformOverlay, src }: { transformOverlay?: React.ReactNode; src: string }) => <div data-testid="image-viewer" data-src={src}>{transformOverlay}</div> }))

const photo = { image_id: 'photo1', filename: 'photo.png', path: '/photo.png', thumbnail_path: null, width: 100, height: 80 }
const measurement = { detection_id: 17, segmentation_confidence: .95, volume_mm3: null, volume_unit: 'nije dostupan bez kalibracije',
  measurement_method: CENTERLINE_METHOD, measurement_reliable: true, measurement_status: 'pouzdano', volume_included: false,
  length_px: 20, width_px: 5, area_px: 70, perimeter_px: 40, calibration_um_per_px: null,
  dedup_status: 'kept', touches_crop_edge: false, model_name: 'exp03_no_os' }
function completed(id = 'contour1', calibrated = false): Job {
  return { id, type: 'contours', status: 'completed', progress: 1, message: 'Done', error: null,
    created_at: '', started_at: '', completed_at: '', result: {
       image_id: photo.image_id, model_name: 'exp03_no_os', csv_path: '/output/measures.csv',
       measurement_method: CENTERLINE_METHOD,
      excel_path: '/output/measures.xlsx', overlay_path: '/output/overlay.jpg', contours_path: '/output/contours.json',
      calibration_um_per_px: calibrated ? 10 : null, num_organisms: 1,
      measurements: [{ ...measurement, volume_mm3: calibrated ? .00003 : null, calibration_um_per_px: calibrated ? 10 : null }],
      volume_summary: { available: calibrated, count: calibrated ? 1 : 0, unit: calibrated ? 'mm³' : null,
        mean: calibrated ? .00003 : null, median: calibrated ? .00003 : null, min: calibrated ? .00003 : null,
        max: calibrated ? .00003 : null, total: calibrated ? .00003 : null },
    } }
}
function renderPage() { return render(<MemoryRouter><WorkspacePage /></MemoryRouter>) }

beforeEach(() => {
  vi.clearAllMocks()
  localStorage.clear()
  useWorkspaceStore.getState().reset()
  useCalibrationStore.getState().clear()
  useJobStore.setState({ jobs: {} })
  useProjectStore.setState({ currentProjectId: null, currentProjectName: null })
  vi.mocked(api.getCalibration).mockRejectedValue(new Error('no image calibration'))
  vi.mocked(api.getContourSource).mockResolvedValue({ job_id: null, measurement_method: null })
  vi.mocked(api.getContourOverview).mockResolvedValue(new Blob(['external contours'], { type: 'image/jpeg' }))
  URL.createObjectURL = vi.fn(() => 'blob:outer-contours')
  URL.revokeObjectURL = vi.fn()
  vi.mocked(api.getJob).mockResolvedValue(completed())
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ organisms: [
     { detection_id: 17, bbox: [5, 5, 25, 45], contours: [[[5, 5], [25, 5], [25, 45]]],
       centerline: [[10, 10], [15, 25]], cross_sections: [{ left: [8, 15], right: [18, 15] }],
       removed_branches: [[[15, 25], [20, 22]]] },
  ] }) }))
})

describe('Workspace contour request and result workflow', () => {
  it('uses all final mask estimates rather than the reliability-filtered backend summary', async () => {
    const job = completed('all-masks', true)
    job.result.measurements = [
      { ...measurement, detection_id: 17, volume_mm3: .25, measurement_reliable: true, volume_included: true },
      { ...measurement, detection_id: 18, volume_mm3: .75, measurement_reliable: false, volume_included: false },
      { ...measurement, detection_id: 19, volume_mm3: 100, measurement_reliable: true, volume_included: true },
    ]
    job.result.volume_summary = { available: true, total: .25, count: 1, reliable_count: 1, excluded_count: 1 }
    job.result.num_organisms = 3
    const contour = { bbox: [0, 0, 5, 5], contours: [[[0, 0], [5, 0], [5, 5]]] }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ organisms: [
      { ...contour, detection_id: 17 }, { ...contour, detection_id: 18, measurement_reliable: false },
      { ...contour, detection_id: 19, contours: [] },
    ] }) }))
    useWorkspaceStore.setState({ image: photo, measureJobId: job.id })
    useCalibrationStore.getState().setImageCalibration(photo.image_id, 10)
    useJobStore.getState().updateJob(job)
    renderPage()
    const summary = await screen.findByTestId('volume-summary')
    expect(summary).toHaveTextContent('Final organisms with masks: 2')
    expect(summary).toHaveTextContent('Total estimated organism volume: 1 mm³')
    expect(summary).not.toHaveTextContent(/reliable|excluded|calibration|mean|median/i)
    expect(screen.getAllByRole('button', { name: 'View Results' })).toHaveLength(1)
    expect(screen.queryByRole('link', { name: /dataset/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Save for Future Training' })).not.toBeInTheDocument()
  })

  it('reports missing image without making a backend request', () => {
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: 'Generate Contours' }))
    expect(screen.getByRole('alert')).toHaveTextContent('Please load an image first')
    expect(api.runContours).not.toHaveBeenCalled()
  })

  it('posts only image and confirmed calibration; ignores the old global default and duplicate clicks', async () => {
    useWorkspaceStore.getState().setImage(photo)
    useCalibrationStore.getState().setUmManual(8.57) // Belongs to a previous image, not proof for this one.
    let finish!: (value: { job_id: string; status: string; model_name: string }) => void
    vi.mocked(api.runContours).mockImplementation(() => new Promise(resolve => { finish = resolve }))
    renderPage()
    const button = screen.getByRole('button', { name: 'Generate Contours' })
    fireEvent.click(button)
    fireEvent.click(button)
    expect(api.runContours).toHaveBeenCalledTimes(1)
    expect(api.runContours).toHaveBeenCalledWith({ image_id: photo.image_id, um_per_pixel: null })
    expect(button).toBeDisabled()
    await act(async () => { finish({ job_id: 'contour1', status: 'pending', model_name: 'exp03_no_os' }) })
    act(() => useJobStore.getState().updateJob({ ...completed(), status: 'failed', error: 'Segmentation failed' }))
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('Segmentation failed'))
    expect(screen.getByRole('button', { name: 'Generate Contours' })).toBeEnabled()
  })

  it('loads automatic measurement results and highlights the correct detection ID rather than its row index', async () => {
    useWorkspaceStore.setState({ image: photo, contourJobId: 'contour1' })
    useJobStore.getState().updateJob(completed())
    renderPage()
    await waitFor(() => expect(screen.getByTestId('volume-summary')).toHaveTextContent('Final organisms with masks: 1'))
    await waitFor(() => expect(screen.getByTestId('image-viewer')).toHaveAttribute('data-src', 'blob:outer-contours'))
    expect(screen.queryByTestId('selected-centerline')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /View Results/ }))
    fireEvent.click(await screen.findByText('18'))
    await waitFor(() => expect(screen.getByTestId('selected-contour')).toHaveAttribute('data-detection-id', '17'))
    expect(screen.getByTestId('selected-centerline')).toBeInTheDocument()
    expect(screen.getByTestId('selected-contour')).toHaveAttribute('aria-label', 'Detection ID 18')
    expect(screen.getByText(/Detection ID 18 ·/)).toBeInTheDocument()
    const viewers = screen.getAllByTestId('image-viewer')
    expect(viewers[0]).toHaveAttribute('data-src', 'blob:outer-contours')
    expect(viewers[0].querySelector('svg')).toBeNull()
    expect(viewers[1]).toHaveAttribute('data-src', '/image/photo.png')
    expect(viewers[1].querySelectorAll('line')).toHaveLength(1)
    expect(viewers[1].querySelectorAll('polyline')).toHaveLength(1)
    expect(viewers[1].querySelector('[stroke="#ff32ca"]')).toBeNull()
    expect(screen.getByText('Unavailable')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'CSV' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Excel' })).toBeEnabled()
    vi.mocked(api.downloadMeasurementExport).mockResolvedValue(undefined)
    fireEvent.click(screen.getByRole('button', { name: 'CSV' }))
    fireEvent.click(screen.getByRole('button', { name: 'Excel' }))
    expect(api.downloadMeasurementExport).toHaveBeenCalledWith('contour1', 'csv', 'measures.csv')
    expect(api.downloadMeasurementExport).toHaveBeenCalledWith('contour1', 'excel', 'measures.xlsx')
    fireEvent.click(screen.getByTitle('Close (Esc)'))
    expect(screen.queryByTestId('selected-centerline')).not.toBeInTheDocument()
    const view = screen.getAllByRole('combobox').find(element => Array.from((element as HTMLSelectElement).options).some(option => option.value === 'raw'))!
    fireEvent.change(view, { target: { value: 'raw' } })
    await waitFor(() => expect(screen.queryByTestId('selected-contour')).not.toBeInTheDocument())
    expect(view).toHaveValue('raw')
    fireEvent.change(view, { target: { value: 'contours' } })
    await waitFor(() => expect(screen.getByTestId('image-viewer')).toHaveAttribute('data-src', 'blob:outer-contours'))
    expect(screen.queryByTestId('selected-contour')).not.toBeInTheDocument()
    expect(screen.queryByTestId('selected-centerline')).not.toBeInTheDocument()
    expect(api.runMeasurement).not.toHaveBeenCalled()
  })

  it('changing calibration requests measurement from saved masks, never a new detector run', async () => {
    useWorkspaceStore.setState({ image: photo, contourJobId: 'contour1' })
    useJobStore.getState().updateJob(completed())
    vi.mocked(api.runContours).mockResolvedValue({ job_id: 'recalibrated', status: 'pending', model_name: 'exp03_no_os' })
    renderPage()
    await waitFor(() => expect(screen.getByTestId('volume-summary')).toBeInTheDocument())
    fireEvent.change(screen.getByRole('spinbutton'), { target: { value: '10' } })
    await waitFor(() => expect(api.runContours).toHaveBeenCalledWith({ image_id: photo.image_id, um_per_pixel: 10, source_contour_job_id: 'contour1' }), { timeout: 2500 })
    expect(api.runDetection).not.toHaveBeenCalled()
    act(() => useJobStore.getState().updateJob(completed('recalibrated', true)))
    await waitFor(() => expect(screen.getByTestId('volume-summary')).toHaveTextContent('0.00003 mm³'))
    expect(screen.getByTestId('volume-summary')).not.toHaveTextContent('µm/px')
  })

  it('after a new detection run, contours send the current detections so masks of older boxes are not reused', async () => {
    const detection: Job = { id: 'det-new', type: 'detection', status: 'completed', progress: 1, message: 'Done', error: null,
      created_at: '', started_at: '', completed_at: '', result: { image_id: photo.image_id, csv_path: '/output/det.csv' } }
    useWorkspaceStore.setState({ image: photo, detectionJobId: 'det-new' })
    useJobStore.getState().updateJob(detection)
    vi.mocked(api.getContourSource).mockResolvedValue({ job_id: 'masks-from-old-boxes', measurement_method: CENTERLINE_METHOD })
    vi.mocked(api.runContours).mockResolvedValue({ job_id: 'contour2', status: 'pending', model_name: 'exp03_no_os' })
    renderPage()
    await waitFor(() => expect(api.getContourSource).toHaveBeenCalledWith(photo.image_id))
    await act(async () => { await Promise.resolve() })
    fireEvent.click(screen.getByRole('button', { name: 'Generate Contours' }))
    await waitFor(() => expect(api.runContours).toHaveBeenCalledWith({ image_id: photo.image_id, um_per_pixel: null,
      detection_job_id: 'det-new', source_contour_job_id: 'masks-from-old-boxes' }))
  })
})
