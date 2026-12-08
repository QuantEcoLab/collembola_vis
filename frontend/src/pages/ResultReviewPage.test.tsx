import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import ResultReviewPage from './ResultReviewPage'
import { BODY_MASK_RULE, CENTERLINE_METHOD, type Job } from '../api/types'
import * as api from '../api/client'

vi.mock('../api/client', () => ({ getJob: vi.fn(), getImage: vi.fn(), downloadMeasurementExport: vi.fn(),
  imageUrl: (_id: string, file: string) => '/image/' + file,
  outputFileUrl: (id: string, file: string) => '/outputs/' + id + '/' + file }))
vi.mock('../components/ImageViewer', () => ({ default: ({ transformOverlay }: { transformOverlay?: React.ReactNode }) => <div>{transformOverlay}</div> }))
const image = { image_id: 'photo', filename: 'photo.png', path: '/photo.png', thumbnail_path: null, width: 100, height: 80 }
const job: Job = { id: 'new-copy', type: 'contours', status: 'completed', progress: 1, message: '', error: null,
  created_at: '', started_at: '', completed_at: '', result: { image_id: 'photo', measurement_method: CENTERLINE_METHOD,
    body_mask_rule: BODY_MASK_RULE, contours_path: '/new/contours.json', csv_path: '/new/measurements.csv', excel_path: '/new/measurements.xlsx',
    measurements: [0, 233].map(detection_id => ({ detection_id, measurement_method: CENTERLINE_METHOD, volume_mm3: .01, calibration_um_per_px: 8 })) } }
const contours = [0, 233].map(detection_id => ({ detection_id, body_mask_rule: BODY_MASK_RULE, bbox: [0, 0, 15, 15],
  contours: [[[1, 1], [12, 1], [12, 12], [1, 12]]], centerline: [[2, 4], [10, 4]],
  removed_branches: [[[4, 4], [4, 11]]], cross_sections: [{ left: [5, 1], right: [5, 12] }] }))
function page() { return render(<MemoryRouter initialEntries={['/results/new-copy?detection=234']}>
  <Routes><Route path="/results/:jobId" element={<ResultReviewPage />} /></Routes></MemoryRouter>) }
beforeEach(() => {
  vi.clearAllMocks()
  localStorage.setItem('workspace', JSON.stringify({ state: { measureJobId: 'old-job', contourJobId: 'old-job' } }))
  vi.mocked(api.getJob).mockResolvedValue(job)
  vi.mocked(api.getImage).mockResolvedValue(image)
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ image_id: 'photo', body_mask_rule: BODY_MASK_RULE, organisms: contours }) }))
})
describe('Job-bound final View Results', () => {
  it('loads the exact new job despite a stale persisted workspace and never renders pink diagnostics', async () => {
    const stored = localStorage.getItem('workspace')
    const { container } = page()
    await screen.findByText(/Job new-copy/)
    expect(api.getJob).toHaveBeenCalledWith('new-copy')
    expect(screen.getByTestId('selected-contour')).toHaveAttribute('data-detection-id', '233')
    expect(screen.getByText(/Detection ID 234 ·/)).toBeInTheDocument()
    expect(screen.getByTestId('selected-contour').querySelector('polygon')).toHaveAttribute('points', '1,1 12,1 12,12 1,12')
    expect(container.querySelector('[stroke="#ff32ca"]')).toBeNull()
    expect(screen.getByTestId('selected-contour').querySelectorAll('polyline')).toHaveLength(1)
    expect(contours[1].removed_branches).toHaveLength(1) // Kept in diagnostic data, never the final overlay.
    fireEvent.click(screen.getByText('1'))
    await waitFor(() => expect(screen.getByTestId('selected-contour')).toHaveAttribute('data-detection-id', '0'))
    expect(localStorage.getItem('workspace')).toBe(stored)
  })
  it('rejects a historical same-method job rather than presenting its old mask as recomputed', async () => {
    vi.mocked(api.getJob).mockResolvedValue({ ...job, result: { ...job.result, body_mask_rule: undefined } })
    page()
    expect(await screen.findByRole('alert')).toHaveTextContent('A new measurement job is required')
  })
  it('rejects a mismatched saved contour version', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ image_id: 'photo', organisms: contours }) }))
    page()
    expect(await screen.findByRole('alert')).toHaveTextContent('Contours do not match')
    expect(screen.queryByTestId('selected-contour')).not.toBeInTheDocument()
  })
})
