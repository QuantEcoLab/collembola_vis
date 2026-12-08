import { useEffect, useMemo, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { downloadMeasurementExport, getImage, getJob, imageUrl, outputFileUrl } from '../api/client'
import { BODY_MASK_RULE, CENTERLINE_METHOD, type ImageInfo, type Job, type OrganismContour } from '../api/types'
import { MeasurementModal } from '../components/MeasurementModal'
import ContourHighlight from '../components/ContourHighlight'
import ImageViewer from '../components/ImageViewer'

interface ReviewData {
  job: Job
  image: ImageInfo
  contours: OrganismContour[]
  measurements: Record<string, number | string | boolean | null>[]
  csvFilename: string
  excelFilename: string
}

/** A job-bound result view. Never loads a localStorage job or updates project links. */
export default function ResultReviewPage() {
  const { jobId } = useParams()
  const [params] = useSearchParams()
  const [loaded, setLoaded] = useState<ReviewData | null>(null)
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [open, setOpen] = useState(true)
  useEffect(() => {
    let cancelled = false
    setLoaded(null); setError(null); setOpen(true)
    async function load() {
      const job = await getJob(jobId!)
      if (job.status !== 'completed' || job.result.measurement_method !== CENTERLINE_METHOD || job.result.body_mask_rule !== BODY_MASK_RULE) {
        throw new Error('This job does not contain a recalculated whole original component. A new measurement job is required; historical geometry cannot be displayed as new.')
      }
      if (typeof job.result.image_id !== 'string' || typeof job.result.contours_path !== 'string'
        || typeof job.result.csv_path !== 'string' || typeof job.result.excel_path !== 'string' || !Array.isArray(job.result.measurements)) {
        throw new Error('The saved job has incomplete measurement data.')
      }
      const measurements = job.result.measurements as ReviewData['measurements']
      const image = await getImage(job.result.image_id)
      const name = job.result.contours_path.split(/[\\/]/).pop()!
      const response = await fetch(outputFileUrl(job.id, name), { cache: 'no-store' })
      if (!response.ok) throw new Error('Final contours for this job are unavailable.')
      const data = await response.json()
      if (data.image_id !== image.image_id || data.body_mask_rule !== BODY_MASK_RULE || data.organisms.some((g: OrganismContour) => g.body_mask_rule !== BODY_MASK_RULE)) {
        throw new Error('Contours do not match the image and body mask version of the selected job.')
      }
      if (!cancelled) {
        setLoaded({ job, image, contours: data.organisms, measurements,
          csvFilename: job.result.csv_path.split(/[\\/]/).pop()!, excelFilename: job.result.excel_path.split(/[\\/]/).pop()! })
        const internalId = Number(params.get('detection') ?? '1') - 1
        const index = measurements.findIndex(r => r.detection_id === internalId)
        setSelectedIndex(index >= 0 ? index : 0)
      }
    }
    void load().catch(e => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true }
  }, [jobId, params])
  const selected = useMemo(() => loaded && selectedIndex != null
    ? loaded.contours.find(g => g.detection_id === loaded.measurements[selectedIndex]?.detection_id) ?? null : null, [loaded, selectedIndex])
  const box = selected ? { x1: selected.bbox[0], y1: selected.bbox[1], x2: selected.bbox[2], y2: selected.bbox[3] } : null
  return <main className="p-6 bg-white text-gray-900 min-h-screen">
    <h1 className="font-semibold">View Results · Job {jobId}</h1>
    <Link to="/workspace" className="underline">Workspace</Link>
    {error && <p role="alert">{error}</p>}
    {!loaded && !error && <p>Loading recalculated results…</p>}
    {loaded && <>
      <p>{loaded.image.filename} · {loaded.measurements.length} organisms · whole original connected component</p>
      <button onClick={() => setOpen(true)} className="border rounded p-2">View Results</button>
      <MeasurementModal isOpen={open} onClose={() => setOpen(false)} data={loaded.measurements}
        selectedIndex={selectedIndex} onRowClick={setSelectedIndex} measurementDone={true}
        resultJobId={loaded.job.id} bodyMaskRule={BODY_MASK_RULE}
        onExport={format => {
          const filename = format === 'csv' ? loaded.csvFilename : loaded.excelFilename
          void downloadMeasurementExport(loaded.job.id, format, filename).catch(e => setError(e.message))
        }} selectionPreview={selected && <ImageViewer src={imageUrl(loaded.image.image_id, loaded.image.filename)}
          alt="Final connected component" className="h-full" focusBox={box}
          transformOverlay={<ContourHighlight contour={selected} width={loaded.image.width} height={loaded.image.height} />} />} />
    </>}
  </main>
}
