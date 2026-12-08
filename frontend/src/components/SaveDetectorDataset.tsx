import { useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { saveDetectorDataset } from '../api/client'
import type { AnnotatedBox } from '../api/types'

export default function SaveDetectorDataset({ imageId, sourceJobId, boxes, disabled }: {
  imageId: string; sourceJobId: string | null; boxes: AnnotatedBox[]; disabled: boolean
}) {
  const [source, setSource] = useState('')
  const [busy, setBusy] = useState(false)
  const lock = useRef(false)
  const [error, setError] = useState<string | null>(null)
  const [saved, setSaved] = useState<{ version: string; signature: string } | null>(null)
  const signature = JSON.stringify([imageId, sourceJobId, boxes, source])
  async function save() {
    if (lock.current) return
    lock.current = true; setBusy(true); setError(null)
    try {
      const result = await saveDetectorDataset({ image_id: imageId, source_job_id: sourceJobId, boxes, source_description: source })
      setSaved({ version: result.version_id, signature })
    } catch (e) { setError(e instanceof Error ? e.message : 'Saving failed.') }
    finally { lock.current = false; setBusy(false) }
  }
  return <section className="border-t p-4 space-y-2 text-xs" aria-label="Future training dataset">
    <h3 className="font-semibold">Corrected detections for future training</h3>
    <p>Save the original image and {boxes.filter(b => b.status !== 'rejected').length} final boxes. An empty set is saved as a reviewed negative image.</p>
    <label className="block">Image source / note
      <textarea className="border rounded w-full p-2 mt-1" maxLength={2000} value={source} onChange={e => setSource(e.target.value)} placeholder="E.g. experiment, plate, capture date…" />
    </label>
    <button className="w-full rounded bg-teal-700 text-white px-2 py-2 disabled:opacity-50" disabled={disabled || busy} onClick={() => void save()}>
      {busy ? 'Checking datasets and saving…' : 'Save for Future Training'}
    </button>
    <p className="text-gray-500">Versioned copy; existing datasets and the model are preserved.</p>
    {error && <p role="alert" className="text-red-700 break-words">{error}</p>}
    {saved && saved.signature === signature && <p role="status" className="text-teal-800">Saved: <Link className="underline" to={`/detector-dataset?version=${saved.version}`}>{saved.version}</Link></p>}
    <Link className="block text-blue-700 underline" to="/detector-dataset">Browse dataset and export YOLO</Link>
  </section>
}
