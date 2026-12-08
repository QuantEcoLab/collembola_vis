import { Loader2, ScanLine } from 'lucide-react'
import JobProgress from './JobProgress'
import type { Job } from '../api/types'

interface Props {
  busy: boolean
  job: Job | null
  error: string | null
  onRun: () => void
}

export default function ExperimentalContourAction({ busy, job, error, onRun }: Props) {
  return (
    <div data-testid="experimental-contour-action" className="shrink-0 px-4 pb-4 pt-3 space-y-2 border-t border-violet-200 bg-violet-50">
      {busy && job && <JobProgress job={job} />}
      {busy && !job && <p role="status" className="text-xs mt-2">Starting processing…</p>}
      {error && <p role="alert" className="text-xs text-red-700 mt-2">{error}</p>}
      <button
        data-testid="make-contours-button"
        onClick={onRun}
        disabled={busy}
        aria-busy={busy}
        className="w-full px-3 py-2 rounded-lg bg-violet-700 text-white font-semibold text-sm hover:bg-violet-800 disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
      >
        {busy ? <Loader2 size={15} className="animate-spin" /> : <ScanLine size={15} />}
        {busy ? 'Processing contours…' : 'Generate Contours'}
      </button>
    </div>
  )
}
