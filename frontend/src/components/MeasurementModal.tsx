import { useEffect, type ReactNode } from 'react'
import { X, Download } from 'lucide-react'
import MeasurementTable from './MeasurementTable'
import { displayDetectionId } from '../utils/measurementDisplay'
import { BODY_MASK_RULE } from '../api/types'

interface Props {
  isOpen: boolean
  onClose: () => void
  data: Record<string, any>[]
  selectedIndex: number | null
  onRowClick: (rowIndex: number) => void
  onExport: (format: 'csv' | 'excel') => void
  measurementDone: boolean
  selectionPreview?: ReactNode
  resultJobId?: string
  bodyMaskRule?: string
}

export function MeasurementModal({
  isOpen,
  onClose,
  data,
  selectedIndex,
  onRowClick,
  onExport,
  measurementDone,
  selectionPreview,
  resultJobId,
  bodyMaskRule,
}: Props) {
  useEffect(() => {
    if (!isOpen) return
    const handler = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [isOpen, onClose])

  if (!isOpen) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40 backdrop-blur-sm">
      <div className="w-[95vw] h-[95vh] bg-white rounded-xl shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="shrink-0 flex items-center justify-between px-5 py-3 border-b">
          <div><h2 className="font-semibold text-gray-900">Measurement Results</h2>
            {resultJobId && <p className="text-xs text-gray-600" data-testid="result-provenance">Job {resultJobId} · {bodyMaskRule === BODY_MASK_RULE ? 'Whole original connected component' : 'Historical result — original mask geometry'}</p>}
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => onExport('csv')}
              disabled={!measurementDone}
              className="flex items-center gap-1.5 text-sm px-3 py-1.5 border border-gray-300 rounded-lg hover:bg-gray-50 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
            >
              <Download size={13} />
              CSV
            </button>
            <button
              onClick={() => onExport('excel')}
              disabled={!measurementDone}
              className="flex items-center gap-1.5 text-sm px-3 py-1.5 border border-gray-300 rounded-lg hover:bg-gray-50 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
            >
              <Download size={13} />
              Excel
            </button>
            <button
              onClick={onClose}
              className="ml-2 p-1.5 rounded-lg text-gray-400 hover:text-gray-700 hover:bg-gray-100 transition-colors"
              title="Close (Esc)"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        {resultJobId && bodyMaskRule !== BODY_MASK_RULE && <p className="px-5 py-2 text-sm text-gray-900 border-b" role="status">This saved result uses an earlier mask. Recalculate in a new job to use the current mask; refreshing the view does not change saved geometry.</p>}

        {/* Table body */}
        <div className="flex-1 min-h-0 flex">
          <div className="flex-1 min-w-0">
          <MeasurementTable
            data={data}
            selectedIndex={selectedIndex}
            onRowClick={onRowClick}
          />
          </div>
          {selectionPreview && <div className="w-[34%] min-w-64 border-l flex flex-col"><p className="text-xs font-medium p-2">{selectedIndex != null && data[selectedIndex]?.detection_id != null && <>Detection ID {displayDetectionId(data[selectedIndex].detection_id)} · </>}Selected body, centerline and local widths</p><div className="flex-1 min-h-0">{selectionPreview}</div></div>}
        </div>
      </div>
    </div>
  )
}
