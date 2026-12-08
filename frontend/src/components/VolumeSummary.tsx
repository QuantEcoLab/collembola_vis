import type { FinalMaskVolumeSummary } from '../utils/volumeSummary'
import { formatVolume } from '../utils/volumeSummary'

export default function VolumeSummary({ summary }: { summary: FinalMaskVolumeSummary }) {
  return (
    <section data-testid="volume-summary" className="rounded-lg border border-violet-200 bg-violet-50 p-3 text-xs">
      <h3 className="font-bold text-violet-950">Estimated Volume</h3>
      <p className="mt-2">Final organisms with masks: <strong>{summary.count}</strong></p>
      <p className="text-[11px] mt-2">Curved centerline and local circular cross-sections:</p>
      <p className="mt-1">V = Σ π × (wᵢ / 2)² × Δlᵢ</p>
      <p className="border-t border-violet-200 pt-2 mt-2 font-semibold">Total estimated organism volume: <strong className="text-violet-950">{formatVolume(summary.total)} mm³</strong></p>
    </section>
  )
}
