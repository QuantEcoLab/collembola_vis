import type { OrganismContour } from '../api/types'

export interface FinalMaskVolumeSummary {
  count: number
  total: number | null
}

export function formatVolume(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? '—' : Number(value.toPrecision(6)).toString()
}

/** Sum per-organism estimates for final, non-empty masks, irrespective of reliability. */
export function summarizeFinalMaskVolumes(
  measurements: Record<string, unknown>[],
  contours: OrganismContour[],
): FinalMaskVolumeSummary {
  const maskIds = new Set(contours.filter(organism => organism.contours.some(points => {
    if (points.length < 3 || !points.every(point => point.every(Number.isFinite))) return false
    const twiceArea = points.reduce((area, [x, y], index) => {
      const next = points[(index + 1) % points.length]
      return area + x * next[1] - next[0] * y
    }, 0)
    return Math.abs(twiceArea) > 0
  })).map(organism => organism.detection_id))
  const countedIds = new Set<number>()
  let total = 0
  let volumeCount = 0
  for (const row of measurements) {
    const id = Number(row.detection_id)
    if (!maskIds.has(id) || countedIds.has(id)) continue
    countedIds.add(id)
    // Current saved jobs use volume_mm3; newer producers may use the explicit name.
    const value = 'estimated_volume_mm3' in row ? row.estimated_volume_mm3 : row.volume_mm3
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
      total += value
      volumeCount += 1
    }
  }
  return { count: countedIds.size, total: volumeCount > 0 ? total : null }
}
