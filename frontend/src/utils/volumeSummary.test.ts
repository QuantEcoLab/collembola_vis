import { describe, expect, it } from 'vitest'
import type { OrganismContour } from '../api/types'
import { summarizeFinalMaskVolumes } from './volumeSummary'

const mask = (id: number): OrganismContour => ({ detection_id: id, bbox: [0, 0, 5, 5], contours: [[[0, 0], [5, 0], [5, 5]]] })

describe('Final mask volume totals', () => {
  it('includes all 710 final masks, including estimates previously excluded by reliability', () => {
    const contours = Array.from({ length: 710 }, (_, id) => mask(id))
    const rows = contours.map((contour, id) => Object.freeze({ detection_id: contour.detection_id,
      estimated_volume_mm3: 0.125, measurement_reliable: id % 2 === 0, volume_included: id % 2 === 0 }))
    expect(summarizeFinalMaskVolumes(rows, contours)).toEqual({ count: 710, total: 88.75 })
    expect(rows[1].measurement_reliable).toBe(false)
    expect(rows[1].volume_included).toBe(false)
  })

  it('joins by detection ID, skips absent/empty/degenerate masks and never counts duplicates twice', () => {
    const contours = [mask(17), mask(3), { ...mask(4), contours: [] },
      { ...mask(5), contours: [[[0, 0], [1, 1], [2, 2]]] } as OrganismContour]
    const rows = [{ detection_id: 3, volume_mm3: .25, measurement_reliable: false, volume_included: false },
      { detection_id: 17, volume_mm3: .5 }, { detection_id: 17, volume_mm3: .5 },
      { detection_id: 4, volume_mm3: 100 }, { detection_id: 5, volume_mm3: 200 }, { detection_id: 999, volume_mm3: 1000 }]
    expect(summarizeFinalMaskVolumes(rows, contours)).toEqual({ count: 2, total: .75 })
  })

  it('keeps mask counts without inventing volume for missing or invalid estimates', () => {
    expect(summarizeFinalMaskVolumes([{ detection_id: 0, volume_mm3: null }, { detection_id: 1, volume_mm3: NaN }],
      [mask(0), mask(1)])).toEqual({ count: 2, total: null })
    expect(summarizeFinalMaskVolumes([{ detection_id: 0, estimated_volume_mm3: 0 }], [mask(0)]))
      .toEqual({ count: 1, total: 0 })
  })
})
