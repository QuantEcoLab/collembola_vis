"""One entire ORIGINAL8-connected component selected by the frozen main line.

Pink branches, existing-body area and component size do not select the result.
The old body is used for before/after diagnostics only. No new pixels or contour
processing are permitted. Measurement reuses the existing first-exit rays.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

from scripts.branch_region_pilot.geometry import measure_on_frozen_line


def select_centerline_component(original_mask,body_mask,baseline,calibration_um_per_px=None):
    raw=np.asarray(original_mask,dtype=bool).copy()
    body=np.asarray(body_mask,dtype=bool).copy()
    if raw.ndim!=2 or body.shape!=raw.shape or not raw.any():
        raise ValueError('Expected matching native2-D masks and nonempty original foreground')
    line=np.asarray(baseline['centerline_xy'],dtype=float)
    if line.ndim!=2 or line.shape[1]!=2 or len(line)<2 or not np.isfinite(line).all():
        raise ValueError('A valid existing main centerline is required')
    labels,count=ndi.label(raw,structure=np.ones((3,3)))
    # Rasterization is ONLY for component lookup. The actual floating-point
    # line, section origins/normals and delta-l are never rounded or changed.
    line_pixels=np.zeros(raw.shape,np.uint8)
    cv2.polylines(line_pixels,[np.rint(line).astype(np.int32)],False,1,1,cv2.LINE_8)
    hits,frequencies=np.unique(labels[line_pixels>0],return_counts=True)
    evidence=[{'component_id':int(i),'line_pixels':int(n)} for i,n in zip(hits,frequencies) if i>0]
    if not evidence:
        raise ValueError('No original component intersects the existing main line; no largest-component/nearest fallback')
    if len(evidence)!=1:
        raise ValueError('The existing main line intersects multiple disconnected original components; selection is ambiguous')
    selected=evidence[0]['component_id']
    final=labels==selected
    excluded=raw&~final
    added=final&~body
    removed_old=body&~final
    sizes=np.bincount(labels.ravel())
    components=[{'component_id':i,'area_px':int(sizes[i]),'selected':i==selected} for i in range(1,count+1)]
    assert np.array_equal(final,labels==selected)
    assert not (final&~raw).any()
    assert not (final&excluded).any()
    measurement=measure_on_frozen_line(final,baseline,calibration_um_per_px)
    return {'mask':final,'added_mask':added,'excluded_original_mask':excluded,'removed_old_body_mask':removed_old,
            'original_component_labels':labels,'components':components,'selected_component_id':selected,
            'line_component_evidence':evidence,'line_raster_background_pixels':int(((line_pixels>0)&~raw).sum()),
            'measurement':measurement,'pink_branch_condition_used':False,'largest_component_fallback_used':False,
            'interpolated_boundary':False,'background_pixels_added':0,'gaps_filled':False,
            'main_centerline_recomputed':False,'separate_branch_cylinders':0}
