"""Restore WHOLE marked residual regions of the original mask, without new pixels.

Region = one8-connected component of original_mask & ~existing_body_mask.
A region is marked only by intersection with an existing discarded pink polyline.
No tip envelope, polygon fill, dilation, smoothing, invented connection or cap.
"""
from math import pi

import cv2
import numpy as np
from scipy import ndimage as ndi

from scripts.experimental_centerline import first_boundary,signed_distance


def measure_on_frozen_line(mask,baseline,calibration_um_per_px):
    """Reuse the existing first-exit rule on exactly the old section frames."""
    field=signed_distance(mask);sections=[];valid=True
    for old in baseline['cross_sections']:
        origin=np.asarray([old['x_px'],old['y_px']],dtype=float)
        normal=np.asarray(old['normal_xy'],dtype=float)
        left=first_boundary(field,origin,normal,baseline['config']['ray_step_px'],max(mask.shape))
        right=first_boundary(field,origin,-normal,baseline['config']['ray_step_px'],max(mask.shape))
        width=left+right if left is not None and right is not None else None
        valid=valid and width is not None and width>0
        sections.append({**old,'left_px':left,'right_px':right,'width_px':width,
                         'left_xy':(origin+normal*left).tolist() if left is not None else None,
                         'right_xy':(origin-normal*right).tolist() if right is not None else None,
                         'volume_px3':float(pi*(width/2)**2*old['delta_l_px']) if width is not None else None})
    volume=float(sum(s['volume_px3'] for s in sections)) if valid and sections else None
    return {'centerline_xy':baseline['centerline_xy'],'length_px':baseline['length_px'],
            'cross_sections':sections,'volume_px3':volume,
            'volume_mm3':volume*(calibration_um_per_px/1000)**3 if volume is not None and calibration_um_per_px is not None else None,
            'branch_cylinders':0,'main_centerline_recomputed':False}


def restore_marked_regions(original_mask,body_mask,baseline,calibration_um_per_px=None):
    raw=np.asarray(original_mask,dtype=bool).copy();body=np.asarray(body_mask,dtype=bool).copy()
    if raw.shape!=body.shape or raw.ndim!=2 or not body.any():
        raise ValueError('Expected matching native2-D masks and a nonempty existing body')
    if np.any(body&~raw):
        raise ValueError('The original body is not a subset of the original mask; no automatic repair')
    residual=raw&~body
    labels,n=ndi.label(residual,structure=np.ones((3,3)))
    selected=set();branch_regions=[];region_branches={i:[] for i in range(1,n+1)}
    pink=np.zeros(raw.shape,np.uint8)
    for i,branch in enumerate(baseline.get('removed_branches',[])):
        points=np.asarray(branch['points_xy'],dtype=float)
        if len(points)<1 or not np.isfinite(points).all():
            raise ValueError('Malformed saved pink polyline')
        if not np.array_equal(points,np.rint(points)):
            raise ValueError('Saved pink skeleton must have native integer pixels; no coordinate repair')
        points=points.astype(np.int32)
        if (points[:,0]<0).any() or (points[:,1]<0).any() or (points[:,0]>=raw.shape[1]).any() or (points[:,1]>=raw.shape[0]).any():
            raise ValueError('Saved branch lies outside its native crop')
        branch_mask=np.zeros(raw.shape,np.uint8)
        if len(points)==1:branch_mask[points[0,1],points[0,0]]=1
        else:cv2.polylines(branch_mask,[points],False,1,1,cv2.LINE_8)
        if (branch_mask.astype(bool)&~raw).any():
            raise ValueError('Saved pink polyline is outside the original foreground')
        ids=sorted(int(x) for x in np.unique(labels[branch_mask>0]) if x)
        for region in ids:region_branches[region].append(i)
        selected.update(ids);pink|=branch_mask
        branch_regions.append({'branch_id':i,'source_reason':branch.get('reason'),'pink_points_xy':branch['points_xy'],
                               'restored_region_ids':ids,
                               'status':'WHOLE_ORIGINAL_REGION_RESTORED' if ids else 'ALREADY_WITHIN_EXISTING_BODY'})
    restored=np.isin(labels,list(selected))&residual
    final=body|restored
    unreturned=residual&~restored
    if ndi.label(final,structure=np.ones((3,3)))[1]!=ndi.label(body,structure=np.ones((3,3)))[1]:
        raise ValueError('A marked region is disconnected from the main body; no background bridge is permitted')
    regions=[]
    for i in range(1,n+1):
        ys,xs=np.nonzero(labels==i)
        regions.append({'region_id':i,'pixels':int(len(xs)),'bbox':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],
                        'pink_branch_ids':region_branches[i],'restored':i in selected})
    assert not (restored&~raw).any() and not (final&~raw).any()
    assert not (final&unreturned).any()
    for region in regions:
        pixels=labels==region['region_id']
        assert np.all(final[pixels]) if region['restored'] else not np.any(final[pixels])
    measured=measure_on_frozen_line(final,baseline,calibration_um_per_px)
    return {'mask':final,'restored_mask':restored,'unreturned_mask':unreturned,
            'region_labels':labels,'pink_mask':pink.astype(bool),'regions':regions,'branch_regions':branch_regions,
            'measurement':measured,'status':'WHOLE_ORIGINAL_REGIONS_RESTORED' if restored.any() else 'UNCHANGED',
            'background_pixels_added':0,'interpolated_boundary':False,'filled_gaps_between_regions':False,
            'branch_cylinders':0,'main_centerline_recomputed':False}
