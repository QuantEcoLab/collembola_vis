"""New read-only20-case pilot: restore marked original regions, never interpolate."""
import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.branch_region_pilot.geometry import restore_marked_regions
from scripts.contour_review.store import new_json,sha,now

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/integration_exp03_local/branch_tip_trunk_reconstruction_pilot_v2'
OUT=ROOT/'outputs/integration_exp03_local/branch_region_restoration_pilot_v1'


def verify_sources(files):
    for name,identity in files.items():
        path=Path(name)
        if sha(path)!=identity['sha256'] or path.stat().st_mtime_ns!=identity['mtime_ns']:
            raise ValueError('Original source/pilot/application/model changed: '+name)


def contours(mask):
    found,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    return [c[:,0,:].tolist() for c in found if len(c)>=3]


def rgba(mask,color,path):
    image=np.zeros((*mask.shape,4),np.uint8);image[mask]=color;Image.fromarray(image).save(path)


def main():
    if OUT.exists():raise ValueError('A new pilot must not overwrite existing results')
    manifest=json.loads((SOURCE/'pilot_manifest.json').read_text())
    cases=manifest['cases'];assert len(cases)==20
    files=json.loads((SOURCE/'evidence/input_seal.json').read_text())['files']
    baseline_paths=[SOURCE/'pilot_manifest.json',SOURCE/'comparison.json',SOURCE/'artifact_seal.json']
    for c in cases:
        baseline_paths.extend(SOURCE/'cases'/c['case_id']/name for name in ('original.png','original_mask.png','existing_body_mask.png','baseline.json'))
    for path in baseline_paths:files[str(path)]={'sha256':sha(path),'mtime_ns':path.stat().st_mtime_ns}
    verify_sources(files)
    OUT.mkdir(parents=True,exist_ok=False)
    for folder in ('cases','evidence','recipes'):(OUT/folder).mkdir()
    new_json(OUT/'evidence/input_seal.json',{'files':files})
    new_json(OUT/'evidence/restoration_policy.json',{
        'mode':'WHOLE_ORIGINAL_RESIDUAL_REGIONS_ONLY','connectivity':8,
        'residual_definition':'original_mask & ~existing_body_mask',
        'selection':'An entire residual connected component is selected only if a saved pink polyline intersects it.',
        'all_pink_branches_considered':True,'tip_filters':False,'interpolated_boundary':False,
        'smoothing_or_dilation':False,'background_or_gap_filling':False,
        'unmarked_residual_regions_restored':False,'same_region_with_multiple_pink_lines':'restore exactly once',
        'centerline':'All existing main-line vertices and every section origin/normal/delta_l stay unchanged.',
        'volume':'One main-trunk integral sum(pi*(w_i/2)^2*delta_l_i); no branch cylinders.'})
    for path in Path(__file__).parent.iterdir():
        if path.is_file():shutil.copy2(path,OUT/'recipes'/path.name)
    def check(value):
        if not isinstance(value,(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(value)).resolve()
        if (p.is_relative_to(ROOT) or p.is_relative_to(Path('/home/jana/collembola-rescue'))) and not p.is_relative_to(OUT):
            raise PermissionError('Read-only pilot can write only new output: '+str(p))
    def audit(event,args):
        if event=='open' and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):check(args[0])
        elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.truncate','os.utime'):check(args[0])
        elif event in ('os.rename','os.replace','os.link','os.symlink'):check(args[0]);check(args[1])
    sys.addaudithook(audit)
    rows=[];results=[]
    for case in cases:
        key=case['case_id'];old=SOURCE/'cases'/key;folder=OUT/'cases'/key;folder.mkdir()
        for name in ('original.png','original_mask.png','existing_body_mask.png','baseline.json'):shutil.copy2(old/name,folder/name)
        raw=cv2.imread(str(folder/'original_mask.png'),0)>0
        body=cv2.imread(str(folder/'existing_body_mask.png'),0)>0
        baseline=json.loads((folder/'baseline.json').read_text())
        restored=restore_marked_regions(raw,body,baseline,manifest['calibration_um_per_px'])
        measured=restored['measurement'];final=restored['mask'];returned=restored['restored_mask'];unreturned=restored['unreturned_mask']
        assert not (final&~raw).any() and not (returned&~raw).any()
        assert measured['centerline_xy']==baseline['centerline_xy']
        assert measured['length_px']==baseline['length_px']
        for old_section,new_section in zip(baseline['cross_sections'],measured['cross_sections']):
            for k in ('s_px','x_px','y_px','normal_xy','delta_l_px'):assert old_section[k]==new_section[k]
            assert new_section['width_px']+1e-9>=old_section['width_px']
        before=baseline['volume_mm3'];after=measured['volume_mm3']
        assert after is not None and after+1e-12>=before
        Image.fromarray(final.astype(np.uint8)*255).save(folder/'final_body_mask.png')
        Image.fromarray(returned.astype(np.uint8)*255).save(folder/'restored_original_area.png')
        Image.fromarray(unreturned.astype(np.uint8)*255).save(folder/'unreturned_original_area.png')
        Image.fromarray(restored['region_labels'].astype(np.uint16)).save(folder/'original_residual_region_ids.png')
        rgba(raw,[145,180,245,48],folder/'original_overlay.png')
        rgba(body,[255,150,50,35],folder/'existing_body_overlay.png')
        rgba(returned,[255,196,45,155],folder/'restored_overlay.png')
        rgba(unreturned,[135,160,200,55],folder/'unreturned_overlay.png')
        result={'case_id':key,'category':case['category'],'detection_id':case['detection_id'],
            'before':{'volume_mm3':before,'volume_px3':baseline['volume_px3'],'length_px':baseline['length_px'],
                      'area_px':int(body.sum()),'warnings':baseline['warnings']},
            'after':{'volume_mm3':after,'volume_px3':measured['volume_px3'],'length_px':measured['length_px'],'area_px':int(final.sum())},
            'restored_area_px':int(returned.sum()),'unreturned_original_area_px':int(unreturned.sum()),
            'delta_volume_mm3':after-before,'delta_volume_percent':100*(after/before-1),
            'regions':restored['regions'],'branch_regions':restored['branch_regions'],
            'background_pixels_added':0,'interpolated_boundary':False,'gaps_filled':False,
            'main_centerline_changed':False,'branch_cylinders':0,'app_changed':False}
        new_json(folder/'result.json',result)
        new_json(folder/'geometry.json',{'width':raw.shape[1],'height':raw.shape[0],
            'original_contours':contours(raw),'existing_body_contours':contours(body),'final_body_contours':contours(final),
            'restored_area_contours':contours(returned),'unreturned_area_contours':contours(unreturned),
            'pink_branches':baseline['removed_branches'],'branch_regions':restored['branch_regions'],'regions':restored['regions'],
            'centerline':baseline['centerline_xy'],'before_sections':baseline['cross_sections'],'after_sections':measured['cross_sections']})
        with (folder/'local_sections_before_after.csv').open('x',newline='') as f:
            fields=['index','s_px','x_px','y_px','delta_l_px','width_before_px','width_after_px','volume_before_px3','volume_after_px3',
                    'left_before_x','left_before_y','right_before_x','right_before_y','left_after_x','left_after_y','right_after_x','right_after_y']
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for i,(old_s,new_s) in enumerate(zip(baseline['cross_sections'],measured['cross_sections'])):
                row={'index':i,**{k:old_s[k] for k in ('s_px','x_px','y_px','delta_l_px')},
                     'width_before_px':old_s['width_px'],'width_after_px':new_s['width_px'],
                     'volume_before_px3':old_s['volume_px3'],'volume_after_px3':new_s['volume_px3']}
                for mode,sec in [('before',old_s),('after',new_s)]:
                    for side in ('left','right'):
                        for axis,j in [('x',0),('y',1)]:row[side+'_'+mode+'_'+axis]=sec[side+'_xy'][j]
                writer.writerow(row)
        rows.append({'case_id':key,'category':case['category'],'pink_branches':len(restored['branch_regions']),
            'restored_regions':sum(r['restored'] for r in restored['regions']),
            'unmarked_regions_excluded':sum(not r['restored'] for r in restored['regions']),
            'restored_area_px':int(returned.sum()),'unreturned_original_area_px':int(unreturned.sum()),
            'volume_before_mm3':before,'volume_after_mm3':after,'delta_volume_percent':result['delta_volume_percent'],
            'same_main_centerline':True,'background_pixels_added':0,'branch_cylinders':0})
        results.append(result)
        print(json.dumps({'case':key,'pink':len(restored['branch_regions']),'returned':int(returned.sum()),
                          'unmarked_excluded':int(unreturned.sum()),'volume_percent':result['delta_volume_percent']}),flush=True)
    with (OUT/'comparison.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    new_json(OUT/'comparison.json',results)
    new_json(OUT/'manifest.json',{'created_at':now(),'source':manifest['source_filename'],'source_job_id':manifest['source_job_id'],
        'calibration_um_per_px':manifest['calibration_um_per_px'],'cases':rows,'frozen_case_ids':[c['case_id'] for c in cases],
        'same20_as_previous_pilot':True,'input_pilot':str(SOURCE),'mode':'ORIGINAL_REGION_RESTORATION_ONLY',
        'region_definition':'8-connected original_mask minus existing_body_mask, selected by saved pink-line intersection',
        'interpolated_boundary':False,'background_pixels_added':0,'branch_cylinders':0,'app_changed':False})
    verify_sources(files)
    print(json.dumps({'completed':20,'changed':sum(r['restored_area_px']>0 for r in rows),
                      'outside_original_mask_pixels':0,'app_changed':False},indent=2))


if __name__=='__main__':main()
