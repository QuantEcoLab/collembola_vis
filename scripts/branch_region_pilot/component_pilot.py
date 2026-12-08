"""Read-only same20 pilot: final mask is the original component of the main line."""
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.branch_region_pilot.component_geometry import select_centerline_component
from scripts.branch_region_pilot.run import verify_sources,contours,rgba
from scripts.contour_review.store import sha,new_json,now

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/integration_exp03_local/branch_region_restoration_pilot_v1'
OUT=ROOT/'outputs/integration_exp03_local/centerline_component_pilot_v1'


def main():
    if OUT.exists():raise ValueError('Refusing to overwrite any prior pilot/result')
    source_manifest=json.loads((SOURCE/'manifest.json').read_text())
    assert len(source_manifest['cases'])==20
    files=json.loads((SOURCE/'evidence/input_seal.json').read_text())['files']
    for p in [SOURCE/'manifest.json',SOURCE/'comparison.json',SOURCE/'artifact_seal.json']:
        files[str(p)]={'sha256':sha(p),'mtime_ns':p.stat().st_mtime_ns}
    for c in source_manifest['cases']:
        for name in ('original.png','original_mask.png','existing_body_mask.png','baseline.json','final_body_mask.png','result.json'):
            p=SOURCE/'cases'/c['case_id']/name
            files[str(p)]={'sha256':sha(p),'mtime_ns':p.stat().st_mtime_ns}
    verify_sources(files)
    OUT.mkdir(parents=True,exist_ok=False)
    for name in ('cases','evidence','recipes'):(OUT/name).mkdir()
    new_json(OUT/'evidence/input_seal.json',{'files':files})
    new_json(OUT/'evidence/selection_policy.json',{
        'rule':'final_body_mask = the entire original8-connected component intersected by the existing main centerline',
        'selector':'Unique positive original component under a native raster of the frozen main polyline; no largest/nearest fallback.',
        'pink_branch_presence_condition':False,'existing_body_area_condition':False,
        'multiple_line_components':'Explicit ambiguity; do not union or guess.',
        'interpolation':False,'smoothing':False,'dilation':False,'background_filling':False,
        'main_centerline_vertices_modified':False,'new_branch_centerlines_or_cylinders':0})
    for name in ('component_geometry.py','component_pilot.py','test_component_geometry.py','geometry.py'):
        shutil.copy2(Path(__file__).with_name(name),OUT/'recipes'/name)
    def check(value):
        if not isinstance(value,(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(value)).resolve()
        if (p.is_relative_to(ROOT) or p.is_relative_to(Path('/home/jana/collembola-rescue'))) and not p.is_relative_to(OUT):
            raise PermissionError('Read-only component pilot cannot write outside new output: '+str(p))
    def audit(event,args):
        if event=='open' and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):check(args[0])
        elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.truncate','os.utime'):check(args[0])
        elif event in ('os.rename','os.replace','os.link','os.symlink'):check(args[0]);check(args[1])
    sys.addaudithook(audit)
    rows=[];results=[]
    for c in source_manifest['cases']:
        key=c['case_id'];source=SOURCE/'cases'/key;folder=OUT/'cases'/key;folder.mkdir()
        for name in ('original.png','original_mask.png','existing_body_mask.png','baseline.json'):
            shutil.copy2(source/name,folder/name)
        raw=cv2.imread(str(folder/'original_mask.png'),0)>0
        body=cv2.imread(str(folder/'existing_body_mask.png'),0)>0
        baseline=json.loads((folder/'baseline.json').read_text())
        selected=select_centerline_component(raw,body,baseline,source_manifest['calibration_um_per_px'])
        final=selected['mask'];added=selected['added_mask'];excluded=selected['excluded_original_mask']
        measured=selected['measurement'];before=baseline['volume_mm3'];after=measured['volume_mm3']
        assert after is not None and after+1e-12>=before
        assert measured['centerline_xy']==baseline['centerline_xy']
        assert measured['length_px']==baseline['length_px']
        assert not (body&~final).any()  # true for this frozen pilot; not a selector
        for a,b in zip(baseline['cross_sections'],measured['cross_sections']):
            for name in ('s_px','x_px','y_px','normal_xy','delta_l_px'):assert a[name]==b[name]
            assert b['width_px']+1e-8>=a['width_px']
        if np.array_equal(final,raw):shutil.copy2(folder/'original_mask.png',folder/'final_body_mask.png')
        else:Image.fromarray(final.astype(np.uint8)*255).save(folder/'final_body_mask.png')
        for name,mask in [('added_original_area.png',added),('excluded_original_components.png',excluded)]:
            Image.fromarray(mask.astype(np.uint8)*255).save(folder/name)
        Image.fromarray(selected['original_component_labels'].astype(np.uint16)).save(folder/'original_component_ids.png')
        rgba(raw,[150,185,245,50],folder/'original_overlay.png')
        rgba(body,[255,150,50,35],folder/'existing_body_overlay.png')
        rgba(added,[255,196,45,140],folder/'added_overlay.png')
        rgba(excluded,[255,75,85,110],folder/'excluded_overlay.png')
        previous=json.loads((source/'result.json').read_text())
        previous_final=cv2.imread(str(source/'final_body_mask.png'),0)>0
        result={'case_id':key,'category':c['category'],'detection_id':int(key[3:]),
            'rule':'ENTIRE_ORIGINAL_COMPONENT_OF_FROZEN_MAIN_CENTERLINE',
            'before':{'volume_mm3':before,'volume_px3':baseline['volume_px3'],'length_px':baseline['length_px'],
                      'area_px':int(body.sum()),'warnings':baseline['warnings']},
            'after':{'volume_mm3':after,'volume_px3':measured['volume_px3'],'length_px':measured['length_px'],'area_px':int(final.sum())},
            'original_area_px':int(raw.sum()),'added_area_px':int(added.sum()),'excluded_original_pixels':int(excluded.sum()),
            'original_component_count':len(selected['components']),'selected_component_id':selected['selected_component_id'],
            'components':selected['components'],'line_component_evidence':selected['line_component_evidence'],
            'line_lookup_background_pixels':selected['line_raster_background_pixels'],
            'delta_volume_mm3':after-before,'delta_volume_percent':100*(after/before-1),
            'previous_marked_region_volume_mm3':previous['after']['volume_mm3'],
            'new_pixels_vs_previous_marked_region_pilot':int((final&~previous_final).sum()),
            'pink_branch_condition_used':False,'background_pixels_added':0,'interpolated_boundary':False,
            'main_centerline_changed':False,'branch_cylinders':0,'app_changed':False}
        new_json(folder/'result.json',result)
        new_json(folder/'geometry.json',{'width':raw.shape[1],'height':raw.shape[0],
            'original_contours':contours(raw),'existing_body_contours':contours(body),'final_body_contours':contours(final),
            'excluded_component_contours':contours(excluded),'centerline':baseline['centerline_xy'],
            'before_sections':baseline['cross_sections'],'after_sections':measured['cross_sections'],
            'old_pink_branches_display_only':baseline.get('removed_branches',[])})
        with (folder/'local_sections_before_after.csv').open('x',newline='') as f:
            fields=['index','s_px','x_px','y_px','delta_l_px','width_before_px','width_after_px','volume_before_px3','volume_after_px3']
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for i,(a,b) in enumerate(zip(baseline['cross_sections'],measured['cross_sections'])):
                writer.writerow({'index':i,**{k:a[k] for k in ('s_px','x_px','y_px','delta_l_px')},
                    'width_before_px':a['width_px'],'width_after_px':b['width_px'],
                    'volume_before_px3':a['volume_px3'],'volume_after_px3':b['volume_px3']})
        rows.append({k:result[k] for k in ('case_id','category','original_component_count','selected_component_id','original_area_px',
                   'added_area_px','excluded_original_pixels','new_pixels_vs_previous_marked_region_pilot','delta_volume_percent')}|
                   {'volume_before_mm3':before,'volume_after_mm3':after,'same_main_centerline':True,'pink_condition':False,'background_pixels_added':0})
        results.append(result)
        print(json.dumps({'case':key,'components':len(selected['components']),'added':int(added.sum()),
                          'excluded':int(excluded.sum()),'delta_volume_percent':result['delta_volume_percent']}),flush=True)
    with (OUT/'comparison.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    new_json(OUT/'comparison.json',results)
    new_json(OUT/'manifest.json',{'created_at':now(),'source':source_manifest['source'],'source_job_id':source_manifest['source_job_id'],
        'calibration_um_per_px':source_manifest['calibration_um_per_px'],'cases':rows,
        'frozen_case_ids':source_manifest['frozen_case_ids'],'same20_as_previous_pilot':True,
        'rule':'Entire original8-connected component containing the existing main centerline',
        'pink_branch_condition':False,'interpolated_boundary':False,'background_pixels_added':0,'app_changed':False})
    verify_sources(files)
    print(json.dumps({'completed':20,'mask_changed':sum(r['added_area_px']>0 for r in results),
                      'separate_original_components_excluded':sum(r['original_component_count']-1 for r in results),
                      'app_changed':False},indent=2))


if __name__=='__main__':main()
