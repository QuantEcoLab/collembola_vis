"""Synthetic regressions for whole-region restoration, not an interpolated envelope."""
import copy
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

from scripts.experimental_centerline import analyze
from scripts.branch_region_pilot.geometry import restore_marked_regions


def example():
    source=np.zeros((120,220),bool);source[60:92,20:200]=True
    baseline=analyze(source,8.);body=baseline['body_mask']
    raw=source.copy()
    raw[18:65,40:66]=True
    raw[18:32,60:82]=True  # whole branch area beyond/off the pink line must return too
    raw[25:65,100:116]=True # NO pink branch: must remain excluded
    raw[30:65,150:175]=True
    baseline['removed_branches']=[{'reason':'test','points_xy':[[50,35],[50,70]]},
                                  {'reason':'test','points_xy':[[160,42],[160,70]]}]
    return raw,body,baseline


class RegionRestorationTests(unittest.TestCase):
    def test_complete_marked_region_to_original_boundary_and_no_gap_fill(self):
        raw,body,baseline=example();raw_before=raw.copy();body_before=body.copy()
        with patch('cv2.fillPoly',side_effect=AssertionError('No polygon fill permitted')),patch('cv2.dilate',side_effect=AssertionError('No dilation permitted')):
            result=restore_marked_regions(raw,body,baseline,8.)
        self.assertTrue(np.array_equal(raw,raw_before));self.assertTrue(np.array_equal(body,body_before))
        self.assertTrue(result['mask'][19,41])  # distal region beyond the pink tip
        self.assertTrue(result['mask'][20,79])  # full side area, not a thin tube around the line
        self.assertFalse(result['mask'][30,107]) # unmarked projection stays excluded
        self.assertFalse(result['mask'][35,85])  # real background gap is NOT filled
        self.assertFalse((result['mask']&~raw).any())
        self.assertEqual(result['background_pixels_added'],0)
        self.assertFalse(result['interpolated_boundary'])
        self.assertEqual(sum(r['restored'] for r in result['regions']),2)
        for r in result['regions']:
            pixels=result['region_labels']==r['region_id']
            self.assertTrue(result['mask'][pixels].all() if r['restored'] else not result['mask'][pixels].any())

    def test_multiple_pink_branches_in_one_region_restore_once(self):
        raw,body,baseline=example()
        baseline['removed_branches'].append({'reason':'test','points_xy':[[60,40],[60,70]]})
        result=restore_marked_regions(raw,body,baseline,8.)
        first=result['branch_regions'][0]['restored_region_ids'];third=result['branch_regions'][2]['restored_region_ids']
        self.assertEqual(first,third)
        self.assertEqual(sum(r['pixels'] for r in result['regions'] if r['restored']),int(result['restored_mask'].sum()))
        self.assertEqual(result['measurement']['branch_cylinders'],0)

    def test_no_pink_branches_do_not_restore_any_original_projections(self):
        raw,body,baseline=example();baseline['removed_branches']=[]
        result=restore_marked_regions(raw,body,baseline,8.)
        self.assertTrue(np.array_equal(result['mask'],body))
        self.assertFalse(result['restored_mask'].any())
        self.assertAlmostEqual(result['measurement']['volume_mm3'],baseline['volume_mm3'],places=12)

    def test_one_frozen_main_path_and_same_width_integral(self):
        raw,body,baseline=example();path=copy.deepcopy(baseline['centerline_xy'])
        result=restore_marked_regions(raw,body,baseline,8.);new=result['measurement']
        self.assertEqual(path,new['centerline_xy']);self.assertEqual(new['length_px'],baseline['length_px'])
        self.assertEqual(len(new['cross_sections']),len(baseline['cross_sections']))
        for old,section in zip(baseline['cross_sections'],new['cross_sections']):
            for key in ('s_px','x_px','y_px','normal_xy','delta_l_px'):self.assertEqual(old[key],section[key])
            self.assertGreaterEqual(section['width_px']+1e-9,old['width_px'])
        expected=math.fsum(math.pi/4*s['width_px']**2*s['delta_l_px'] for s in new['cross_sections'])
        self.assertAlmostEqual(expected,new['volume_px3'],places=8)
        self.assertGreater(new['volume_mm3'],baseline['volume_mm3'])

    def test_missing_branch_pixels_are_not_snapped_or_connected_with_background(self):
        raw,body,baseline=example();baseline['removed_branches']=[{'points_xy':[[5,5],[6,6]]}]
        with self.assertRaisesRegex(ValueError,'outside the original foreground'):
            restore_marked_regions(raw,body,baseline,8.)


if __name__=='__main__':unittest.main()
