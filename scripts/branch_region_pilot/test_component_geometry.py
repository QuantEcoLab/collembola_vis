"""Whole original-component selection: line association, disconnected noise, no branch gate."""
import copy
import math
import unittest
from unittest.mock import patch

import numpy as np

from scripts.experimental_centerline import analyze
from scripts.branch_region_pilot.component_geometry import select_centerline_component


def example():
    body=np.zeros((170,430),bool);body[60:92,25:205]=True
    baseline=analyze(body,8.);existing=baseline['body_mask']
    raw=body.copy();raw[22:65,70:95]=True;raw[25:65,145:170]=True
    raw[10:150,265:410]=True  # a LARGER disconnected neighbour/noise component
    return raw,existing,baseline,body


class ComponentTests(unittest.TestCase):
    def test_whole_connected_component_including_unmarked_projections_not_largest_blob(self):
        raw,body,baseline,target=example();baseline['removed_branches']=[]
        before=raw.copy()
        with patch('cv2.fillPoly',side_effect=AssertionError('No new fill')),patch('cv2.dilate',side_effect=AssertionError('No dilation')):
            result=select_centerline_component(raw,body,baseline,8.)
        self.assertTrue(np.array_equal(raw,before))
        self.assertTrue(result['mask'][23,71]);self.assertTrue(result['mask'][26,146])
        self.assertFalse(result['mask'][30,290])
        expected=raw.copy();expected[:,260:]=False
        self.assertTrue(np.array_equal(result['mask'],expected))
        self.assertFalse((result['mask']&~raw).any())
        self.assertEqual(len(result['components']),2)

    def test_pink_lines_have_no_effect_even_if_missing_or_unrelated(self):
        raw,body,baseline,_=example()
        no_pink=select_centerline_component(raw,body,baseline,8.)
        changed=copy.deepcopy(baseline)
        changed['removed_branches']=[{'points_xy':[['arbitrary','not used']]}]
        with_pink=select_centerline_component(raw,body,changed,8.)
        self.assertTrue(np.array_equal(no_pink['mask'],with_pink['mask']))
        self.assertEqual(no_pink['measurement']['volume_px3'],with_pink['measurement']['volume_px3'])
        self.assertFalse(with_pink['pink_branch_condition_used'])

    def test_existing_line_and_section_frames_and_one_volume_formula_unchanged(self):
        raw,body,baseline,_=example();path=copy.deepcopy(baseline['centerline_xy'])
        result=select_centerline_component(raw,body,baseline,8.);new=result['measurement']
        self.assertEqual(new['centerline_xy'],path);self.assertEqual(new['length_px'],baseline['length_px'])
        for before,after in zip(baseline['cross_sections'],new['cross_sections']):
            for key in ('s_px','x_px','y_px','normal_xy','delta_l_px'):self.assertEqual(before[key],after[key])
        value=math.fsum(math.pi/4*s['width_px']**2*s['delta_l_px'] for s in new['cross_sections'])
        self.assertAlmostEqual(value,new['volume_px3'],places=8)
        self.assertEqual(new['branch_cylinders'],0)

    def test_background_holes_are_not_filled(self):
        raw,body,baseline,_=example();raw[30:35,77:82]=False
        result=select_centerline_component(raw,body,baseline,8.)
        self.assertFalse(result['mask'][32,79])
        self.assertEqual(result['background_pixels_added'],0)

    def test_line_not_component_size_or_old_body_is_the_selector(self):
        raw,body,baseline,_=example()
        extra_body=body.copy();extra_body[50:55,300:305]=True
        result=select_centerline_component(raw,extra_body,baseline,8.)
        self.assertFalse(result['mask'][52,302])
        self.assertTrue(result['removed_old_body_mask'][52,302])

    def test_no_line_foreground_overlap_fails_without_snapping_or_fallback(self):
        raw,body,baseline,_=example();baseline['centerline_xy']=[[20.,160.],[200.,160.]]
        with self.assertRaisesRegex(ValueError,'No original component'):
            select_centerline_component(raw,body,baseline,8.)

    def test_line_crossing_two_components_is_explicitly_ambiguous(self):
        raw,body,baseline,_=example();baseline['centerline_xy']=[[40.,75.],[380.,75.]]
        with self.assertRaisesRegex(ValueError,'multiple disconnected'):
            select_centerline_component(raw,body,baseline,8.)


if __name__=='__main__':unittest.main()
