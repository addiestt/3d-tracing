"""Heges Lite v0.9.1 regression tests: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from finger_core import (DetectionTransform, HandIdentity, SmoothTips,
                         choose_points, draw_diagnostics, effect_halftone,
                         extended_tips, prepare_detection_image, valid_portal,
                         render_effect)

NORMAL={
    'left_thumb':(.17,.3),'left_index':(.22,.8),
    'right_thumb':(.82,.25),'right_index':(.78,.8),
}

def synthetic_hand(wrist_x=.30,wrist_y=.83):
    """Base landmarks for an open index and separated thumb."""
    xy=[(.30,.78)]*21
    xy[0]=(.30,.89)
    xy[9]=(.33,.43)
    xy[2]=(.21,.62);xy[3]=(.16,.54);xy[4]=(.10,.45)
    xy[5]=(.31,.47);xy[6]=(.31,.37);xy[8]=(.31,.19)
    dx=wrist_x-.30
    dy=wrist_y-.89
    return [SimpleNamespace(x=x+dx,y=y+dy) for x,y in xy]

def make_result(hand_specs):
    """Tuple entries: (wrist_x, label, score)."""
    return SimpleNamespace(
        hand_landmarks=[synthetic_hand(x) for x,label,score in hand_specs],
        handedness=[[SimpleNamespace(category_name=label,score=score)]
                    for x,label,score in hand_specs],
    )

class GeometryTests(unittest.TestCase):
    def test_four_tips_closed_convex_portal(self):
        poly=valid_portal(NORMAL,640,480)
        self.assertEqual(poly.shape,(4,2))
        self.assertGreater(cv2.contourArea(poly),1000)

    def test_three_tips_never_trigger_filter(self):
        p=dict(list(NORMAL.items())[:3])
        self.assertIsNone(valid_portal(p,640,480))
        _,active=render_effect(np.full((120,180,3),72,np.uint8),p)
        self.assertFalse(active)

    def test_nonconvex_portal_rejected(self):
        p=dict(NORMAL)
        p['right_index']=(.3,.5)
        self.assertIsNone(valid_portal(p,640,480))

    def test_border_four_points_valid(self):
        p={'left_thumb':(.01,.01),'left_index':(.02,.96),
           'right_thumb':(.96,.02),'right_index':(.98,.98)}
        poly=valid_portal(p,640,480)
        self.assertIsNotNone(poly)
        self.assertGreaterEqual(poly.min(),0)
        self.assertTrue(np.all(poly[:,0]<640))

    def test_outside_polygon_camera_is_not_modified(self):
        h,w=240,320
        img=np.random.default_rng(4).integers(0,255,(h,w,3),dtype=np.uint8)
        out,active=render_effect(img,NORMAL)
        self.assertTrue(active)
        self.assertTrue(np.array_equal(img[:20],out[:20]))
        self.assertFalse(np.array_equal(img[h//2,w//2],out[h//2,w//2]))
        self.assertTrue(np.array_equal(img[-20:],out[-20:]))

    def test_no_temporal_camera_images(self):
        a=np.full((100,160,3),25,np.uint8)
        b=np.full((100,160,3),120,np.uint8)
        out_a,_=render_effect(a,{})
        out_b,_=render_effect(b,{})
        self.assertTrue(np.array_equal(out_a,a))
        self.assertTrue(np.array_equal(out_b,b))

    def test_point_count_zero_to_four(self):
        img=np.full((240,320,3),70,np.uint8)
        for n in range(5):
            p=dict(list(NORMAL.items())[:n])
            out,active=render_effect(img,p)
            self.assertEqual(out.shape,img.shape)
            self.assertEqual(active,n==4)

    def test_halftone_values(self):
        out=effect_halftone(np.zeros((19,21,3),np.uint8))
        self.assertEqual(out.shape,(19,21,3))
        self.assertTrue(set(np.unique(out)).issubset({7,243}))

    def test_diagnostic_overlay_does_not_change_input(self):
        img=np.full((100,300,3),60,np.uint8)
        out=draw_diagnostics(img,{'fps':24,'hands':2,'tips':4})
        self.assertTrue(np.all(img==60))
        self.assertFalse(np.all(out==img))

class DetectionTests(unittest.TestCase):
    def test_extended_fingers_still_recognized(self):
        tips=extended_tips(synthetic_hand(),aspect=16/9)
        self.assertEqual(set(tips),{'thumb','index'})

    def test_slightly_bent_index_is_not_rejected(self):
        lm=synthetic_hand()
        # Displace index tip to make the finger imperfect but still extended.
        lm[8]=SimpleNamespace(x=.38,y=.26)
        self.assertIn('index',extended_tips(lm,aspect=16/9))

    def test_closed_index_rejected(self):
        lm=synthetic_hand()
        lm[8]=SimpleNamespace(x=.30,y=.46)
        self.assertNotIn('index',extended_tips(lm,aspect=16/9))

    def test_two_separate_hands_produce_four_points(self):
        result=make_result([(.20,'Left',.88),(.80,'Right',.90)])
        points,diag=choose_points(result,identity=HandIdentity(),now=5,diagnostics=True)
        self.assertEqual(set(points),set(NORMAL))
        self.assertEqual(diag['hands'],2)
        self.assertEqual(diag['tips'],4)

    def test_sudden_result_order_swap_preserves_identity(self):
        obj=HandIdentity()
        choose_points(make_result([(.20,'Left',.95),(.80,'Right',.95)]),identity=obj,now=5)
        points=choose_points(make_result([(.79,'Right',.95),(.21,'Left',.95)]),identity=obj,now=5.03)
        self.assertLess(points['left_index'][0],points['right_index'][0])

    def test_brief_label_flip_does_not_swap_hands(self):
        obj=HandIdentity()
        choose_points(make_result([(.20,'Left',.95),(.80,'Right',.95)]),identity=obj,now=5)
        points=choose_points(make_result([(.21,'Right',.51),(.79,'Left',.51)]),identity=obj,now=5.03)
        self.assertLess(points['left_index'][0],points['right_index'][0])

    def test_one_hand_reappears_in_previous_slot(self):
        obj=HandIdentity()
        choose_points(make_result([(.20,'Left',.95),(.80,'Right',.95)]),identity=obj,now=5)
        points=choose_points(make_result([(.79,'',0)]),identity=obj,now=5.08)
        self.assertEqual(set(points),{'right_thumb','right_index'})

    def test_missing_all_hands_diagnostic(self):
        points,diag=choose_points(None,identity=HandIdentity(),now=0,diagnostics=True)
        self.assertEqual(points,{})
        self.assertEqual(diag['hands'],0)

    def test_padding_reprojects_to_original_image(self):
        frame=np.zeros((200,400,3),np.uint8)
        rgb,tr=prepare_detection_image(frame,tracking_width=640,border_ratio=.05)
        self.assertEqual(rgb.shape[2],3)
        self.assertEqual(tr.inner_width,640)
        self.assertEqual(tr.inner_height,320)
        for x,y in [(0,0),(1,1),(.37,.62)]:
            px=(tr.pad_x+x*tr.inner_width)/tr.image_width
            py=(tr.pad_y+y*tr.inner_height)/tr.image_height
            rx,ry=tr.to_camera(px,py)
            self.assertAlmostEqual(rx,x,places=6)
            self.assertAlmostEqual(ry,y,places=6)

    def test_edge_landmarks_are_mapped_back_not_clamped_prematurely(self):
        transform=DetectionTransform(1100,660,50,30)
        x,y=transform.to_camera(50/1100,30/660)
        self.assertAlmostEqual(x,0)
        self.assertAlmostEqual(y,0)

    def test_bad_padding_rejected(self):
        with self.assertRaises(ValueError):
            prepare_detection_image(np.zeros((40,70,3),np.uint8),tracking_width=640,border_ratio=.5)

class SmoothingTests(unittest.TestCase):
    def test_short_dropout_holds_only_briefly(self):
        tr=SmoothTips(hold_seconds=.12)
        self.assertEqual(len(tr.update(NORMAL,now=100)),4)
        self.assertEqual(len(tr.update({},now=100.055)),4)
        self.assertEqual(len(tr.held_keys),4)
        self.assertEqual(len(tr.update({},now=100.125)),0)
        self.assertEqual(len(tr.previous),0)
        self.assertEqual(len(tr.held_keys),0)

    def test_smoothing_reacquisition_clears_held_marker(self):
        tr=SmoothTips()
        tr.update(NORMAL,now=1)
        tr.update({},now=1.03)
        reappeared=tr.update(NORMAL,now=1.06)
        self.assertEqual(len(reappeared),4)
        self.assertEqual(tr.held_keys,set())

    def test_hold_does_not_update_last_seen_time(self):
        tr=SmoothTips(hold_seconds=.12)
        tr.update(NORMAL,now=1)
        for now in (1.03,1.06,1.09,1.115):
            self.assertEqual(len(tr.update({},now=now)),4)
        self.assertEqual(len(tr.update({},now=1.13)),0)

    def test_invalid_coordinates_ignored(self):
        tr=SmoothTips()
        self.assertEqual(tr.update({'left_thumb':(np.nan,.3)},now=1),{})

    def test_portal_survives_short_dropout_but_expires(self):
        tr=SmoothTips()
        base=np.full((240,320,3),70,np.uint8)
        first=tr.update(NORMAL,now=5)
        self.assertTrue(render_effect(base,first)[1])
        held=tr.update({'left_thumb':NORMAL['left_thumb'],
                        'left_index':NORMAL['left_index'],
                        'right_thumb':NORMAL['right_thumb']},now=5.05)
        self.assertIn('right_index',tr.held_keys)
        self.assertTrue(render_effect(base,held,held_keys=tr.held_keys)[1])
        lost=tr.update({},now=5.13)
        self.assertFalse(render_effect(base,lost)[1])

if __name__=='__main__':
    unittest.main()
