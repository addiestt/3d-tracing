"""Offline unit + integration tests for v1.1 hand tracking (no webcam required)."""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from finger_core import DetectionTransform, render_effect
from finger_tracking_v11 import (
    TrackerSettings, OneEuro2D, PersistentHands, HandCandidate, TipState,
    AdvancedFingerTracker, _extract_hand_points, parse_mediapipe,
    adaptive_tracking_width,
)


def hand(x=.30,y=.89):
    base=[(.30,.78)]*21
    base[0]=(.30,.89);base[9]=(.33,.43)
    base[2]=(.21,.62);base[3]=(.16,.54);base[4]=(.10,.45)
    base[5]=(.31,.47);base[6]=(.31,.37);base[8]=(.31,.19)
    return [SimpleNamespace(x=a+x-.30,y=b+y-.89) for a,b in base]


def result(specs):
    # (wrist_x, label, confidence)
    return SimpleNamespace(
        hand_landmarks=[hand(x) for x,_,_ in specs],
        handedness=[[SimpleNamespace(category_name=label,score=score)]
                    for _,label,score in specs],
    )


def candidate(x,label='',confidence=.9):
    return HandCandidate(wrist=(x,.82),center=(x,.57),scale=.25,
                         label=label,confidence=confidence)


class PoseTests(unittest.TestCase):
    def test_open_hand_detects_two_tips(self):
        tips,reject=_extract_hand_points(hand(),16/9)
        self.assertEqual(set(tips),{'thumb','index'})
        self.assertEqual(reject,0)

    def test_closed_index_does_not_create_portal_corner(self):
        lm=hand(); lm[8]=SimpleNamespace(x=.31,y=.47)
        tips,_=_extract_hand_points(lm,16/9)
        self.assertNotIn('index',tips)

    def test_bent_index_still_detects(self):
        lm=hand(); lm[8]=SimpleNamespace(x=.39,y=.28)
        tips,_=_extract_hand_points(lm,16/9)
        self.assertIn('index',tips)

    def test_hysteresis_retains_marginal_index(self):
        lm=hand();lm[8]=SimpleNamespace(x=.31,y=.39)
        cold,_=_extract_hand_points(lm,16/9)
        warm,_=_extract_hand_points(lm,16/9,recent={'index'})
        self.assertTrue('index' not in cold or 'index' in warm)

    def test_no_fabricated_offscreen_tip(self):
        lm=hand();lm[8]=SimpleNamespace(x=1.08,y=.2)
        tips,_=_extract_hand_points(lm,16/9)
        self.assertNotIn('index',tips)

    def test_nan_landmarks_rejected(self):
        lm=hand();lm[5]=SimpleNamespace(x=float('nan'),y=.3)
        tips,_=_extract_hand_points(lm,16/9)
        self.assertEqual(tips,{})

    def test_transform_correctly_maps_padded_sample(self):
        tr=DetectionTransform(704,396,32,18)
        lms=hand()
        for p in lms:
            p.x=(p.x*tr.inner_width+tr.pad_x)/tr.image_width
            p.y=(p.y*tr.inner_height+tr.pad_y)/tr.image_height
        parsed=parse_mediapipe(SimpleNamespace(hand_landmarks=[lms],handedness=[]),tr)
        self.assertAlmostEqual(parsed[0].wrist[0],.30,places=5)
        self.assertAlmostEqual(parsed[0].wrist[1],.89,places=5)

    def test_no_detected_hands(self):
        self.assertEqual(parse_mediapipe(None),[])


class IdentityTests(unittest.TestCase):
    def test_initial_assignment_from_handedness(self):
        it=PersistentHands()
        assigned=it.assign([candidate(.25,'left'),candidate(.75,'right')],1.)
        self.assertLess(assigned['left'].wrist[0],assigned['right'].wrist[0])

    def test_order_swap_preserves_track(self):
        it=PersistentHands()
        it.assign([candidate(.25,'left'),candidate(.75,'right')],1.)
        assigned=it.assign([candidate(.74,'right'),candidate(.26,'left')],1.03)
        self.assertAlmostEqual(assigned['left'].wrist[0],.26)

    def test_handedness_noise_does_not_flip(self):
        it=PersistentHands()
        it.assign([candidate(.25,'left'),candidate(.75,'right')],1.)
        assigned=it.assign([candidate(.26,'right'),candidate(.74,'left')],1.033)
        self.assertAlmostEqual(assigned['left'].wrist[0],.26)
        self.assertGreater(it.flips_prevented,0)

    def test_crossing_with_velocity_keeps_identity(self):
        it=PersistentHands()
        it.assign([candidate(.35,'left'),candidate(.65,'right')],1.)
        it.assign([candidate(.45,'left'),candidate(.55,'right')],1.055)
        both=it.assign([candidate(.54,'left'),candidate(.46,'right')],1.11)
        self.assertGreater(both['left'].wrist[0],both['right'].wrist[0])

    def test_missing_hand_rejoins_track(self):
        it=PersistentHands()
        it.assign([candidate(.28,'left'),candidate(.78,'right')],1.)
        it.assign([candidate(.29,'left')],1.07)
        both=it.assign([candidate(.77,'right'),candidate(.30,'left')],1.12)
        self.assertAlmostEqual(both['right'].wrist[0],.77)

    def test_expiry_does_not_keep_stale_identity(self):
        it=PersistentHands(memory_seconds=.3)
        it.assign([candidate(.28,'left')],1.)
        it.assign([],1.4)
        self.assertEqual(it.tracks,{})


class FilteringTests(unittest.TestCase):
    def test_first_point_exact(self):
        f=OneEuro2D(TrackerSettings())
        self.assertTrue(np.allclose(f.update((.4,.5),2.),(.4,.5)))

    def test_smoothing_reduces_stationary_jitter(self):
        f=OneEuro2D(TrackerSettings())
        rng=np.random.default_rng(31)
        values=[]
        for i in range(100):
            values.append(f.update((.5+rng.normal(0,.015),.5),1+i/30)[0])
        self.assertLess(np.std(values[20:]),.013)

    def test_fast_motion_not_frozen(self):
        f=OneEuro2D(TrackerSettings())
        for i in range(25):
            x=.2+.022*i
            p=f.update((x,.5),1+i/30)
        self.assertGreater(p[0],.54)

    def test_single_frame_position_glitch_is_rejected(self):
        s=TrackerSettings()
        state=TipState(s)
        self.assertTrue(state.update((.20,.40),1.,s))
        self.assertFalse(state.update((.95,.95),1.03,s))
        self.assertEqual(state.rejected_outliers,1)

    def test_drop_prediction_is_bounded_and_expires(self):
        s=TrackerSettings()
        state=TipState(s)
        for i in range(7):
            state.update((.2+.014*i,.4),1+i/30,s)
        output=state.at(1.22,s)
        self.assertIsNotNone(output)
        self.assertGreaterEqual(output[0],state.last_position[0])
        self.assertIsNone(state.at(1.4,s))

    def test_huge_gap_reinitializes_smoothing(self):
        f=OneEuro2D(TrackerSettings())
        f.update((.2,.2),1.)
        new=f.update((.8,.8),2.)
        self.assertTrue(np.allclose(new,(.8,.8)))

    def test_nan_coordinates_not_accepted(self):
        s=TrackerSettings();state=TipState(s)
        self.assertFalse(state.update((float('nan'),.5),2.,s))

    def test_filter_clamps_projection_to_frame(self):
        s=TrackerSettings()
        state=TipState(s)
        state.update((.9,.9),1.,s)
        state.velocity=np.array([5.,5.])
        x,y=state.at(1.07,s)
        self.assertLessEqual(x,1.)
        self.assertLessEqual(y,1.)


class IntegrationTests(unittest.TestCase):
    def test_two_hands_four_points(self):
        tracker=AdvancedFingerTracker()
        tracker.observe(result([(.25,'Left',.9),(.75,'Right',.9)]),10.)
        pts,held,age=tracker.project(10.03)
        self.assertEqual(len(pts),4)
        self.assertFalse(held)
        self.assertEqual(tracker.detected_hands,2)

    def test_interpolated_portal_survives_a_single_missing_result(self):
        tracker=AdvancedFingerTracker()
        tracker.observe(result([(.25,'Left',.9),(.75,'Right',.9)]),5.)
        tracker.observe(result([(.25,'Left',.9)]),5.03)
        pts,held,_=tracker.project(5.08)
        self.assertEqual(len(pts),4)
        self.assertEqual(held,{'right_thumb','right_index'})
        self.assertTrue(render_effect(np.full((240,320,3),60,np.uint8),pts)[1])

    def test_missing_tips_expire_without_ghosting(self):
        tracker=AdvancedFingerTracker()
        tracker.observe(result([(.25,'Left',.9),(.75,'Right',.9)]),5.)
        tracker.observe(result([]),5.03)
        pts,_,_=tracker.project(5.18)
        self.assertEqual(pts,{})

    def test_render_does_not_change_outside_polygon(self):
        tracker=AdvancedFingerTracker()
        tracker.observe(result([(.25,'Left',.9),(.75,'Right',.9)]),5.)
        pts,_,_=tracker.project(5.02)
        frame=np.full((240,320,3),72,np.uint8)
        out,active=render_effect(frame,pts)
        self.assertTrue(active)
        self.assertTrue(np.array_equal(out[:8],frame[:8]))

    def test_statistics_have_measurable_age(self):
        tracker=AdvancedFingerTracker()
        tracker.observe(result([(.25,'Left',.9)]),5.)
        self.assertAlmostEqual(tracker.stats(5.05)['age_ms'],50.,delta=.01)

    def test_adaptive_width_picks_fast_path(self):
        self.assertEqual(adaptive_tracking_width('auto',60),640)
        self.assertEqual(adaptive_tracking_width('auto',12,edge=True),960)
        self.assertEqual(adaptive_tracking_width('auto',35),768)
        self.assertEqual(adaptive_tracking_width(640,12,edge=True),640)


if __name__=='__main__':
    unittest.main()
