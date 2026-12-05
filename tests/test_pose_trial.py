import importlib.util
from pathlib import Path

import numpy as np


source = Path(__file__).resolve().parents[1] / 'webcam_ready/20261120_pose_trial/runtime/falldet/pose_health.py'
spec = importlib.util.spec_from_file_location('pose_trial_under_test', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def pose():
    return np.full((17, 3), [100, 200, 0.9], dtype=np.float32)


def test_short_gap_repair_expires_despite_repeated_updates():
    repair = module.CausalPoseRepair(max_gap=0.2)
    repair.update(pose(), 0)
    missing = np.zeros((17, 3), np.float32)
    out, held = repair.update(missing, 0.1)
    assert held.all() and np.array_equal(out, pose())
    out, held = repair.update(missing, 0.21)
    assert not held.any() and not out.any()


def test_missing_one_joint_does_not_overwrite_observed_motion():
    repair = module.CausalPoseRepair()
    repair.update(pose(), 0)
    current = pose() + np.array([20, 30, 0], dtype=np.float32)
    current[11] = 0
    out, held = repair.update(current, 0.1)
    assert held.sum() == 1 and held[11]
    np.testing.assert_array_equal(out[12], current[12])


def test_reset_does_not_copy_old_person_into_new_track():
    repair = module.CausalPoseRepair()
    repair.update(pose(), 0)
    repair.reset()
    out, held = repair.update(np.zeros((17, 3)), 0.1)
    assert not out.any() and not held.any()


def test_missing_torso_has_low_quality_even_with_many_face_and_limb_joints():
    current = pose()
    current[[5, 6, 11, 12]] = 0
    health = module.assess_pose(current)
    assert health.visible == 13 and not health.reliable


def test_reliable_fall_alert_survives_loss_and_then_expires_to_unknown():
    alert = module.ObservationAlert()
    assert alert.update(0, 0.8, True)[0] == 'POSSIBLE FALL'
    assert alert.update(0.2, 0.8, True) == ('FALL DETECTED', True)
    assert alert.update(0.4, 0.1, False)[0] == 'FALL DETECTED'
    assert alert.update(3.3, 0.1, False)[0] == 'POSE LOST / INSUFFICIENT DATA'


def test_high_probability_on_missing_pose_is_unknown_not_normal_or_confirmed_fall():
    alert = module.ObservationAlert()
    for t in [0, 0.2, 0.4]:
        assert alert.update(t, 0.99, False) == ('POSE LOST / INSUFFICIENT DATA', False)


def test_fall_evidence_before_loss_is_preserved_as_suspected():
    alert = module.ObservationAlert()
    alert.update(0, 0.8, True)
    assert alert.update(0.2, 0.1, False)[0] == 'POSSIBLE FALL / POSE LOST'
