"""Behavior at pose discontinuities, real-time recovery, and retained fall alerts."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

RUNTIME = Path(__file__).resolve().parents[1] / 'webcam_ready/20261127_quality/runtime/falldet'
spec = importlib.util.spec_from_file_location('quality_observation_under_test', RUNTIME / 'observation.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def body():
    return np.full((15, 3), [100, 200, 0.9], dtype=np.float32)


def ready_guard():
    guard = module.ObservationGuard()
    for t in np.arange(0, 3.31, 0.1):
        observation = guard.observe(body(), float(t))
    assert observation.ready
    return guard, observation


@pytest.mark.parametrize('fps', [6, 10, 30])
def test_full_trusted_window_depends_on_capture_time(fps):
    guard = module.ObservationGuard()
    for t in np.arange(0, 3.3, 1/fps):
        assert not guard.observe(body(), float(t)).ready
    assert guard.observe(body(), 3.31).ready


def test_partial_pose_does_not_require_all_fifteen_joints():
    guard, _ = ready_guard()
    partial = body()
    partial[[0, 4, 7]] = 0
    observation = guard.observe(partial, 3.4)
    assert observation.visible == 12 and observation.ready


def test_missing_torso_rejected_despite_many_remaining_joints():
    guard = module.ObservationGuard()
    partial = body()
    partial[[2, 5, 9, 12]] = 0
    observation = guard.observe(partial, 0)
    assert observation.visible == 11 and not observation.reliable
    assert observation.reason == 'missing_torso'


def test_upper_body_only_is_unknown_not_normal():
    guard = module.ObservationGuard()
    closeup = body()
    closeup[[10, 11, 13, 14]] = 0
    observation = guard.observe(closeup, 0)
    assert not observation.reliable and observation.reason == 'missing_lower_body'
    assert module.FallDecision().state(0, observation) == 'POSE LOST / INSUFFICIENT DATA'


def test_lost_hip_anchor_cannot_switch_normalization_and_confirm_a_fall():
    guard, _ = ready_guard()
    partial = body(); partial[[8, 9]] = 0
    observation = guard.observe(partial, 3.4)
    assert observation.visible == 13 and observation.torso == 3
    assert not observation.ready and observation.reason == 'missing_mid_hip'


def test_abrupt_loss_triggers_recovery_even_if_joint_count_remains_high():
    guard, _ = ready_guard()
    partial = body()
    partial[[0, 3, 4, 7]] = 0
    observation = guard.observe(partial, 3.4)
    assert observation.visible == 11 and observation.reason == 'abrupt_pose_loss'
    assert not observation.ready and observation.reset_window


def test_pose_reappearance_cannot_immediately_classify_old_broken_history():
    guard, _ = ready_guard()
    loss = guard.observe(np.zeros((15, 3)), 3.4)
    assert loss.reset_window and not loss.ready
    for t in np.arange(3.5, 6.79, 0.1):
        observation = guard.observe(body(), float(t))
        assert not observation.ready
    assert guard.observe(body(), 6.81).ready


def test_interrupted_sequences_do_not_accumulate_time_as_if_unbroken():
    guard = module.ObservationGuard()
    for t in np.arange(0, 15, 0.1):
        p = np.zeros((15, 3)) if int(round(t*10)) % 20 == 19 else body()
        assert not guard.observe(p, float(t)).ready
    assert len(guard.history) < 40


def test_capture_gap_and_changed_person_reset_trusted_history():
    guard, _ = ready_guard()
    observation = guard.observe(body(), 4.0)
    assert not observation.ready and observation.reset_window and observation.reason == 'sampling_gap'
    for t in np.arange(4.1, 7.41, 0.1):
        observation = guard.observe(body(), float(t))
    assert observation.ready
    observation = guard.observe(body(), 7.5, track_changed=True)
    assert not observation.ready and observation.reason == 'track_changed'


def test_high_model_score_during_pose_loss_cannot_create_new_confirmed_fall():
    guard, valid = ready_guard()
    decision = module.FallDecision()
    decision.predict(3.3, .1, valid)
    for t in [3.4, 3.6, 3.8]:
        observation = guard.observe(np.zeros((15, 3)), t)
        assert not decision.predict(t, .99, observation)
        assert decision.state(t, observation) == 'POSE LOST / INSUFFICIENT DATA'
        assert decision.probability is None


def test_confirmed_fall_survives_loss_without_extending_alert_from_invalid_frames():
    guard, valid = ready_guard()
    decision = module.FallDecision()
    assert not decision.predict(3.3, .8, valid)
    assert decision.predict(3.5, .9, guard.observe(body(), 3.5))
    for t in [3.6, 4.0, 5.0, 6.4]:
        observation = guard.observe(np.zeros((15, 3)), t)
        decision.predict(t, .99, observation)
        assert decision.state(t, observation) == 'FALL DETECTED'
    observation = guard.observe(np.zeros((15, 3)), 6.6)
    decision.observe(observation)
    assert decision.state(6.6, observation) == 'POSE LOST / INSUFFICIENT DATA'


def test_unconfirmed_evidence_is_preserved_as_suspected_not_normal():
    guard, valid = ready_guard()
    decision = module.FallDecision()
    decision.predict(3.3, .8, valid)
    lost = guard.observe(np.zeros((15, 3)), 3.4)
    decision.observe(lost)
    assert decision.state(3.4, lost) == 'POSSIBLE FALL / POSE LOST'
    assert decision.state(6.4, lost) == 'POSE LOST / INSUFFICIENT DATA'


def test_recovery_does_not_reuse_unconfirmed_streak():
    guard, valid = ready_guard()
    decision = module.FallDecision()
    decision.predict(3.3, .8, valid)
    decision.observe(guard.observe(np.zeros((15, 3)), 3.4))
    for t in np.arange(3.5, 6.9, 0.1):
        observation = guard.observe(body(), float(t))
        decision.observe(observation)
    assert observation.ready
    assert not decision.predict(6.9, .8, observation)
    assert decision.streak == 1


def test_nonfinite_joints_are_missing_and_bad_clock_is_rejected():
    guard = module.ObservationGuard()
    p = body(); p[[2, 5, 9, 12]] = np.nan
    assert not guard.observe(p, 1).reliable
    with pytest.raises(ValueError):
        guard.observe(body(), .5)


def test_demo_blocks_inference_on_lost_and_recovering_pose(monkeypatch, capsys):
    import importlib
    import torch
    package_name = 'quality_runtime_integration'
    if package_name not in sys.modules:
        package_spec = importlib.util.spec_from_file_location(package_name, RUNTIME/'__init__.py',
                                                              submodule_search_locations=[str(RUNTIME)])
        package = importlib.util.module_from_spec(package_spec)
        sys.modules[package_name] = package
        package_spec.loader.exec_module(package)
    demo = importlib.import_module(package_name+'.demo')
    state = {'frame': -1, 'calls': [], 'released': False}

    class Camera:
        def __init__(self, source):
            pass
        def isOpened(self):
            return True
        def get(self, key):
            return 10.0
        def read(self):
            state['frame'] += 1
            return (True, np.zeros((180, 240, 3), np.uint8)) if state['frame'] < 95 else (False, None)
        def release(self):
            state['released'] = True

    class Estimator:
        track_changed = False
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, frame, timestamp=None):
            if 35 <= state['frame'] < 45:
                return np.zeros((17, 3), np.float32)
            return np.full((17, 3), [100, 100, .9], np.float32)

    class Model:
        def __call__(self, x):
            state['calls'].append(state['frame'])
            assert x.shape == (1, 100, 36)
            return torch.tensor([[0.0, 4.0]])

    pre = dict(seq_len=100, joints='body15', interpolate=False, use_conf=False,
               norm_mode='rp', conf_thr=.3, extra=['hip_y','hip_vy','neck_vy','aspect','torso'])
    monkeypatch.setattr(demo.cv2, 'VideoCapture', Camera)
    monkeypatch.setattr(demo, 'YoloPoseEstimator', Estimator)
    monkeypatch.setattr(demo, 'load_checkpoint', lambda *args: (Model(), {'classes':['fall','no_fall'],'preprocess':pre}))
    monkeypatch.setattr(sys, 'argv', ['demo','--run','unused','--source','replay.mp4','--no-show','--stride','1','--fall-thr','0.5'])
    demo.main()
    assert state['released'] and state['calls']
    assert not any(35 <= frame < 78 for frame in state['calls'])
    output = capsys.readouterr().out
    assert 'POSE LOST / INSUFFICIENT DATA' in output and 'RECOVERING POSE' in output
    assert 'FALL DETECTED' not in output


def fake_tracker(results):
    import importlib
    import torch
    from types import SimpleNamespace
    name = 'quality_pose_tracking_tests'
    if name not in sys.modules:
        package_spec = importlib.util.spec_from_file_location(name, RUNTIME/'__init__.py',
                                                              submodule_search_locations=[str(RUNTIME)])
        package = importlib.util.module_from_spec(package_spec)
        sys.modules[name] = package
        package_spec.loader.exec_module(package)
    pose_module = importlib.import_module(name+'.pose')

    class Boxes:
        def __init__(self, boxes):
            self.xyxy = torch.tensor(boxes,dtype=torch.float32).reshape(-1,4)
            self.conf = torch.full((len(boxes),),.9)
        def __len__(self):
            return len(self.xyxy)

    outputs = iter([SimpleNamespace(boxes=Boxes(boxes),keypoints=SimpleNamespace(
        data=torch.full((len(boxes),17,3),.9))) for boxes in results])
    estimator = pose_module.YoloPoseEstimator.__new__(pose_module.YoloPoseEstimator)
    estimator.model = lambda *args,**kwargs:[next(outputs)]
    estimator.device = 'cpu'; estimator.det_conf = .25; estimator.imgsz = 640
    estimator._prev_box = None; estimator._missing_since = None; estimator.track_changed = False
    return estimator


def test_track_reacquisition_resets_after_long_loss_but_not_short_loss():
    a = [[0,0,100,200]]
    estimator = fake_tracker([a,[],a,[],[],a])
    for timestamp,expected in [(0,False),(.1,False),(.2,False),(.3,False),(1.2,False),(1.3,True)]:
        estimator(np.zeros((240,320,3)),timestamp=timestamp)
        assert estimator.track_changed is expected


def test_ambiguous_person_switch_is_marked_for_history_reset():
    estimator = fake_tracker([[[0,0,100,200]],[[300,0,400,200],[500,0,600,200]]])
    estimator(np.zeros((240,640,3)),timestamp=0)
    estimator(np.zeros((240,640,3)),timestamp=.1)
    assert estimator.track_changed
