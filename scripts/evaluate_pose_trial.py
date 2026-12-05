"""Paired fixed-candidate check, selected on validation; original pipeline stays intact."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / 'webcam_ready/20261120_pose_trial'
OUT = ROOT / 'runs/pose_trial_20261120'
sys.path.insert(0, str(TRIAL / 'runtime'))

from falldet.metrics import classification_metrics
from falldet.models import load_checkpoint
from falldet.pose_health import CausalPoseRepair, assess_pose
from falldet.preprocess import prepare_sequence


def repaired(pose, stamps, conf_thr):
    fixer = CausalPoseRepair(conf_thr=conf_thr, max_gap=0.2)
    return np.stack([fixer.update(k, float(t))[0] for k, t in zip(pose, stamps)])


def sampled(pose, stamps, length):
    grid = np.linspace(stamps[0], stamps[-1], length)
    right = np.searchsorted(stamps, grid).clip(0, len(stamps) - 1)
    left = (right - 1).clip(0)
    ids = np.where(abs(grid - stamps[left]) <= abs(stamps[right] - grid), left, right)
    return pose[ids]


def prepare_case(item, scenario, pre):
    with np.load(item['path']) as data:
        pose = data['keypoints'].astype(np.float32)
        size = tuple(int(v) for v in data['size'])
        fps = float(data['fps']) if 'fps' in data else 30.0
    stamps = np.arange(len(pose)) / fps
    if scenario == '10fps_synthetic_occlusion':
        ids = np.arange(0, len(pose), max(1, round(fps / 10)))
        pose, stamps = pose[ids].copy(), stamps[ids]
        # Seed uses sample identity, never the ground-truth class.
        seed = 20261120 + int.from_bytes(hashlib.sha256(Path(item['path']).name.encode()).digest()[:4], 'little')
        rng = np.random.default_rng(seed)
        middle = int(rng.integers(2, max(3, len(pose) - 2)))
        pose[middle] = 0  # one 100 ms complete dropout
        start = int(rng.integers(1, max(2, len(pose) - 3)))
        pose[start:start + 2, [5, 7, 9, 11, 13, 15], :] = 0  # 200 ms partial occlusion
    fixed = repaired(pose, stamps, pre['conf_thr'])
    if scenario != 'stored_poses':
        raw_input = sampled(pose, stamps, pre['seq_len'])
        fixed_input = sampled(fixed, stamps, pre['seq_len'])
    else:
        raw_input, fixed_input = pose, fixed
    pair = [prepare_sequence(k, pre, frame_size=size) for k in (raw_input, fixed_input)]
    return pair, {'raw_last_pose_reliable': assess_pose(pose[-1], pre['conf_thr']).reliable}


def evaluate(items, model, meta, scenario):
    pairs, quality = zip(*(prepare_case(item, scenario, meta['preprocess']) for item in items))
    inputs = torch.from_numpy(np.stack(pairs).reshape(-1, meta['preprocess']['seq_len'], meta['in_dim']))
    with torch.inference_mode():
        probabilities = torch.cat([torch.softmax(model(chunk), dim=1) for chunk in inputs.split(64)]).numpy()
    probabilities = probabilities.reshape(len(items), 2, -1)
    classes = meta['classes']; fall = classes.index('fall'); labels = [item['label'] for item in items]
    result = {}
    for column, name in enumerate(['baseline', 'candidate']):
        predictions = np.where(probabilities[:, column, fall] >= 0.5, fall, 1 - fall)
        result[name] = classification_metrics(labels, predictions, classes)
    result['changed_windows'] = [dict(path=item['path'], true_label=classes[item['label']],
        baseline_p_fall=float(probs[0, fall]), candidate_p_fall=float(probs[1, fall]))
        for item, probs in zip(items, probabilities) if (probs[0, fall] >= .5) != (probs[1, fall] >= .5)]
    result['raw_last_pose_unreliable'] = sum(not q['raw_last_pose_reliable'] for q in quality)
    return result


def not_worse(result):
    baseline = result['baseline']['confusion_matrix']
    candidate = result['candidate']['confusion_matrix']
    return candidate[0][0] >= baseline[0][0] and candidate[1][0] <= baseline[1][0]


def main():
    torch.set_num_threads(2)
    plan = json.loads((OUT / 'plan.json').read_text(encoding='utf-8'))
    model, meta = load_checkpoint(TRIAL / 'models/lstm/best.pt')
    split = json.loads((TRIAL / 'models/lstm/split.json').read_text(encoding='utf-8'))
    scenarios = ['stored_poses', '10fps_synthetic_occlusion']
    result = {'plan': plan, 'scope':'paired window classifier check; no alert-level or labeled webcam claims',
              'threshold':0.5, 'validation':{}, 'test':None}
    for scenario in scenarios:
        result['validation'][scenario] = evaluate(split['val'], model, meta, scenario)
    clean = result['validation']['stored_poses']; stress = result['validation']['10fps_synthetic_occlusion']
    passed = (not_worse(clean) and not_worse(stress) and
              stress['candidate']['per_class']['fall']['f1'] > stress['baseline']['per_class']['fall']['f1'])
    result['validation_gate_passed'] = passed
    (OUT / 'validation_decision.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    if passed:
        result['test'] = {scenario:evaluate(split['test'], model, meta, scenario) for scenario in scenarios}
        passed = all(not_worse(r) for r in result['test'].values())
    result['accept_candidate'] = passed
    result['decision'] = 'candidate eligible for a labeled webcam trial' if passed else 'restore/keep original runtime; do not activate candidate'
    (OUT / 'comparison.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    for split_name in ['validation','test']:
        for scenario, pair in (result.get(split_name) or {}).items():
            for variant in ['baseline','candidate']:
                m=pair[variant]; p=m['per_class']['fall']
                print(f'{split_name} {scenario} {variant}: P={p["precision"]:.4f} R={p["recall"]:.4f} F1={p["f1"]:.4f} Acc={m["accuracy"]:.4f} CM={m["confusion_matrix"]}',flush=True)
    print(result['decision'],flush=True)


if __name__ == '__main__':
    main()
