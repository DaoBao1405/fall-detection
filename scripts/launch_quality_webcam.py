"""Run a saved, frozen webcam bundle without retraining or choosing new thresholds."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / 'webcam_ready' / '20261127_quality'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inside(bundle, relative):
    result = (bundle / relative).resolve()
    if not result.is_relative_to(bundle):
        raise ValueError(f'Bundle path must stay inside {bundle}: {relative}')
    return result


def verified_settings(bundle):
    manifest = read(bundle / 'manifest.json')
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != manifest['launcher_sha256']:
        raise ValueError('The webcam launcher changed after this bundle was saved')
    for relative, expected in manifest['sha256'].items():
        path = inside(bundle, relative)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Saved bundle file missing or changed: {relative}')
    settings = read(bundle / 'settings.json')
    if settings['default_model'] not in settings['models']:
        raise ValueError('Invalid default model')
    return settings


def check_models(bundle, settings, names):
    runtime = inside(bundle, 'runtime')
    sys.path.insert(0, str(runtime))
    import torch
    import falldet.models as model_module
    from falldet.models import load_checkpoint, count_parameters
    assert Path(model_module.__file__).resolve().is_relative_to(runtime)
    torch.set_num_threads(settings['torch_threads'])
    torch.manual_seed(0)
    for name in names:
        saved = settings['models'][name]
        model, meta = load_checkpoint(inside(bundle, saved['run']) / 'best.pt')
        assert meta['classes'] == saved['classes']
        assert meta['model_kwargs'] == saved['model_kwargs']
        assert meta['preprocess'] == saved['preprocess']
        assert meta['in_dim'] == saved['in_dim']
        assert meta['decision_threshold'] == saved['threshold']
        assert count_parameters(model) == saved['parameters']
        with torch.no_grad():
            output = model(torch.randn(2, meta['preprocess']['seq_len'], meta['in_dim']))
        assert output.shape == (2, len(meta['classes'])) and torch.isfinite(output).all()
        print(f'PASS {name}: checkpoint, preprocessing, output, threshold={saved["threshold"]}')
    from ultralytics import YOLO
    YOLO(str(inside(bundle, settings['pose_weights'])))
    print('PASS: saved YOLO weights load; no camera opened')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument('--model', choices=['transformer', 'lstm', 'tcn'])
    ap.add_argument('--source', help='webcam index (0, 1, ...) or video file')
    ap.add_argument('--fall-thr', type=float, help='optional explicit threshold override')
    ap.add_argument('--device', default=None)
    ap.add_argument('--save', type=Path, help='record annotated video only when explicitly specified')
    ap.add_argument('--diagnostic-dir', type=Path, help='explicitly record raw/annotated video and pose telemetry locally')
    ap.add_argument('--no-show', action='store_true')
    ap.add_argument('--max-frames', type=int)
    ap.add_argument('--window-sec', type=float, help='live capture duration, default 3.3 s')
    ap.add_argument('--predict-sec', type=float, help='minimum live prediction interval, default 0.2 s')
    ap.add_argument('--check', action='store_true', help='check selected saved model; no camera')
    ap.add_argument('--check-all', action='store_true', help='check all saved models; no camera')
    ap.add_argument('--dry-run', action='store_true', help='print the exact launch command; no camera')
    args = ap.parse_args()
    bundle = args.bundle.resolve()
    settings = verified_settings(bundle)
    name = args.model or settings['default_model']
    saved = settings['models'][name]
    if args.check or args.check_all:
        check_models(bundle, settings, list(settings['models']) if args.check_all else [name])
        return
    source = args.source if args.source is not None else settings['source']
    if not source.isdigit():
        video = Path(source)
        source = str((ROOT / video).resolve())
        if not Path(source).is_file():
            ap.error(f'Video not found: {source}')
    threshold = saved['threshold'] if args.fall_thr is None else args.fall_thr
    if not 0 <= threshold <= 1:
        ap.error('fall-thr must be between zero and one')
    command = [sys.executable, '-u', '-m', 'falldet.demo',
        '--run', str(inside(bundle, saved['run'])), '--source', source,
        '--weights', str(inside(bundle, settings['pose_weights'])),
        '--imgsz', str(settings['pose_imgsz']), '--threads', str(settings['torch_threads']),
        '--device', args.device or settings['device'], '--fall-thr', str(threshold),
        '--stride', str(settings['stride']), '--consecutive', str(settings['consecutive']),
        '--hold-sec', str(settings['hold_sec']), '--warmup-frames', str(settings['warmup_frames'])]
    if args.no_show:
        command.append('--no-show')
    for option, value in [('--window-sec', args.window_sec if args.window_sec is not None else settings['window_sec']),
                          ('--predict-sec', args.predict_sec if args.predict_sec is not None else settings['predict_sec'])]:
        if not value > 0:
            ap.error(f'{option} must be positive')
        if source.isdigit() or (option == '--window-sec' and args.window_sec is not None):
            command += [option, str(value)]
    command += ['--quality-config', str(inside(bundle, 'quality.json'))]
    if args.diagnostic_dir is not None:
        command += ['--diagnostic-dir', str((ROOT/args.diagnostic_dir).resolve())]
    if args.max_frames is not None:
        if args.max_frames < 1:
            ap.error('max-frames must be positive')
        command += ['--max-frames', str(args.max_frames)]
    if args.save is not None:
        path = (ROOT / args.save).resolve()
        if not args.dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
        command += ['--save', str(path)]
    print(f'Saved model: {name}; threshold={threshold}; source={source}', flush=True)
    if args.dry_run:
        print(subprocess.list2cmdline(command))
        return
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', OMP_NUM_THREADS=str(settings['torch_threads']), MKL_NUM_THREADS=str(settings['torch_threads']))
    result = subprocess.run(command, cwd=inside(bundle, 'runtime'), env=env)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
