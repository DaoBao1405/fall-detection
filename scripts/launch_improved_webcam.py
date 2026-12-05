"""Run the improved 2026-12-02 webcam bundle (grace period, smooth window, EMA/hysteresis, ensemble)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / 'webcam_ready' / '20261202_improved'


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def inside(bundle: Path, relative: str) -> Path:
    result = (bundle / relative).resolve()
    if not result.is_relative_to(bundle):
        raise ValueError(f'Bundle path must stay inside {bundle}: {relative}')
    return result


def check_models(bundle: Path, settings: dict, names: list[str]) -> None:
    runtime = inside(bundle, 'runtime')
    sys.path.insert(0, str(runtime))
    import torch
    from falldet.models import load_checkpoint
    torch.set_num_threads(settings['torch_threads'])
    torch.manual_seed(0)
    for name in names:
        saved = settings['models'][name]
        model, meta = load_checkpoint(inside(bundle, saved['run']) / 'best.pt')
        with torch.no_grad():
            out = model(torch.randn(2, meta['preprocess']['seq_len'], meta['in_dim']))
        assert out.shape == (2, len(meta['classes'])) and torch.isfinite(out).all()
        print(f'PASS {name}: checkpoint, preprocessing, output, threshold={saved["threshold"]}')
    from ultralytics import YOLO
    YOLO(str(inside(bundle, settings['pose_weights'])), task='pose')
    print('PASS: saved YOLO weights load; no camera opened')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument('--model', choices=['ensemble', 'transformer', 'lstm', 'tcn'])
    ap.add_argument('--source', help='webcam index (0, 1, ...) or video file')
    ap.add_argument('--fall-thr', type=float, help='optional threshold override')
    ap.add_argument('--device', default=None)
    ap.add_argument('--pose-device', default=None, help='override pose device (default from settings, e.g. intel:gpu)')
    ap.add_argument('--save', type=Path, help='record annotated video')
    ap.add_argument('--diagnostic-dir', type=Path, help='record raw/annotated video and pose telemetry')
    ap.add_argument('--no-show', action='store_true')
    ap.add_argument('--no-beep', action='store_true')
    ap.add_argument('--alert-dir', type=Path, default=Path('alerts'), help='folder to auto-save fall alert snapshots')
    ap.add_argument('--no-alert-save', action='store_true', help='disable automatic alert snapshot saving')
    ap.add_argument('--max-frames', type=int)
    ap.add_argument('--window-sec', type=float)
    ap.add_argument('--predict-sec', type=float)
    ap.add_argument('--target-fps', type=int, default=None, help='requested webcam FPS (default: 30)')
    ap.add_argument('--check-all', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    bundle = args.bundle.resolve()
    settings = read(bundle / 'settings.json')
    choice = args.model or settings['default_model']
    if args.check_all:
        check_models(bundle, settings, list(settings['models']))
        return

    member_names = settings['ensemble_members'] if choice == 'ensemble' else [choice]
    run_paths = [str(inside(bundle, settings['models'][n]['run'])) for n in member_names]
    threshold = args.fall_thr if args.fall_thr is not None else settings['models'][member_names[0]]['threshold']

    source = args.source if args.source is not None else settings['source']
    if not source.isdigit():
        source = str((ROOT / Path(source)).resolve())
        if not Path(source).is_file():
            ap.error(f'Video not found: {source}')

    command = [
        sys.executable, '-u', '-m', 'falldet.demo',
        '--runs', *run_paths,
        '--source', source,
        '--weights', str(inside(bundle, settings['pose_weights'])),
        '--imgsz', str(settings['pose_imgsz']),
        '--threads', str(settings['torch_threads']),
        '--device', args.device or settings['device'],
        '--fall-thr', str(threshold),
        '--reset-thr', str(settings['reset_thr']),
        '--ema-alpha', str(settings['ema_alpha']),
        '--high-suspected-thr', str(settings['high_suspected_thr']),
        '--high-suspected-hold', str(settings['high_suspected_hold']),
        '--stride', str(settings['stride']),
        '--consecutive', str(settings['consecutive']),
        '--hold-sec', str(settings['hold_sec']),
        '--warmup-frames', str(settings['warmup_frames']),
        '--quality-config', str(inside(bundle, 'quality.json')),
    ]
    pose_device = args.pose_device if args.pose_device is not None else settings.get('pose_device')
    if pose_device:
        command += ['--pose-device', str(pose_device)]
    if args.no_show:
        command.append('--no-show')
    if args.no_beep:
        command.append('--no-beep')
    if not args.no_alert_save and args.alert_dir is not None:
        command += ['--alert-dir', str((ROOT / args.alert_dir).resolve())]
    wsec = args.window_sec if args.window_sec is not None else settings['window_sec']
    psec = args.predict_sec if args.predict_sec is not None else settings['predict_sec']
    if source.isdigit() or args.window_sec is not None:
        command += ['--window-sec', str(wsec)]
    if source.isdigit():
        command += ['--predict-sec', str(psec)]
        target_fps = args.target_fps if args.target_fps is not None else settings.get('target_fps', 30)
        command += ['--target-fps', str(target_fps)]
    if args.diagnostic_dir is not None:
        command += ['--diagnostic-dir', str((ROOT / args.diagnostic_dir).resolve())]
    if args.max_frames is not None:
        command += ['--max-frames', str(args.max_frames)]
    if args.save is not None:
        path = (ROOT / args.save).resolve()
        if not args.dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
        command += ['--save', str(path)]

    print(f'Improved model: {choice} ({",".join(member_names)}); threshold={threshold}; source={source}', flush=True)
    if args.dry_run:
        print(subprocess.list2cmdline(command))
        return
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', OMP_NUM_THREADS=str(settings['torch_threads']),
               MKL_NUM_THREADS=str(settings['torch_threads']))
    result = subprocess.run(command, cwd=inside(bundle, 'runtime'), env=env)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
