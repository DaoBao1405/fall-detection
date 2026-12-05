"""Nested, video-grouped search for LSTM. Run from the project root.

    python -u scripts/optimize_lstm.py
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from falldet.config import load_config, save_config
from falldet.cv import folds_of
from falldet.dataset import samples_from_json, samples_to_json, scan_pose_dir
from falldet.metrics import classification_metrics, predicted_labels
from scripts.compare_architectures import calibrate_threshold, predictions, train_trial, write_json

CLASSES = ['fall', 'no_fall']
ARMS = ('reference_raw', 'reference_calibrated', 'optimized_raw', 'optimized_calibrated')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def plans():
    base = load_config(ROOT / 'configs/architecture_v2/lstm.yaml')
    base['train'].pop('decision_threshold', None)
    base['data'].update(test_size=0.2, val_size=0.2, cache_preprocess=True, group_split=True)
    base['train'].update(log_every=20, device='cpu')
    variants = {
        'c00_reference': ({}, {}),
        'c01_small32': ({'hidden': 32, 'dropout': 0.15}, {}),
        'c02_wide96': ({'hidden': 96, 'dropout': 0.3},
                       {'optimizer': 'adamw', 'lr': 0.0005, 'weight_decay': 0.001}),
        'c03_mean': ({'pooling': 'mean'}, {}),
        'c04_attention': ({'pooling': 'attention'},
                          {'optimizer': 'adamw', 'lr': 0.0005, 'weight_decay': 0.001}),
        'c05_bilstm48': ({'hidden': 48, 'bidirectional': True, 'dropout': 0.25},
                         {'optimizer': 'adamw', 'lr': 0.0005, 'weight_decay': 0.001}),
        'c06_adamw': ({}, {'optimizer': 'adamw', 'lr': 0.0003, 'weight_decay': 0.001}),
        'c07_unweighted': ({}, {'class_weights': False}),
    }
    result = {}
    for name, (model, train) in variants.items():
        cfg = copy.deepcopy(base)
        cfg['model']['lstm'].update(model)
        cfg['train'].update(train)
        result[name] = cfg
    return result


def assert_parts(parts):
    groups = [{s.group for s in items} for items in parts.values()]
    paths = [s.path for items in parts.values() for s in items]
    if len(paths) != len(set(paths)) or any(a & b for i, a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError('Video/path overlap between train, validation, test')
    if any(items and len({s.label for s in items}) != 2 for items in parts.values()):
        raise ValueError('Both classes are required in each populated split')


def aggregate(records):
    return dict(mean_raw_f1=float(np.mean([r['validation']['raw']['per_class']['fall']['f1'] for r in records])),
                mean_calibrated_f1=float(np.mean([r['validation']['calibrated']['per_class']['fall']['f1'] for r in records])),
                mean_loss=float(np.mean([r['validation']['loss'] for r in records])),
                parameters=records[0]['parameters'], records=records)


def selection_key(value):
    return (value['mean_raw_f1'], -value['mean_loss'], -value['parameters'])


def summarize(out):
    files = sorted((out / 'folds').glob('f*/evaluation.json'))
    pooled = {}
    for arm in ARMS:
        ys, labels = [], []
        for p in files:
            with np.load(p.parent / 'test_predictions.npz') as z:
                ys.extend(z['y'].tolist())
                labels.extend(z[arm].tolist())
        if ys:
            pooled[arm] = classification_metrics(ys, labels, CLASSES)
    return dict(completed_folds=len(files), folds=[read(p) for p in files], pooled=pooled)


def prf(m):
    f = m['per_class']['fall']
    return ' / '.join(f"{100*f[k]:.2f}" for k in ('precision', 'recall', 'f1'))


def report(out, manifest, summary, target):
    lines = ['# Tối ưu riêng LSTM: validation và test', '',
             f"Bắt đầu {manifest['date']}; hoàn tất {summary['completed_folds']}/5 outer folds.", '',
             '## Quy trình đã cố định trước khi train', '',
             '- Dữ liệu thật URFD camera 0: 610 cửa sổ, 66 fall và 544 no_fall, 70 video; input 100 × 36. Giữ nguyên pose/đặc trưng.',
             '- Giữ đúng 5 outer test folds theo video của đợt V2 để đối chiếu từng mẫu. Trong outer-train, dùng StratifiedGroupKFold 3 folds để chọn giữa 8 cấu hình. Các group train/validation/test không giao nhau.',
             '- Chọn cấu hình theo trung bình F1 lớp fall tại ngưỡng 0.5 trên 3 inner validation folds; hòa thì cross-entropy không trọng số thấp hơn, rồi ít tham số hơn. Không chọn theo outer-test.',
             f"- Tổng 8 × 3 × 5 = 120 inner fits, tối đa {manifest['inner_epochs']} epoch, patience {manifest['inner_patience']}. Sau đó train lại cấu hình thắng mỗi outer fold, tối đa {manifest['outer_epochs']} epoch, patience {manifest['outer_patience']}: thêm 5 fits.",
             '- Mỗi fit lưu best checkpoint bằng F1 fall validation, hòa thì loss thấp hơn. Tất cả run_training nhận test=[]; test chỉ được dự đoán sau khi lưu selection.json và ngưỡng.',
             '- Mỗi outer refit dùng lại đúng train/validation và seed của LSTM V2 cũ. Ngưỡng được chọn trên validation để tối đa F1 fall, không áp sàn recall 90% như đợt trước. Baseline V2 được hiệu chỉnh lại bằng cùng quy tắc để so sánh công bằng.',
             '- Cột raw là argmax, tương đương ngưỡng 0.5 ngoại trừ hòa xác suất. Không điều chỉnh tiếp kế hoạch từ điểm test trong đợt này.',
             '- Test URFD này đã được xem trong các đợt nghiên cứu trước và đã dùng để định hướng chọn LSTM. Do đó đây là so sánh nội bộ có tính khám phá, không phải một test ngoài hoàn toàn mới. Các cửa sổ chồng nhau không phải 610 sự kiện độc lập.', '',
             '## Không gian tìm kiếm', '',
             '| ID | LSTM | Optimizer / LR / WD | Trọng số lớp |', '|---|---|---|---|']
    for name, cfg in manifest['plans'].items():
        t = cfg['train']
        lines.append(f"| {name} | `{json.dumps(cfg['model']['lstm'], ensure_ascii=False)}` | {t['optimizer']} / {t['lr']} / {t['weight_decay']} | {t['class_weights']} |")
    lines += ['', '## Validation và test tách riêng', '',
              'P / R / F1 riêng lớp fall, đơn vị %. Inner là trung bình trên 3 folds. Outer validation dùng chọn checkpoint và ngưỡng nên có thể lạc quan; outer test chỉ dùng đánh giá.', '',
              '| Outer fold | Cấu hình chọn | Inner valid F1 raw | Outer valid P/R/F1 raw | Outer valid P/R/F1 chỉnh ngưỡng | Test P/R/F1 raw | Test P/R/F1 chỉnh ngưỡng | Ngưỡng |',
              '|---|---|---:|---|---|---|---|---:|']
    for f in summary['folds']:
        v = f['validation']
        lines.append(f"| {f['fold']} | {f['selected']} | {100*f['inner']['mean_raw_f1']:.2f} | {prf(v['raw'])} | {prf(v['calibrated'])} | {prf(f['optimized_raw'])} | {prf(f['optimized_calibrated'])} | {v['threshold']:.6f} |")
    lines += ['', '## Test gộp: mỗi cửa sổ xuất hiện đúng một lần khi đủ 5 folds', '',
              '| Phương án | Precision fall (%) | Recall fall (%) | F1 fall (%) | Weighted F1 (%) |', '|---|---:|---:|---:|---:|']
    titles = dict(reference_raw='LSTM V2 cũ, ngưỡng 0.5', reference_calibrated='LSTM V2 cũ, ngưỡng validation tối đa F1',
                  optimized_raw='LSTM tìm kiếm mới, ngưỡng 0.5', optimized_calibrated='LSTM tìm kiếm mới, ngưỡng validation tối đa F1')
    for arm, m in summary['pooled'].items():
        f = m['per_class']['fall']
        lines.append(f"| {titles[arm]} | {100*f['precision']:.2f} | {100*f['recall']:.2f} | {100*f['f1']:.2f} | {100*m['f1']:.2f} |")
    if summary['completed_folds'] == 5:
        new = summary['pooled']['optimized_raw']['per_class']['fall']['f1']
        old = summary['pooled']['reference_raw']['per_class']['fall']['f1']
        calibrated = summary['pooled']['optimized_calibrated']['per_class']['fall']['f1']
        lines += ['', f"F1 raw thay đổi {100*(new-old):+.2f} điểm %. Mục tiêu 80%: raw {'đạt' if new >= .8 else 'chưa đạt'}; sau chọn ngưỡng validation {'đạt' if calibrated >= .8 else 'chưa đạt'}. Giữ lại kết quả kể cả khi không cải thiện."]
    lines += ['', '## Checkpoint có validation và test cụ thể', '',
              'Để không chọn checkpoint bằng điểm test, luôn xuất model outer fold 0 vào final/ (quy tắc cố định trước khi train). Đây là checkpoint đã đánh giá trên test fold 0, không phải điểm gộp 5 folds và không phải model train trên toàn bộ 610 mẫu.', '',
              f"- Checkpoint, split, metrics: `{out.as_posix()}/final/`.",
              '- Cấu hình: `configs/lstm_tuned_20261119.yaml`.',
              '- Tất cả validation predictions, history, config, checkpoint: `trials/f<k>/<candidate>/i<j>/`.',
              '- Quyết định và dự đoán test từng fold: `folds/f<k>/`.',
              '- Manifest ghi kế hoạch, splits và hash mã/dữ liệu; resume chỉ khi chúng khớp.', '',
              '```powershell', r'.\.venv\Scripts\python.exe -u scripts/optimize_lstm.py',
              f'.\\.venv\\Scripts\\python.exe -m falldet.evaluate --run {out.as_posix()}/final', '```']
    if (out / 'final/selection.json').exists():
        value = read(out / 'final/selection.json')
        cfg = load_config(out / 'final/config.yaml')
        lines += ['', f"Cấu hình checkpoint fold 0: `{json.dumps(cfg['model']['lstm'], ensure_ascii=False)}`; train: `{json.dumps(cfg['train'], ensure_ascii=False)}`.",
                  f"Validation raw: {prf(value['refit']['validation']['raw'])}; validation chỉnh ngưỡng: {prf(value['refit']['validation']['calibrated'])}."]
    if (out / 'verification.json').exists():
        lines += ['', '## Kiểm chứng', ''] + [f'- {v}' for v in read(out / 'verification.json').values()]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('runs/lstm_nested_20261119'))
    ap.add_argument('--reference', type=Path, default=Path('runs/architecture_v2_20261119'))
    ap.add_argument('--report', type=Path, default=Path('docs/TOI_UU_LSTM_VALID_TEST.md'))
    ap.add_argument('--inner-epochs', type=int, default=80)
    ap.add_argument('--inner-patience', type=int, default=15)
    ap.add_argument('--outer-epochs', type=int, default=100)
    ap.add_argument('--outer-patience', type=int, default=20)
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    if min(args.inner_epochs, args.inner_patience, args.outer_epochs, args.outer_patience, args.threads) < 1:
        ap.error('Training limits must be positive')
    torch.set_num_threads(args.threads)
    out, reference = args.out, args.reference
    previous = read(reference / 'manifest.json')
    candidates = plans()
    for cfg in candidates.values():
        cfg['train'].update(epochs=args.inner_epochs, early_stopping_patience=args.inner_patience)
    outer_splits, inner_splits = previous['splits'], []
    for k, parts in enumerate(outer_splits):
        outer = {p: samples_from_json(v) for p, v in parts.items()}
        assert_parts(outer)
        keep = outer['train'] + outer['val']
        inners = []
        for train, val in folds_of(keep, 3, 9250+k, True):
            inner = {'train': [keep[i] for i in train], 'val': [keep[i] for i in val], 'test': []}
            assert_parts(inner)
            inners.append({p: samples_to_json(v) for p, v in inner.items()})
        inner_splits.append(inners)
    data_hash = hashlib.sha256()
    # Preserve the original relative path serialization used in the V2 manifest.
    pose_dir = Path(previous['pose_dir']).relative_to(ROOT)
    samples = scan_pose_dir(pose_dir, CLASSES)
    for s in samples:
        data_hash.update(s.path.encode())
        data_hash.update(Path(s.path).read_bytes())
    if data_hash.hexdigest() != previous['data_sha256']:
        raise ValueError('Reference dataset changed')
    source = [Path(__file__).resolve(), ROOT / 'scripts/compare_architectures.py', *sorted((ROOT / 'falldet').glob('*.py'))]
    baseline_files = [reference / 'manifest.json']
    for k in range(5):
        baseline_files += [reference / f'trials/f{k}/lstm/architecture/{name}' for name in ('best.pt', 'candidate.json', 'validation_predictions.npz')]
    manifest = dict(date=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds'),
                    reference=reference.as_posix(), plans=candidates, outer_splits=outer_splits, inner_splits=inner_splits,
                    data_sha256=data_hash.hexdigest(), inner_epochs=args.inner_epochs, inner_patience=args.inner_patience,
                    outer_epochs=args.outer_epochs, outer_patience=args.outer_patience, threads=args.threads,
                    torch=str(torch.__version__), numpy=np.__version__,
                    code_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source},
                    baseline_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline_files})
    if (out / 'manifest.json').exists():
        old = read(out / 'manifest.json')
        if {k:v for k,v in old.items() if k != 'date'} != {k:v for k,v in manifest.items() if k != 'date'}:
            raise ValueError('Manifest changed; use a different --out directory')
        manifest = old
    else:
        write_json(out / 'manifest.json', manifest)
    report(out, manifest, summarize(out), args.report)
    for k, serialized in enumerate(outer_splits):
        dest = out / 'folds' / f'f{k}'
        if (dest / 'evaluation.json').exists():
            print(f'CACHED outer {k}', flush=True)
            continue
        scores = {}
        for name, template in candidates.items():
            records = []
            for j, serialized_inner in enumerate(inner_splits[k]):
                cfg = copy.deepcopy(template)
                cfg['data']['seed'] = 9250 + 10*k + j
                inner = {p:samples_from_json(v) for p,v in serialized_inner.items()}
                print(f'TRAIN outer {k+1}/5 {name} inner {j+1}/3', flush=True)
                records.append(train_trial(cfg, out / 'trials' / f'f{k}' / name / f'i{j}', inner['train'], inner['val'], 0.0))
            scores[name] = aggregate(records)
        selected = max(scores, key=lambda n: selection_key(scores[n]))
        write_json(dest / 'inner_selection.json', dict(selected=selected, candidates=scores))
        outer = {p:samples_from_json(v) for p,v in serialized.items()}
        cfg = copy.deepcopy(candidates[selected])
        cfg['data']['seed'] = previous['seed'] + k
        cfg['train'].update(epochs=args.outer_epochs, early_stopping_patience=args.outer_patience)
        refit_dir = dest / 'selected'
        print(f'REFIT outer {k+1}/5 selected={selected}', flush=True)
        refit = train_trial(cfg, refit_dir, outer['train'], outer['val'], 0.0)
        baseline_dir = reference / 'trials' / f'f{k}' / 'lstm' / 'architecture'
        with np.load(baseline_dir / 'validation_predictions.npz') as z:
            baseline_validation = calibrate_threshold(z['y'], z['probs'], 0.0)
        decision = dict(fold=k, selected=selected, candidates=scores, refit=refit,
                        reference_validation=baseline_validation, threshold_objective='max_validation_fall_f1')
        # Selection and both thresholds are persisted before any outer-test inference.
        write_json(dest / 'selection.json', decision)
        y, probs, meta, _ = predictions(refit_dir / 'best.pt', outer['test'])
        baseline_y, baseline_probs, _, _ = predictions(baseline_dir / 'best.pt', outer['test'])
        np.testing.assert_array_equal(y, baseline_y)
        arrays = dict(reference_raw=baseline_probs.argmax(1), optimized_raw=probs.argmax(1),
                      reference_calibrated=predicted_labels(baseline_probs, CLASSES, baseline_validation['threshold']),
                      optimized_calibrated=predicted_labels(probs, CLASSES, refit['validation']['threshold']))
        np.savez_compressed(dest / 'test_predictions.npz', y=y, paths=np.array([s.path for s in outer['test']]),
                            reference_probs=baseline_probs, optimized_probs=probs, **arrays)
        evaluation = dict(fold=k, selected=selected, inner=scores[selected], validation=refit['validation'],
                          reference_validation=baseline_validation,
                          **{arm: classification_metrics(y, labels, CLASSES) for arm, labels in arrays.items()})
        ckpt = torch.load(refit_dir / 'best.pt', map_location='cpu', weights_only=True)
        ckpt['decision_threshold'] = refit['validation']['threshold']
        torch.save(ckpt, refit_dir / 'best.pt')
        cfg['train']['decision_threshold'] = ckpt['decision_threshold']
        save_config(cfg, refit_dir / 'config.yaml')
        write_json(refit_dir / 'split.json', serialized)
        training_metrics = read(refit_dir / 'metrics.json')
        training_metrics['validation'] = refit['validation']
        training_metrics['test'] = evaluation['optimized_calibrated']
        write_json(refit_dir / 'metrics.json', training_metrics)
        write_json(dest / 'evaluation.json', evaluation)
        summary = summarize(out)
        write_json(out / 'summary.json', summary)
        report(out, manifest, summary, args.report)
        print(f"DONE outer {k+1}/5: {selected}; test raw {prf(evaluation['optimized_raw'])}; calibrated {prf(evaluation['optimized_calibrated'])}", flush=True)
    # Fixed fold 0, never the fold with the highest test score.
    final = out / 'final'
    final.mkdir(parents=True, exist_ok=True)
    for filename in ('best.pt', 'last.pt', 'config.yaml', 'split.json', 'metrics.json', 'candidate.json', 'validation_predictions.npz'):
        shutil.copy2(out / 'folds/f0/selected' / filename, final / filename)
    shutil.copy2(out / 'folds/f0/selection.json', final / 'selection.json')
    save_config(load_config(final / 'config.yaml'), ROOT / 'configs/lstm_tuned_20261119.yaml')
    report(out, manifest, summarize(out), args.report)
    print('COMPLETE: 120 inner fits, five outer refits; final is predetermined fold 0', flush=True)


if __name__ == '__main__':
    main()
