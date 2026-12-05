"""Nested grouped tuning for Transformer or TCN, preserving old experiments.

    python -u scripts/optimize_temporal.py --model transformer
    python -u scripts/optimize_temporal.py --model tcn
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
import sklearn
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from falldet.config import load_config, save_config
from falldet.cv import folds_of
from falldet.dataset import samples_from_json, samples_to_json, scan_pose_dir
from falldet.metrics import classification_metrics, predicted_labels
from scripts.compare_architectures import calibrate_threshold, predictions, train_trial, write_json
from scripts.optimize_lstm import ARMS, aggregate, assert_parts, prf, read, selection_key, summarize


def plans(model):
    base = load_config(ROOT / f'configs/optimized/{model}.yaml')
    base['data'].update(test_size=0.2, val_size=0.2, cache_preprocess=True, group_split=True)
    base['train'].update(optimizer='adam', selection_metric='fall_f1', selection_tiebreak='loss',
                         device='cpu', log_every=20)
    base['train'].pop('decision_threshold', None)
    if model == 'transformer':
        variants = {
            'c00_original': ({}, {}),
            'c01_unweighted': ({}, {'class_weights': False}),
            'c02_adamw': ({}, {'optimizer': 'adamw', 'lr': 0.0003, 'weight_decay': 0.001}),
            'c03_shallow': ({'num_layers': 1, 'dropout': 0.3},
                            {'optimizer': 'adamw', 'lr': 0.0005, 'weight_decay': 0.001}),
            'c04_wide64': ({'d_model': 64, 'nhead': 4, 'dim_ff': 128, 'dropout': 0.3},
                           {'optimizer': 'adamw', 'lr': 0.0005, 'weight_decay': 0.001, 'class_weights': False}),
            'c05_v2_mean': ({'pooling': 'mean', 'independent_init': True}, {}),
            'c06_v2_meanmax': ({'pooling': 'meanmax', 'independent_init': True},
                               {'optimizer': 'adamw', 'lr': 0.0005, 'weight_decay': 0.001}),
            'c07_v2_unweighted': ({'pooling': 'mean', 'independent_init': True}, {'class_weights': False}),
        }
    else:
        variants = {
            'c00_original': ({}, {}),
            'c01_unweighted': ({}, {'class_weights': False}),
            'c02_adamw': ({'dropout': 0.2}, {'optimizer': 'adamw', 'lr': 0.001, 'weight_decay': 0.001}),
            'c03_small16': ({'channels': 16, 'dropout': 0.2}, {'lr': 0.001}),
            'c04_kernel3': ({'kernel': 3, 'layers': 4, 'dropout': 0.2}, {'lr': 0.001}),
            'c05_v2_residual': ({'residual': True, 'norm': 'layer'}, {}),
            'c06_v2_deep': ({'residual': True, 'norm': 'layer', 'layers': 4, 'dropout': 0.2},
                            {'optimizer': 'adamw', 'lr': 0.001, 'weight_decay': 0.001}),
            'c07_v2_small': ({'residual': True, 'norm': 'layer', 'channels': 16, 'dropout': 0.2},
                             {'optimizer': 'adamw', 'lr': 0.001, 'weight_decay': 0.001, 'class_weights': False}),
        }
    result = {}
    for name, (kwargs, training) in variants.items():
        cfg = copy.deepcopy(base)
        cfg['model'][model].update(kwargs)
        cfg['model']['architecture_version'] = 2 if name.startswith(('c05_', 'c06_', 'c07_')) else 1
        cfg['train'].update(training)
        result[name] = cfg
    return result


def report(out, manifest, summary, target):
    model, folds = manifest['model'], len(manifest['outer_splits'])
    n_inner, n_candidates = len(manifest['inner_splits'][0]), len(manifest['plans'])
    lines = [f'# Tối ưu {model.upper()}: validation và test', '',
             f"Bắt đầu {manifest['date']}; hoàn tất {summary['completed_folds']}/{folds} outer folds; mode={manifest['mode']}.", '',
             '## Giao thức', '',
             f"- URFD camera 0, {manifest['counts']['samples']} cửa sổ từ {manifest['counts']['videos']} video, {manifest['counts']['fall']} fall; input 100 × 36, pose/đặc trưng giữ nguyên.",
             f'- {folds} outer test folds theo video giống đợt V2. Trong outer-train, {n_inner} inner validation folds theo video; không giao group giữa các tập.',
             f'- {n_candidates} cấu hình, tổng {folds*n_candidates*n_inner} inner fits và {folds} refits. Chọn bằng trung bình F1 fall raw của inner validation; hòa thì loss thấp hơn rồi ít tham số hơn.',
             f"- Inner: tối đa {manifest['inner_epochs']} epoch, patience {manifest['inner_patience']}; outer refit: {manifest['outer_epochs']} epoch, patience {manifest['outer_patience']}. Best checkpoint dùng F1 fall validation, hòa thì unweighted cross-entropy thấp hơn.",
             '- Tất cả run_training nhận test=[]; lưu cấu hình và ngưỡng vào selection.json trước khi dự đoán outer-test. Refit có cùng train/val và seed với baseline cũ.',
             '- Baseline là cấu hình gốc trong configs/optimized đã train lại ở đợt V2, nhánh baseline (không phải nhánh V2 kiến trúc). Không chọn baseline bằng điểm test mới.',
             '- Ngưỡng chỉ tìm trên validation để tối đa F1 fall, không áp sàn recall. Baseline được hiệu chỉnh bằng cùng quy tắc. Giữ cả raw/argmax (tương đương ngưỡng 0.5 trừ hòa xác suất) để so sánh.',
             '- Test URFD đã được xem ở các đợt nghiên cứu trước, kể cả để định hướng đợt này. Đây là kết quả nghiên cứu nội bộ, chưa có test ngoài độc lập; cửa sổ chồng nhau không phải các sự kiện độc lập.',
             '- Kế hoạch được cố định trong manifest trước khi train; không sửa từ điểm test của đợt này. Chế độ smoke chỉ kiểm tra pipeline, không dùng làm kết quả thực nghiệm.', '',
             '## Cấu hình thử', '', '| ID | Kiến trúc | Optimizer / LR / WD | Class weights |', '|---|---|---|---|']
    for name, cfg in manifest['plans'].items():
        t = cfg['train']
        lines.append(f"| {name} | `{json.dumps(cfg['model'][model], ensure_ascii=False)}` | {t['optimizer']} / {t['lr']} / {t['weight_decay']} | {t['class_weights']} |")
    lines += ['', '## Validation và test tách riêng', '', 'P/R/F1 riêng lớp fall, đơn vị %. Inner là trung bình 3 validation folds trong chế độ thực nghiệm. Outer validation dùng chọn checkpoint/ngưỡng nên có thể lạc quan.', '',
              '| Fold | Chọn | Inner valid F1 raw | Outer valid P/R/F1 raw | Outer valid P/R/F1 chỉnh ngưỡng | Test P/R/F1 raw | Test P/R/F1 chỉnh ngưỡng | Ngưỡng |',
              '|---|---|---:|---|---|---|---|---:|']
    for f in summary['folds']:
        v = f['validation']
        lines.append(f"| {f['fold']} | {f['selected']} | {100*f['inner']['mean_raw_f1']:.2f} | {prf(v['raw'])} | {prf(v['calibrated'])} | {prf(f['optimized_raw'])} | {prf(f['optimized_calibrated'])} | {v['threshold']:.6f} |")
    lines += ['', '## Test gộp', '', 'Khi đủ 5 folds ở chế độ thực nghiệm, mỗi cửa sổ làm test đúng một lần. Đây là điểm của quy trình chọn cấu hình, không phải điểm của một checkpoint duy nhất.', '',
              '| Phương án | Precision fall (%) | Recall fall (%) | F1 fall (%) | Weighted F1 (%) |', '|---|---:|---:|---:|---:|']
    titles = dict(reference_raw='Baseline gốc, ngưỡng 0.5', reference_calibrated='Baseline gốc, ngưỡng validation',
                  optimized_raw='Tìm kiếm mới, ngưỡng 0.5', optimized_calibrated='Tìm kiếm mới, ngưỡng validation')
    for arm, m in summary['pooled'].items():
        f = m['per_class']['fall']
        lines.append(f"| {titles[arm]} | {100*f['precision']:.2f} | {100*f['recall']:.2f} | {100*f['f1']:.2f} | {100*m['f1']:.2f} |")
    if summary['completed_folds'] == folds:
        raw, old, calibrated = [summary['pooled'][a]['per_class']['fall']['f1'] for a in ('optimized_raw', 'reference_raw', 'optimized_calibrated')]
        lines += ['', f"Δ F1 raw {100*(raw-old):+.2f} điểm %. Mục tiêu 80%: raw {'đạt' if raw>=.8 else 'chưa đạt'}, ngưỡng validation {'đạt' if calibrated>=.8 else 'chưa đạt'}. Giữ mọi kết quả dù giảm."]
    lines += ['', '## Checkpoint và thông số xuất', '',
              'Cố định xuất checkpoint outer fold 0, không chọn fold có điểm test cao nhất. Checkpoint này có train/val/test cụ thể, không được train trên toàn bộ dữ liệu. Điểm fold 0 khác điểm test gộp.', '',
              f"- Checkpoint, config, split, metrics: `{out.as_posix()}/final/`.",
              f"- YAML: `{manifest['config_output']}`.",
              '- Toàn bộ cấu hình, validation predictions và history: trials/f<k>/<candidate>/i<j>/.',
              '- Lựa chọn, validation và test predictions: folds/f<k>/.',
              '- Manifest lưu mã/dữ liệu/baseline hashes, cấu hình và toàn bộ split; chỉ resume khi khớp.', '', '```powershell',
              f'.\\.venv\\Scripts\\python.exe -u scripts/optimize_temporal.py --model {model}',
              f'.\\.venv\\Scripts\\python.exe -m falldet.evaluate --run {out.as_posix()}/final',
              f'.\\.venv\\Scripts\\python.exe -m falldet.evaluate --run {out.as_posix()}/final --threshold 0.5', '```', '',
              'CLI mặc định dùng ngưỡng hiệu chỉnh đã lưu trong checkpoint; --threshold 0.5 để đối chiếu bảng raw.']
    if (out / 'final/config.yaml').exists():
        cfg = load_config(out / 'final/config.yaml')
        value = read(out / 'final/selection.json')
        lines += ['', f"Cấu hình fold 0: `{json.dumps(cfg['model'][model], ensure_ascii=False)}`.",
                  f"Train: `{json.dumps(cfg['train'], ensure_ascii=False)}`.",
                  f"Tham số học: {value['refit']['parameters']:,}; epoch tốt nhất: {value['refit']['selection']['best_epoch']}."]
    if (out / 'verification.json').exists():
        lines += ['', '## Kiểm chứng', ''] + [f'- {v}' for v in read(out / 'verification.json').values()]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', choices=['transformer', 'tcn'], required=True)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--report', type=Path)
    ap.add_argument('--reference', type=Path, default=Path('runs/architecture_v2_20261119'))
    ap.add_argument('--inner-epochs', type=int, default=80)
    ap.add_argument('--inner-patience', type=int, default=15)
    ap.add_argument('--outer-epochs', type=int, default=100)
    ap.add_argument('--outer-patience', type=int, default=20)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--smoke', action='store_true', help='Two candidates, two inner folds, one outer fold, one epoch; separate outputs')
    args = ap.parse_args()
    if min(args.inner_epochs, args.inner_patience, args.outer_epochs, args.outer_patience, args.threads) < 1:
        ap.error('Training settings must be positive')
    model, reference = args.model, args.reference
    suffix = '_smoke' if args.smoke else ''
    out = args.out or Path(f'runs/{model}_nested_20261119{suffix}')
    target = args.report or (out / 'report.md' if args.smoke else Path(f'docs/TOI_UU_{model.upper()}_VALID_TEST.md'))
    config_output = out / 'export_config.yaml' if args.smoke else Path(f'configs/{model}_tuned_20261119.yaml')
    if args.smoke:
        args.inner_epochs = args.inner_patience = args.outer_epochs = args.outer_patience = 1
    torch.set_num_threads(args.threads)
    previous = read(reference / 'manifest.json')
    candidates = plans(model)
    if args.smoke:
        candidates = dict(list(candidates.items())[:2])
    for cfg in candidates.values():
        cfg['train'].update(epochs=args.inner_epochs, early_stopping_patience=args.inner_patience)
    outer_splits = previous['splits'][:1] if args.smoke else previous['splits']
    inner_splits = []
    for k, serialized in enumerate(outer_splits):
        outer = {p:samples_from_json(v) for p,v in serialized.items()}
        assert_parts(outer)
        keep = outer['train'] + outer['val']
        inners = []
        for a, b in folds_of(keep, 2 if args.smoke else 3, 9250+k, True):
            parts = dict(train=[keep[i] for i in a], val=[keep[i] for i in b], test=[])
            assert_parts(parts)
            inners.append({p:samples_to_json(v) for p,v in parts.items()})
        inner_splits.append(inners)
    pose_dir = Path(previous['pose_dir']).relative_to(ROOT)
    samples = scan_pose_dir(pose_dir, ['fall', 'no_fall'])
    data_hash = hashlib.sha256()
    for sample in samples:
        data_hash.update(sample.path.encode())
        data_hash.update(Path(sample.path).read_bytes())
    if data_hash.hexdigest() != previous['data_sha256']:
        raise ValueError('Reference data changed')
    sources = [Path(__file__).resolve(), ROOT/'scripts/compare_architectures.py', ROOT/'scripts/optimize_lstm.py', *sorted((ROOT/'falldet').glob('*.py'))]
    baseline_files = [reference / 'manifest.json']
    for k in range(len(outer_splits)):
        baseline_files += [reference / f'trials/f{k}/{model}/baseline/{name}' for name in ('best.pt', 'candidate.json', 'validation_predictions.npz')]
    manifest = dict(model=model, mode='smoke' if args.smoke else 'experiment', date=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds'),
                    reference=reference.as_posix(), report=target.as_posix(), config_output=config_output.as_posix(), plans=candidates,
                    outer_splits=outer_splits, inner_splits=inner_splits, data_sha256=data_hash.hexdigest(),
                    counts=dict(samples=len(samples), videos=len({s.group for s in samples}), fall=sum(s.label==0 for s in samples)),
                    inner_epochs=args.inner_epochs, inner_patience=args.inner_patience, outer_epochs=args.outer_epochs,
                    outer_patience=args.outer_patience, threads=args.threads, torch=str(torch.__version__), numpy=np.__version__, sklearn=sklearn.__version__,
                    code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    baseline_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline_files})
    if (out/'manifest.json').exists():
        old = read(out/'manifest.json')
        if {k:v for k,v in old.items() if k!='date'} != {k:v for k,v in manifest.items() if k!='date'}:
            raise ValueError('Manifest changed; use another --out')
        manifest = old
    else:
        write_json(out/'manifest.json', manifest)
    report(out, manifest, summarize(out), target)
    for k, serialized in enumerate(outer_splits):
        dest = out/'folds'/f'f{k}'
        if (dest/'evaluation.json').exists():
            print(f'CACHED {model} outer {k}', flush=True)
            continue
        scores = {}
        for name, template in candidates.items():
            records = []
            for j, inner_serialized in enumerate(inner_splits[k]):
                cfg = copy.deepcopy(template)
                cfg['data']['seed'] = 9250 + 10*k + j
                inner = {p:samples_from_json(v) for p,v in inner_serialized.items()}
                print(f'TRAIN {model} outer {k+1}/{len(outer_splits)} {name} inner {j+1}/{len(inner_splits[k])}', flush=True)
                records.append(train_trial(cfg, out/'trials'/f'f{k}'/name/f'i{j}', inner['train'], inner['val'], 0.0))
            scores[name] = aggregate(records)
        selected = max(scores, key=lambda name: selection_key(scores[name]))
        write_json(dest/'inner_selection.json', dict(selected=selected, candidates=scores))
        outer = {p:samples_from_json(v) for p,v in serialized.items()}
        cfg = copy.deepcopy(candidates[selected])
        cfg['data']['seed'] = previous['seed'] + k
        cfg['train'].update(epochs=args.outer_epochs, early_stopping_patience=args.outer_patience)
        selected_dir = dest/'selected'
        print(f'REFIT {model} outer {k+1}, selected={selected}', flush=True)
        refit = train_trial(cfg, selected_dir, outer['train'], outer['val'], 0.0)
        baseline = reference/f'trials/f{k}/{model}/baseline'
        with np.load(baseline/'validation_predictions.npz') as z:
            baseline_validation = calibrate_threshold(z['y'], z['probs'], 0.0)
        write_json(dest/'selection.json', dict(fold=k, selected=selected, candidates=scores, refit=refit,
                    reference_validation=baseline_validation, threshold_objective='max_validation_fall_f1'))
        # All model/threshold decisions above precede outer-test inference.
        y, probs, _, _ = predictions(selected_dir/'best.pt', outer['test'])
        baseline_y, baseline_probs, _, _ = predictions(baseline/'best.pt', outer['test'])
        np.testing.assert_array_equal(y, baseline_y)
        labels = dict(reference_raw=baseline_probs.argmax(1), optimized_raw=probs.argmax(1),
                      reference_calibrated=predicted_labels(baseline_probs, ['fall','no_fall'], baseline_validation['threshold']),
                      optimized_calibrated=predicted_labels(probs, ['fall','no_fall'], refit['validation']['threshold']))
        np.savez_compressed(dest/'test_predictions.npz', y=y, paths=np.array([s.path for s in outer['test']]),
                            reference_probs=baseline_probs, optimized_probs=probs, **labels)
        evaluation = dict(fold=k, selected=selected, inner=scores[selected], validation=refit['validation'], reference_validation=baseline_validation,
                          **{arm:classification_metrics(y, pred, ['fall','no_fall']) for arm,pred in labels.items()})
        ckpt = torch.load(selected_dir/'best.pt', map_location='cpu', weights_only=True)
        ckpt['decision_threshold'] = refit['validation']['threshold']
        torch.save(ckpt, selected_dir/'best.pt')
        cfg['train']['decision_threshold'] = ckpt['decision_threshold']
        save_config(cfg, selected_dir/'config.yaml')
        write_json(selected_dir/'split.json', serialized)
        metrics = read(selected_dir/'metrics.json')
        metrics.update(validation=refit['validation'], test=evaluation['optimized_calibrated'])
        write_json(selected_dir/'metrics.json', metrics)
        write_json(dest/'evaluation.json', evaluation)
        summary = summarize(out)
        write_json(out/'summary.json', summary)
        report(out, manifest, summary, target)
        print(f"DONE {model} outer {k+1}: {selected}; test raw {prf(evaluation['optimized_raw'])}; calibrated {prf(evaluation['optimized_calibrated'])}", flush=True)
    final = out/'final'
    final.mkdir(parents=True, exist_ok=True)
    for name in ('best.pt','last.pt','config.yaml','split.json','metrics.json','candidate.json','validation_predictions.npz'):
        shutil.copy2(out/'folds/f0/selected'/name, final/name)
    shutil.copy2(out/'folds/f0/selection.json', final/'selection.json')
    save_config(load_config(final/'config.yaml'), config_output)
    report(out, manifest, summarize(out), target)
    print(f'COMPLETE {model}: all trials/refits, fixed fold 0 export; mode={manifest["mode"]}', flush=True)


if __name__ == '__main__':
    main()
