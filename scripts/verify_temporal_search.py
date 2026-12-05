"""Independently audit the completed nested Transformer/TCN experiments."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from falldet.config import load_config
from falldet.dataset import samples_from_json, scan_pose_dir
from scripts.compare_architectures import predictions, write_json
from scripts.optimize_lstm import ARMS, assert_parts, read
from scripts.optimize_temporal import report


def check_metrics(y, labels, saved):
    m = classification_report(y, labels, labels=[0, 1], target_names=['fall', 'no_fall'], output_dict=True, zero_division=0)
    assert confusion_matrix(y, labels, labels=[0, 1]).tolist() == saved['confusion_matrix']
    for name in ('fall', 'no_fall'):
        for key, metric in (('precision','precision'), ('recall','recall'), ('f1','f1-score')):
            np.testing.assert_allclose(saved['per_class'][name][key], m[name][metric], atol=1e-12)
    for key, metric in (('precision','precision'), ('recall','recall'), ('f1','f1-score')):
        np.testing.assert_allclose(saved[key], m['weighted avg'][metric], atol=1e-12)


def check_validation(record, path, expected_labels):
    with np.load(path) as z:
        y, probs = z['y'], z['probs']
        np.testing.assert_array_equal(y, expected_labels)
        assert np.isfinite(probs).all()
        validation = record['validation']
        check_metrics(y, probs.argmax(1), validation['raw'])
        check_metrics(y, np.where(probs[:,0] >= validation['threshold'],0,1), validation['calibrated'])
        precision, recall, _ = precision_recall_curve(y == 0, probs[:,0])
        best = np.max(2*precision*recall / np.maximum(precision+recall,1e-12))
        np.testing.assert_allclose(validation['calibrated']['per_class']['fall']['f1'],best,atol=1e-12)
        loss = float(-np.log(np.maximum(probs[np.arange(len(y)),y],1e-8)).mean())
        np.testing.assert_allclose(validation['loss'],loss,atol=1e-12)


def audit(out):
    torch.set_num_threads(2)
    manifest, summary = read(out/'manifest.json'), read(out/'summary.json')
    model = manifest['model']
    assert manifest['mode']=='experiment' and summary['completed_folds']==5
    for rel, digest in manifest['code_sha256'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
    for rel, digest in manifest['baseline_sha256'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
    reference = ROOT/manifest['reference']
    previous = read(reference/'manifest.json')
    pose_dir = Path(previous['pose_dir']).relative_to(ROOT)
    samples = scan_pose_dir(pose_dir,['fall','no_fall'])
    canonical = {s.path:s for s in samples}
    assert len(samples)==610 and sum(s.label==0 for s in samples)==66
    digest = hashlib.sha256()
    for s in samples:
        digest.update(s.path.encode())
        digest.update(Path(s.path).read_bytes())
    assert digest.hexdigest()==manifest['data_sha256']==previous['data_sha256']
    assert len(list((out/'trials').glob('*/*/*/candidate.json')))==120
    assert len(list((out/'folds').glob('*/selected/candidate.json')))==5
    print(f'PASS {model}: source/data/baseline hashes, 120 trials, 5 refits',flush=True)
    all_y, all_paths = [],[]
    pooled = {arm:[] for arm in ARMS}
    for k in range(5):
        serialized = manifest['outer_splits'][k]
        outer = {p:samples_from_json(v) for p,v in serialized.items()}
        assert_parts(outer)
        assert {s.path for items in outer.values() for s in items}==set(canonical)
        assert serialized==previous['splits'][k]
        test_groups = {s.group for s in outer['test']}
        keep = {s.path for s in outer['train']+outer['val']}
        coverage = []
        for inner in manifest['inner_splits'][k]:
            parts = {p:samples_from_json(v) for p,v in inner.items()}
            assert_parts(parts)
            assert not test_groups & {s.group for items in parts.values() for s in items}
            assert {s.path for items in parts.values() for s in items}==keep
            coverage.extend(s.path for s in parts['val'])
        assert len(coverage)==len(set(coverage))==len(keep)
        dest = out/'folds'/f'f{k}'
        selection,evaluation = read(dest/'selection.json'),read(dest/'evaluation.json')
        scores = {}
        for name in manifest['plans']:
            records = []
            for j in range(3):
                trial = out/'trials'/f'f{k}'/name/f'i{j}'
                split,metrics,record = [read(trial/f'{p}.json') for p in ('split','metrics','candidate')]
                assert split==manifest['inner_splits'][k][j] and split['test']==[]
                assert 'test' not in metrics
                assert all(np.isfinite(h['loss']) and np.isfinite(h['val_loss']) for h in metrics['history'])
                check_validation(record,trial/'validation_predictions.npz',[s['label'] for s in split['val']])
                records.append(record)
            f1 = float(np.mean([r['validation']['raw']['per_class']['fall']['f1'] for r in records]))
            loss = float(np.mean([r['validation']['loss'] for r in records]))
            scores[name] = (f1,-loss,-records[0]['parameters'])
            assert selection['candidates'][name]['records']==records
            np.testing.assert_allclose(selection['candidates'][name]['mean_raw_f1'],f1,atol=1e-12)
        assert selection['selected']==max(scores,key=scores.get)==evaluation['selected']
        selected = dest/'selected'
        assert read(selected/'split.json')==serialized
        record,cfg = read(selected/'candidate.json'),load_config(selected/'config.yaml')
        check_validation(record,selected/'validation_predictions.npz',[s.label for s in outer['val']])
        baseline = reference/f'trials/f{k}/{model}/baseline'
        check_validation({'validation':selection['reference_validation']},baseline/'validation_predictions.npz',[s.label for s in outer['val']])
        with np.load(dest/'test_predictions.npz') as z:
            np.testing.assert_array_equal(z['y'],[s.label for s in outer['test']])
            assert z['paths'].tolist()==[s.path for s in outer['test']]
            for label,checkpoint,threshold in (
                ('optimized',selected/'best.pt',record['validation']['threshold']),
                ('reference',baseline/'best.pt',selection['reference_validation']['threshold'])):
                y,probs,meta,parameters = predictions(checkpoint,outer['test'])
                np.testing.assert_array_equal(y,z['y'])
                np.testing.assert_allclose(probs,z[f'{label}_probs'],rtol=1e-6,atol=1e-7)
                np.testing.assert_array_equal(probs.argmax(1),z[f'{label}_raw'])
                np.testing.assert_array_equal(np.where(probs[:,0]>=threshold,0,1),z[f'{label}_calibrated'])
                if label=='optimized':
                    assert meta['decision_threshold']==cfg['train']['decision_threshold']==threshold
                    assert meta['model_kwargs']==cfg['model'][model] and parameters==record['parameters']
                    assert meta['architecture_version']==cfg['model']['architecture_version']
            all_y.extend(z['y'].tolist())
            all_paths.extend(z['paths'].tolist())
            for arm in ARMS:
                check_metrics(z['y'],z[arm],evaluation[arm])
                pooled[arm].extend(z[arm].tolist())
        y,probs,_,_ = predictions(selected/'best.pt',outer['val'])
        with np.load(selected/'validation_predictions.npz') as z:
            np.testing.assert_array_equal(y,z['y'])
            np.testing.assert_allclose(probs,z['probs'],rtol=1e-6,atol=1e-7)
        print(f'PASS {model} fold {k}: selection, 24 validations, video isolation, reloaded weights/test metrics',flush=True)
    assert len(all_paths)==len(set(all_paths))==610 and set(all_paths)==set(canonical)
    for arm in ARMS:
        check_metrics(all_y,pooled[arm],summary['pooled'][arm])
    final = out/'final'
    for name in ('best.pt','config.yaml','split.json','metrics.json'):
        assert (final/name).read_bytes()==(out/'folds/f0/selected'/name).read_bytes()
    assert load_config(final/'config.yaml')==load_config(ROOT/manifest['config_output'])
    checks = dict(artifacts='Đã kiểm tra hash mã/dữ liệu/baseline, đủ 120 inner fits và 5 refits, split theo video không giao nhau. Mỗi cửa sổ có đúng một dự đoán outer-test.',
                  validation='Đối chiếu 120 inner validation predictions, tính lại P/R/F1 bằng sklearn và kiểm tra ngưỡng đạt F1 validation tốt nhất. Lựa chọn khớp trung bình 3 inner fold; mọi inner fit có test=[] và không có test metrics.',
                  checkpoint='Nạp lại 5 checkpoint mới và 5 baseline để tái tạo mọi dự đoán test; tái tạo validation của 5 checkpoint mới. Metadata, tham số, config, threshold và checkpoint final khớp fold 0 cố định trước.',
                  preflight='Cả 16 cấu hình Transformer/TCN qua forward, backward với gradient hữu hạn và nạp lại cho logits khớp từng giá trị. Pipeline smoke cả hai model hoàn tất riêng, không dùng điểm smoke trong báo cáo này.',
                  scope='Test URFD này đã được xem ở đợt trước; chưa xác nhận trên bộ ngoài độc lập.')
    write_json(out/'verification.json',checks)
    report(out,manifest,summary,ROOT/manifest['report'])
    print(f'PASS {model}: complete independent audit; report updated',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    audit(parser.parse_args().out)
