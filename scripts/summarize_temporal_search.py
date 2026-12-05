"""Write one Vietnamese report combining the two temporal-model experiments."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def main():
    models = ('transformer','tcn')
    results = {}
    lines = ['# Kết quả tối ưu Transformer và TCN', '',
             '## Phương pháp', '',
             '- URFD camera 0: 610 cửa sổ, 66 fall, 544 no_fall, 70 video; input 100 × 36.',
             '- Mỗi model thử 8 cấu hình × 3 inner validation folds × 5 outer folds = 120 inner fits, rồi 5 outer refits.',
             '- Chọn cấu hình bằng trung bình F1 fall trên inner validation, hòa thì loss rồi số tham số. Chọn checkpoint/ngưỡng bằng outer validation. Mọi lựa chọn được ghi trước khi dự đoán outer-test.',
             '- Baseline là cấu hình gốc trước thay đổi V2, train lại trên cùng split/seed ở đợt so sánh kiến trúc. Test chia theo video, mỗi cửa sổ làm test một lần khi đủ 5 folds.',
             '- Dữ liệu URFD đã được xem ở đợt trước; đây là nghiên cứu nội bộ, chưa xác nhận trên bộ ngoài độc lập. Giữ cả kết quả giảm.',
             '- Cố định xuất checkpoint fold 0 cho mỗi model, không chọn fold có điểm test cao nhất. Điểm checkpoint fold 0 không phải điểm gộp 5 folds.', '',
             '## Tiến độ', '', '| Model | Inner fits | Outer folds hoàn tất |', '|---|---:|---:|']
    for name in models:
        out = ROOT/f'runs/{name}_nested_20261119'
        manifest = read(out/'manifest.json')
        summary = read(out/'summary.json') if (out/'summary.json').exists() else dict(completed_folds=0,pooled={},folds=[])
        count = len(list((out/'trials').glob('*/*/*/candidate.json')))
        lines.append(f"| {name} | {count}/120 | {summary['completed_folds']}/5 |")
        results[name] = (out,manifest,summary)
    assert results['transformer'][1]['outer_splits']==results['tcn'][1]['outer_splits']
    assert results['transformer'][1]['data_sha256']==results['tcn'][1]['data_sha256']
    complete = all(v[2]['completed_folds']==5 for v in results.values())
    lines += ['', 'Trạng thái: '+('hoàn tất cả hai model.' if complete else 'đang chạy; chưa dùng số liệu thiếu fold để kết luận.'), '',
              '## Test gộp tại ngưỡng 0.5', '', 'Precision, Recall, F1 riêng lớp fall, đơn vị %.', '',
              '| Model | Folds | Baseline P / R / F1 | Tối ưu P / R / F1 | Δ F1 (điểm %) |', '|---|---:|---|---|---:|']
    def prf(metrics):
        f = metrics['per_class']['fall']
        return ' / '.join(f'{100*f[k]:.2f}' for k in ('precision','recall','f1'))
    for name,(_,_,s) in results.items():
        if s['pooled']:
            old,new = s['pooled']['reference_raw'],s['pooled']['optimized_raw']
            delta = 100*(new['per_class']['fall']['f1']-old['per_class']['fall']['f1'])
            lines.append(f"| {name} | {s['completed_folds']} | {prf(old)} | {prf(new)} | {delta:+.2f} |")
    lines += ['', '## Test sau chọn ngưỡng bằng validation', '',
              '| Model | Baseline P / R / F1 | Tối ưu P / R / F1 | Δ F1 (điểm %) |', '|---|---|---|---:|']
    for name,(_,_,s) in results.items():
        if s['pooled']:
            old,new = s['pooled']['reference_calibrated'],s['pooled']['optimized_calibrated']
            delta = 100*(new['per_class']['fall']['f1']-old['per_class']['fall']['f1'])
            lines.append(f'| {name} | {prf(old)} | {prf(new)} | {delta:+.2f} |')
    lines += ['', 'Ngưỡng tối đa F1 chỉ chọn trên validation; không áp sàn recall. CLI mặc định dùng ngưỡng checkpoint; dùng --threshold 0.5 để tái tạo bảng raw.', '',
              '## Thông số checkpoint xuất (fold 0)', '']
    for name,(out,m,s) in results.items():
        lines += [f'### {name}', '', f'- [Báo cáo chi tiết validation/test](TOI_UU_{name.upper()}_VALID_TEST.md).']
        if (out/'final/config.yaml').exists() and (out/'final/selection.json').exists():
            # Read the exact exported configuration without requiring PyYAML.
            selection = read(out/'final/selection.json')
            chosen = selection['selected']
            cfg = m['plans'][chosen]
            f = s['folds'][0]
            lines += [f'- Nhánh: {chosen}; tham số học: {selection["refit"]["parameters"]:,}.',
                      f'- Kiến trúc: `{json.dumps(cfg["model"][name],ensure_ascii=False)}`.',
                      f'- Train đã xuất (YAML đầy đủ): `{m["config_output"]}`.',
                      f'- Validation raw P/R/F1: {prf(f["validation"]["raw"])}; test raw P/R/F1: {prf(f["optimized_raw"])}.',
                      f'- Validation chỉnh ngưỡng P/R/F1: {prf(f["validation"]["calibrated"])}; test chỉnh ngưỡng P/R/F1: {prf(f["optimized_calibrated"])}.',
                      f'- Checkpoint: `runs/{name}_nested_20261119/final/best.pt`.', '',
                      '```yaml', (out/'final/config.yaml').read_text(encoding='utf-8').rstrip(), '```', '']
        if (out/'verification.json').exists():
            lines += [f'- {v}' for v in read(out/'verification.json').values()]
        lines += ['']
    target = ROOT/'docs/TOI_UU_TRANSFORMER_TCN.md'
    target.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(target)


if __name__=='__main__':
    main()
