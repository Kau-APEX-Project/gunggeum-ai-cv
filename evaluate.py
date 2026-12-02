from pathlib import Path
import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
import numpy as np
import onnxruntime as ort
from PIL import Image
import PIL


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    names = ['fp32', 'weightfp16', 'fp16', 'weightint8', 'int8']
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=names)
    parser.add_argument('--reconverted', action='store_true')
    parser.add_argument('--dataset', choices=['all', 'field', 'combined'], default='all',
                        help='all: 718 images; field: 150; combined: 568')
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    out = base / 'results'
    model_dir = base / ('converted_models' if args.reconverted else 'models')
    if args.reconverted:
        out = out / 'reconverted'
    if args.dataset != 'all':
        out = out / args.dataset
    if args.model:
        out = out / args.model
    out.mkdir(parents=True, exist_ok=True)
    classes = json.loads((base / 'classes.json').read_text(encoding='utf-8'))
    with (base / 'data/labels.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 718 and len(classes) == 60
    field_rows = [r for r in rows if Path(r['file']).name.startswith('field_')]
    combined_rows = [r for r in rows if not Path(r['file']).name.startswith('field_')]
    assert len(field_rows) == 150 and len(combined_rows) == 568, 'Unexpected dataset composition'
    if args.dataset == 'field':
        rows = field_rows
    elif args.dataset == 'combined':
        rows = combined_rows
    print(f'Dataset: {args.dataset}; images: {len(rows)}', flush=True)
    tensors = []
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    for row in rows:
        p = base / 'data' / row['file']
        assert sha(p) == row['sha256'], f'Image hash mismatch: {p.name}'
        assert 0 <= int(row['label']) < 60
        with Image.open(p) as im:
            assert im.size == (320, 320), f'Unexpected size: {p.name}'
            a = np.asarray(im.convert('RGB'), dtype=np.float32) / 255
        tensors.append(np.ascontiguousarray(((a-mean)/std).transpose(2,0,1)[None]))
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.inter_op_num_threads = 1
    summaries = []
    info = dict(utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(), platform=platform.platform(), numpy=np.__version__, pillow=PIL.__version__, onnxruntime=ort.__version__, provider='CPUExecutionProvider', labels_sha256=sha(base/'data/labels.csv'), classes_sha256=sha(base/'classes.json'), models={})
    info['dataset'] = args.dataset
    info['n'] = len(rows)
    for name in ([args.model] if args.model else names):
        path = model_dir / f'exp_field_002_{name}.onnx'
        sess = ort.InferenceSession(str(path), sess_options=opt, providers=['CPUExecutionProvider'])
        preds = []
        counts = [0,0,0]
        for i,(row,x) in enumerate(zip(rows,tensors),1):
            y = sess.run(None, {sess.get_inputs()[0].name:x})[0]
            assert y.shape == (1,60) and np.isfinite(y).all()
            y = y[0]
            order = np.argsort(-y,kind='stable')[:3]
            p = np.exp(y-y.max());p = p/p.sum()
            label = int(row['label'])
            pred = dict(file=row['file'], label=label, name_ko=row['name_ko'])
            for k in range(3):
                pred[f'top{k+1}_label'] = int(order[k])
                pred[f'top{k+1}_name'] = classes[int(order[k])]['name_ko']
                pred[f'top{k+1}_softmax'] = float(p[order[k]])
                hit = int(label in order[:k+1])
                pred[f'correct_top{k+1}'] = hit
                counts[k] += hit
            preds.append(pred)
            if i % 100 == 0:
                print(f'{name}: {i}/{len(rows)}', flush=True)
        summary = dict(model=path.stem,n=len(rows))
        for k,c in enumerate(counts,1):
            summary[f'top{k}_correct'] = c
            summary[f'top{k}_percent'] = round(c/len(rows)*100,8)
        summaries.append(summary)
        write_csv(out/f'predictions_{name}.csv',preds)
        info['models'][name] = dict(sha256=sha(path),bytes=path.stat().st_size)
        print(summary,flush=True)
        del sess
    write_csv(out/'summary.csv',summaries)
    (out/'run_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
