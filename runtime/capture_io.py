"""Read a robot capture (the deployed trace recorder's format) from a directory or a .zip:
trace/feedback.jsonl (MCU 100 Hz), trace/control.jsonl (50 Hz), trace/capture.json (events, context); a single
trace.json with 'feedback' / 'control' lists is accepted too."""
import io, json, zipfile
from pathlib import Path


def _lines(blob):
    return [json.loads(l) for l in blob.decode().splitlines() if l.strip()]


def load_capture(path):
    p = Path(path)
    files = {}
    if p.is_file() and p.suffix == '.json':  # a single trace.json-style file (any name)
        d = json.loads(p.read_bytes())
        return d['feedback'], d['control'], {k: v for k, v in d.items() if k not in ('feedback', 'control')}
    if p.is_file() and p.suffix == '.zip':
        z = zipfile.ZipFile(p)
        for n in z.namelist():
            files[n.split('/', 1)[-1] if n.count('/') > 1 else n] = z.read(n)
        get = lambda name: next((v for k, v in files.items() if k.endswith(name)), None)  # noqa: E731
    else:
        root = p if p.is_dir() else p.parent
        def get(name):
            for q in (root / name, root / 'trace' / Path(name).name, root / Path(name).name):
                if q.is_file():
                    return q.read_bytes()
            return None
    fb, ct, cap = get('trace/feedback.jsonl'), get('trace/control.jsonl'), get('trace/capture.json')
    if fb is not None and ct is not None:
        return _lines(fb), _lines(ct), (json.loads(cap) if cap else {})
    tj = get('trace.json')
    if tj is None:
        raise FileNotFoundError(f'{path}: no trace/feedback.jsonl + control.jsonl or trace.json')
    d = json.loads(tj)
    return d['feedback'], d['control'], {k: v for k, v in d.items() if k not in ('feedback', 'control')}
