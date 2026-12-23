"""Download a pinned English NLI model into the project model directory."""
import hashlib
import json
import urllib.request
from pathlib import Path

REVISION = '80dd65bdcda723aee9ed855dc1c3082d8b3e6842'
BASE = f'https://huggingface.co/cross-encoder/nli-deberta-v3-small/resolve/{REVISION}/'
ROOT = Path(__file__).resolve().parents[1] / 'models' / 'nli_deberta_v3_small'
FILES = ('config.json', 'tokenizer.json', 'onnx/model_quint8_avx2.onnx')


def main():
    manifest = {'model': 'cross-encoder/nli-deberta-v3-small', 'revision': REVISION, 'files': {}}
    for name in FILES:
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + '.partial')
        print(f'Downloading {name}', flush=True)
        with urllib.request.urlopen(BASE + name, timeout=120) as response, temp.open('wb') as out:
            total = int(response.headers.get('Content-Length', 0)); count = 0; last = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk); count += len(chunk)
                if count - last >= 20 * 1024 * 1024:
                    print(f'  {count / 1024**2:.0f} MiB' + (f' / {total / 1024**2:.0f} MiB' if total else ''), flush=True); last = count
        if total and count != total:
            raise RuntimeError(f'Incomplete download: {name} ({count}/{total})')
        digest = hashlib.sha256(temp.read_bytes()).hexdigest()
        temp.replace(path)
        manifest['files'][name] = {'sha256': digest, 'bytes': count}
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print('Model download complete', flush=True)


if __name__ == '__main__':
    main()
