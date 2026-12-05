"""Verify a saved baseline; --restore switches the webcam back to that state."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(root, relative):
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f'Path outside expected directory: {relative}')
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--snapshot', type=Path)
    ap.add_argument('--restore', action='store_true', help='restore saved entrypoints/docs and baseline bundle; camera stays closed')
    args = ap.parse_args()
    pointer = json.loads((ROOT/'backups/LATEST_WEBCAM_BASELINE.json').read_text(encoding='utf-8'))
    snapshot = args.snapshot.resolve() if args.snapshot else inside(ROOT, pointer['snapshot'])
    manifest_path = snapshot/'manifest.json'
    if not args.snapshot and sha(manifest_path) != pointer['manifest_sha256']:
        raise ValueError('Saved snapshot manifest changed')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for relative, expected in manifest['files'].items():
        if sha(inside(snapshot/'files', relative)) != expected:
            raise ValueError(f'Snapshot file changed: {relative}')
    print(f'PASS snapshot {manifest["id"]}: {len(manifest["files"])} files intact')
    targets = list(dict.fromkeys(manifest['restore_paths'] + [p for p in manifest['files']
                        if p.startswith(manifest['baseline_bundle']+'/')]))
    if not args.restore:
        print(f'No files changed. --restore will recover {len(targets)} saved files; candidate remains archived.')
        return
    # All sources and target paths are validated before writing the first file.
    pairs = [(inside(snapshot/'files', p), inside(ROOT, p), p) for p in targets]
    for source, target, relative in pairs:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha(target) != manifest['files'][relative]:
            raise RuntimeError(f'Restore verification failed: {relative}')
    (snapshot/'restore_status.json').write_text(json.dumps({'restored':True,'files':targets},indent=2)+'\n',encoding='utf-8')
    print(f'RESTORED {manifest["id"]}; original BODY15 runtime, 3.3 seconds, threshold 0.5. Camera not opened.')


if __name__ == '__main__':
    main()
