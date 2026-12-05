"""A corrupt backup must never partially restore an active configuration."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

path = Path(__file__).resolve().parents[1]/'scripts/restore_webcam_baseline.py'
spec = importlib.util.spec_from_file_location('snapshot_restore_under_test', path)
restore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restore)


def make_backup(root):
    snapshot = root/'backups/test_snapshot'
    files = {'run_webcam.cmd':'original launcher','webcam_ready/base/settings.json':'original settings'}
    hashes = {}
    for rel, text in files.items():
        saved = snapshot/'files'/rel
        saved.parent.mkdir(parents=True,exist_ok=True)
        saved.write_text(text,encoding='utf-8')
        hashes[rel] = hashlib.sha256(saved.read_bytes()).hexdigest()
        live = root/rel
        live.parent.mkdir(parents=True,exist_ok=True)
        live.write_text('candidate',encoding='utf-8')
    manifest = {'id':'test_snapshot','files':hashes,'baseline_bundle':'webcam_ready/base','restore_paths':['run_webcam.cmd']}
    (snapshot/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    pointer = {'snapshot':'backups/test_snapshot','manifest_sha256':hashlib.sha256((snapshot/'manifest.json').read_bytes()).hexdigest()}
    (root/'backups/LATEST_WEBCAM_BASELINE.json').write_text(json.dumps(pointer),encoding='utf-8')
    return snapshot, files


def test_restore_exact_bytes_and_keep_candidate_archived(tmp_path, monkeypatch):
    snapshot, files = make_backup(tmp_path)
    archived = tmp_path/'webcam_ready/candidate/settings.json'
    archived.parent.mkdir(parents=True); archived.write_text('trial',encoding='utf-8')
    monkeypatch.setattr(restore,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['restore','--restore'])
    restore.main()
    for rel,text in files.items():
        assert (tmp_path/rel).read_text(encoding='utf-8') == text
    assert archived.read_text(encoding='utf-8') == 'trial'


def test_corrupt_snapshot_refuses_before_first_write(tmp_path, monkeypatch):
    snapshot, _ = make_backup(tmp_path)
    (snapshot/'files/webcam_ready/base/settings.json').write_text('corrupted',encoding='utf-8')
    monkeypatch.setattr(restore,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['restore','--restore'])
    with pytest.raises(ValueError,match='Snapshot file changed'):
        restore.main()
    assert (tmp_path/'run_webcam.cmd').read_text(encoding='utf-8') == 'candidate'


def test_default_is_verify_only_and_paths_cannot_escape(tmp_path, monkeypatch):
    make_backup(tmp_path)
    monkeypatch.setattr(restore,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['restore'])
    restore.main()
    assert (tmp_path/'run_webcam.cmd').read_text(encoding='utf-8') == 'candidate'
    with pytest.raises(ValueError,match='outside expected'):
        restore.inside(tmp_path,'../outside')
