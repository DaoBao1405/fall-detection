import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

source = Path(__file__).resolve().parents[1]/'webcam_ready/20261202_improved/runtime/falldet/diagnostics.py'
spec = importlib.util.spec_from_file_location('recording_under_test', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_numpy_track_change_does_not_interrupt_recording(tmp_path):
    recorder = module.DiagnosticRecorder(tmp_path/'session', {'test':True})
    image = np.zeros((48,64,3),np.uint8)
    try:
        recorder.write(image,image,0,{'track_changed':np.bool_(True),
                        'observation':{'reset_window':np.bool_(True)},
                        'pose':np.array([1.0,np.nan])})
        recorder.write(image,image,.4,{'track_changed':np.bool_(False)})
        recorder.marker('2',.4)
    finally:
        recorder.close(completed=True)
    rows=[json.loads(line) for line in (recorder.directory/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
    assert rows[0]['track_changed'] is True and rows[0]['observation']['reset_window'] is True
    assert rows[0]['pose'] == [1.0,None] and rows[-1]['marker']=='sit_sideways'
    meta=json.loads((recorder.directory/'session.json').read_text(encoding='utf-8'))
    assert meta['status']=='completed' and meta['video_frames']==5
    for name in ['raw.mp4','annotated.mp4']:
        cap=cv2.VideoCapture(str(recorder.directory/name))
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==5
        cap.release()
    with pytest.raises(FileExistsError):
        module.DiagnosticRecorder(recorder.directory, {})
