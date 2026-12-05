"""Local paired video and exact per-observation telemetry for debugging."""
import atexit
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import cv2
import numpy as np

MARKERS = {'0':'other', '1':'turn_sideways', '2':'sit_sideways', '3':'pick_up_object',
           '4':'approach_camera', '5':'fall_attempt', '6':'leave_and_return'}


def json_safe(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class DiagnosticRecorder:
    def __init__(self, directory, metadata, fps=10.0):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if (self.directory/'session.json').exists():
            raise FileExistsError('Choose a new diagnostic directory; never overwrite a recording')
        self.fps = fps
        self.metadata = dict(metadata, created_at=datetime.now(timezone.utc).isoformat(),
                             status='starting', video_fps=fps, markers=MARKERS,
                             video_scope='frames observed by inference; held frames fill capture-time gaps; no audio')
        self.stream = (self.directory/'frames.jsonl').open('w',encoding='utf-8')
        self.writers = None
        self.origin = None
        self.last_video_index = -1
        self.last_pair = None
        self.observations = 0
        self.current_marker = 'other'
        self.closed = False
        self._save_metadata()
        atexit.register(self.close)

    @property
    def stop_requested(self):
        return (self.directory/'STOP').exists()

    def _save_metadata(self):
        temporary = self.directory/'session.json.tmp'
        temporary.write_text(json.dumps(self.metadata,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        temporary.replace(self.directory/'session.json')

    def _line(self, data):
        self.stream.write(json.dumps(json_safe(data),ensure_ascii=False,allow_nan=False)+'\n')
        self.stream.flush()

    def marker(self, key, elapsed):
        if key in MARKERS:
            self.current_marker = MARKERS[key]
            self._line({'type':'marker','elapsed_seconds':elapsed,'marker':self.current_marker})

    def write(self, raw, annotated, capture_seconds, data):
        if self.closed:
            raise RuntimeError('Recorder already closed')
        if self.writers is None:
            h,w = raw.shape[:2]
            self.writers = [cv2.VideoWriter(str(self.directory/name),cv2.VideoWriter_fourcc(*'mp4v'),
                                            self.fps,(w,h)) for name in ['raw.mp4','annotated.mp4']]
            if not all(w.isOpened() for w in self.writers):
                raise IOError('Cannot open diagnostic video writers')
            self.origin = capture_seconds
            self.metadata.update(status='recording',width=w,height=h,first_capture_seconds=capture_seconds)
            self._save_metadata()
        target = max(self.last_video_index, int(round((capture_seconds-self.origin)*self.fps)))
        while self.last_video_index + 1 < target:
            for writer, frame in zip(self.writers,self.last_pair):
                writer.write(frame)
            self.last_video_index += 1
        written = target > self.last_video_index
        if written:
            for writer, frame in zip(self.writers,[raw,annotated]):
                writer.write(frame)
            self.last_video_index = target
        self.last_pair = (raw.copy(),annotated.copy())
        self._line(dict(data,type='frame',observation_index=self.observations,capture_seconds=capture_seconds,
                        video_time_seconds=capture_seconds-self.origin,
                        video_frame_index=target if written else None,marker=self.current_marker))
        self.observations += 1

    def close(self, completed=False):
        if self.closed:
            return
        self.closed = True
        if self.writers:
            for writer in self.writers:
                writer.release()
        self.stream.close()
        self.metadata.update(status='completed' if completed else 'interrupted',
                             observations=self.observations,video_frames=self.last_video_index+1,
                             video_duration_seconds=(self.last_video_index+1)/self.fps)
        self._save_metadata()
