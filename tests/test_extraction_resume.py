"""Resume extraction only when a complete pose archive exists."""
import numpy as np

from falldet.extract_poses import valid_pose_file


def test_resume_rejects_truncated_npz(tmp_path):
    path = tmp_path / "clip.npz"
    assert not valid_pose_file(path)
    np.savez_compressed(path, keypoints=np.zeros((5, 17, 3), np.float32),
                        fps=30.0, size=[320, 240], group="fall-01", source="a.mp4")
    assert valid_pose_file(path)
    path.write_bytes(path.read_bytes()[:-20])
    assert not valid_pose_file(path)


def test_resume_rejects_incomplete_metadata(tmp_path):
    path = tmp_path / "clip.npz"
    np.savez(path, keypoints=np.zeros((5, 17, 3), np.float32))
    assert not valid_pose_file(path)
