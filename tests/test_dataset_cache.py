"""The optional preprocessing cache must preserve values and augmentation RNG."""
import numpy as np
import pytest

from falldet.config import load_config
from falldet.dataset import PoseSequenceDataset, Sample


@pytest.mark.parametrize("joints,use_conf", [("body15", False), ("coco17", True)])
@pytest.mark.parametrize("interpolate", [False, True])
@pytest.mark.parametrize("noise", [None, 0.005])
def test_cache_matches_uncached_sequences(tmp_path, joints, use_conf, interpolate, noise):
    pre = load_config("configs/default.yaml")["preprocess"]
    pre.update(joints=joints, use_conf=use_conf, interpolate=interpolate,
               extra=["hip_y", "hip_vy", "neck_vy", "aspect", "torso"])
    rng = np.random.default_rng(3)
    samples = []
    for i, n in enumerate([0, 1, 12]):
        k = rng.uniform(20, 200, (n, 17, 3)).astype(np.float32)
        k[..., 2] = 0.9
        k[3:5, 5] = 0
        p = tmp_path / f"clip{i}.npz"
        np.savez(p, keypoints=k, size=[320, 240])
        samples.append(Sample(str(p), i % 2, str(i)))
    aug = None if noise is None else dict(noise_std=noise, crop_min=1.0, flip_prob=0.0)
    a = PoseSequenceDataset(samples, pre, aug, seed=9)
    b = PoseSequenceDataset(samples, pre, aug, seed=9, cache_preprocess=True)
    for i in [2, 0, 1, 2, 0, 2]:
        xa, ya = a[i]
        xb, yb = b[i]
        np.testing.assert_array_equal(xa.numpy(), xb.numpy())
        assert ya == yb
    if aug is None:
        x, _ = b[2]
        x.zero_()
        np.testing.assert_array_equal(a[2][0].numpy(), b[2][0].numpy())


@pytest.mark.parametrize("aug", [{"crop_min": 0.8}, {"flip_prob": 0.5}])
def test_cache_rejects_unsupported_random_transforms(aug):
    with pytest.raises(ValueError, match="noise augmentation only"):
        PoseSequenceDataset([], {}, augment=aug, cache_preprocess=True)
