"""Training-time Gaussian noise that mirrors the evaluation pipeline.

Order: native-resolution noise -> rint/clip to 0-255 -> JPEG quality 95 -> bilinear resize.
Importing this module patches BaseDataset.load_image. Only datasets with augment=True
(the training set) are affected; validation is unchanged.
"""

import cv2
import numpy as np
from ultralytics.data.base import BaseDataset
from ultralytics.utils.patches import imread

NOISE_P = 0.5
SIGMA_RANGE = (0.0, 25.0)
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 95]
_orig_load_image = BaseDataset.load_image


def _noisy_load_image(self, i, rect_mode=True):
    im, hw0, hw = _orig_load_image(self, i, rect_mode)  # buffer keeps the clean image; mosaic logic unchanged
    if not self.augment or np.random.rand() >= NOISE_P:
        return im, hw0, hw
    src = imread(self.im_files[i], flags=self.cv2_flag)  # re-read at native resolution
    if src is None:
        raise FileNotFoundError(self.im_files[i])
    sigma = np.random.uniform(*SIGMA_RANGE)
    noisy = src.astype(np.float32) + np.random.normal(0.0, sigma, src.shape).astype(np.float32)
    noisy = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    noisy = cv2.imdecode(cv2.imencode(".jpg", noisy, JPEG)[1], self.cv2_flag)
    noisy = cv2.resize(noisy, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
    if noisy.ndim == 2:
        noisy = noisy[..., None]
    return noisy, hw0, hw


BaseDataset.load_image = _noisy_load_image
