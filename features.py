"""
features.py
-----------
Turns an image into a numeric feature vector (the "fingerprint") that the
supervised-learning models consume.

* ResNetExtractor  - ImageNet-pre-trained ResNet50, final layer removed
                     -> 2048-dim deep feature vector (default, needs PyTorch).
* ClassicExtractor - lightweight HOG + intensity features (no PyTorch needed);
                     automatic fallback so the project still runs anywhere.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

_CACHE: dict = {}


class ResNetExtractor:
    name = "resnet50"

    def __init__(self, device: str | None = None):
        import torch
        import torch.nn as nn
        import torchvision.models as models
        import torchvision.transforms as T

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.model = nn.Sequential(*list(base.children())[:-1]).to(self.device).eval()
        # Resize the WHOLE scan (no centre-crop) so no anatomy is cut off.
        self.pre = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract_batch(self, images, batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            x = self.torch.stack([self.pre(im.convert("RGB")) for im in images[i:i + batch_size]])
            with self.torch.no_grad():
                f = self.model(x.to(self.device)).flatten(1).cpu().numpy()
            out.append(f)
        return np.vstack(out).astype(np.float32)


class ClassicExtractor:
    name = "classic"

    def __init__(self):
        import cv2
        self.cv2 = cv2

    @staticmethod
    def _hog(g: np.ndarray, cell: int = 8, bins: int = 9) -> np.ndarray:
        """Pure-NumPy histogram of oriented gradients on a 64x64 image."""
        gy, gx = np.gradient(g.astype(np.float32))
        mag = np.hypot(gx, gy)
        ang = (np.arctan2(gy, gx) % np.pi) / np.pi * bins
        b = np.minimum(ang.astype(int), bins - 1)
        n = g.shape[0] // cell
        out = np.zeros((n, n, bins), np.float32)
        for i in range(n):
            for j in range(n):
                sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
                out[i, j] = np.bincount(b[sl].ravel(), weights=mag[sl].ravel(), minlength=bins)
        out /= np.linalg.norm(out, axis=2, keepdims=True) + 1e-6
        return out.ravel()

    def _one(self, im: Image.Image) -> np.ndarray:
        cv2 = self.cv2
        g = np.asarray(im.convert("L"), dtype=np.uint8)
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.resize(g, (128, 128)))
        tiny = cv2.resize(g, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
        hist = np.histogram(g, bins=32, range=(0, 256))[0].astype(np.float32)
        hist /= hist.sum() + 1e-9
        return np.concatenate([tiny, hist * 4, self._hog(cv2.resize(g, (64, 64)))])

    def extract_batch(self, images, batch_size: int = 16) -> np.ndarray:
        return np.vstack([self._one(im) for im in images]).astype(np.float32)


def get_extractor(backend: str = "auto"):
    """backend: 'resnet50' | 'classic' | 'auto' (ResNet50 if PyTorch is installed)."""
    if backend == "auto":
        try:
            import torch  # noqa: F401
            import torchvision  # noqa: F401
            backend = "resnet50"
        except ImportError:
            backend = "classic"
    if backend not in _CACHE:
        _CACHE[backend] = ResNetExtractor() if backend == "resnet50" else ClassicExtractor()
    return _CACHE[backend]
