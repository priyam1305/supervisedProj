"""
image_match.py
--------------
Inference engine of MediScan AI.

    Scan -> ResNet50 features -> [Scaler -> PCA -> best supervised classifier]
         -> disease probabilities                (diagnosis)
    Scan A  vs  Scan B -> cosine similarity     (image matching)
    Scan -> nearest reference cases             (case-based retrieval)
    Scan -> occlusion heat-map                  (explainability, LIME-style)
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from config import DATA_ROOT, DATASETS, METRIC_DIR, MODEL_DIR, class_info
from features import get_extractor


def is_trained(key: str) -> bool:
    return (MODEL_DIR / f"{key}.joblib").is_file()


def load_metrics(key: str) -> dict | None:
    p = METRIC_DIR / f"{key}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def similarity_label(pct: float) -> str:
    return "Strong match" if pct >= 75 else "Partial match" if pct >= 45 else "Weak match"


class DiagnosticEngine:
    def __init__(self, key: str):
        self.key = key
        self.spec = DATASETS[key]
        b = joblib.load(MODEL_DIR / f"{key}.joblib")
        self.pipeline = b["pipeline"]
        self.classes = b["classes"]
        self.backend = b["backend"]
        self.model_name = b["model_name"]
        self.lib_feats = b["lib_feats"]
        self.lib_labels = b["lib_labels"]
        self.lib_paths = b["lib_paths"]
        self.lib_split = b["lib_split"]
        self.lib_coords = b["lib_coords"]
        self.viz = b["viz"]
        self.ood_threshold = b["ood_threshold"]
        self.extractor = get_extractor(self.backend)
        self._lib_norm = self.lib_feats / (np.linalg.norm(self.lib_feats, axis=1, keepdims=True) + 1e-12)

    # ------------------------------------------------------------ helpers
    def latent(self, feats: np.ndarray) -> np.ndarray:
        """Features in the learned (scaled + PCA) space the classifier sees."""
        return self.pipeline[:-1].transform(feats)

    def sample_paths(self, cls: str, split: str = "test") -> list[Path]:
        idx = self.classes.index(cls)
        sel = [i for i in range(len(self.lib_paths))
               if self.lib_labels[i] == idx and (split is None or self.lib_split[i] == split)]
        if not sel:
            sel = [i for i in range(len(self.lib_paths)) if self.lib_labels[i] == idx]
        return [self.resolve(self.lib_paths[i]) for i in sel]

    @staticmethod
    def resolve(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else DATA_ROOT / q

    # ------------------------------------------------------------ analyse
    def analyse(self, image: Image.Image, threshold: float = 0.5, k: int = 3) -> dict:
        feat = self.extractor.extract_batch([image])
        probs = self.pipeline.predict_proba(feat)[0]
        pos = self.spec.get("positive_class")
        if len(self.classes) == 2 and pos in self.classes:
            pi = self.classes.index(pos)
            idx = pi if probs[pi] >= threshold else 1 - pi
        else:
            idx = int(probs.argmax())
        cls = self.classes[idx]
        info = class_info(self.key, cls)

        fn = feat[0] / (np.linalg.norm(feat[0]) + 1e-12)
        sims = self._lib_norm @ fn
        order = np.argsort(-sims)
        top = [i for i in order if sims[i] < 0.99999][:k]  # skip the identical library image itself
        neighbours = [dict(path=self.lib_paths[i], similarity=float(sims[i]),
                           label=self.classes[self.lib_labels[i]],
                           display=class_info(self.key, self.classes[self.lib_labels[i]])["display"])
                      for i in top]
        z = self.latent(feat)
        return dict(
            feat=feat[0], latent=z[0], probs={c: float(p) for c, p in zip(self.classes, probs)},
            label=cls, index=idx, confidence=float(probs[idx]), display=info["display"],
            headline=info["headline"], note=info["note"], severity=info["severity"],
            neighbours=neighbours, coords=self.viz.transform(feat)[0],
            out_of_distribution=bool(sims.max() < self.ood_threshold), match_strength=float(sims.max()),
        )

    def compare(self, img_a: Image.Image, img_b: Image.Image, threshold: float = 0.5) -> dict:
        a, b = self.analyse(img_a, threshold), self.analyse(img_b, threshold)
        fa, fb = a["feat"], b["feat"]
        raw_cos = float(fa @ fb / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))
        za, zb = a["latent"], b["latent"]
        lat_cos = float(za @ zb / (np.linalg.norm(za) * np.linalg.norm(zb) + 1e-12))
        pct = round((np.clip(lat_cos, -1, 1) + 1) / 2 * 100, 1)
        same = a["label"] == b["label"]
        if same:
            msg = f"Both scans are classified as {a['display']}."
            msg += " Imaging patterns closely agree." if pct >= 75 else " Overall appearance differs despite the same class."
        else:
            msg = f"Findings differ: Scan A is {a['display']} while Scan B is {b['display']}."
        return dict(a=a, b=b, similarity=pct, raw_cosine=round(raw_cos, 4), latent_cosine=round(lat_cos, 4),
                    concordant=same, strength=similarity_label(pct), summary=msg)

    # ----------------------------------------------------- explainability
    def explain(self, image: Image.Image, analysis: dict, grid: int = 6, max_side: int = 512) -> Image.Image:
        """
        Model-agnostic occlusion map (same idea as LIME): hide one patch at a
        time and measure how much the predicted-class probability drops.
        Bright regions = areas the model relied on.
        """
        import cv2
        im = image.convert("RGB")
        s = max_side / max(im.size)
        if s < 1:
            im = im.resize((int(im.width * s), int(im.height * s)))
        w, h = im.size
        fill = tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0))
        base = analysis["probs"][analysis["label"]]
        patches, cells = [], []
        for i in range(grid):
            for j in range(grid):
                p = im.copy()
                p.paste(fill, (j * w // grid, i * h // grid, (j + 1) * w // grid, (i + 1) * h // grid))
                patches.append(p)
                cells.append((i, j))
        probs = self.pipeline.predict_proba(self.extractor.extract_batch(patches))[:, self.classes.index(analysis["label"])]
        drop = np.zeros((grid, grid), np.float32)
        for (i, j), pr in zip(cells, probs):
            drop[i, j] = base - pr
        drop = np.clip(drop, 0, None)
        if drop.max() > 0:
            drop /= drop.max()
        heat = cv2.resize(drop, (w, h), interpolation=cv2.INTER_CUBIC)
        heat = cv2.GaussianBlur(np.clip(heat, 0, 1), (0, 0), max(w, h) / (grid * 3))
        heat = (255 * heat / (heat.max() + 1e-9)).astype(np.uint8)
        color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)[:, :, ::-1]
        alpha = (heat.astype(np.float32) / 255.0 * 0.65)[..., None]
        out = np.asarray(im).astype(np.float32) * (1 - alpha) + color.astype(np.float32) * alpha
        return Image.fromarray(out.astype(np.uint8))
