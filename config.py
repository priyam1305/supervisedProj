"""
config.py
---------
Central configuration for MediScan AI: paths, dataset registry and the
clinical meaning (display name, severity, headline) of every class.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
MODEL_DIR = ARTIFACTS / "models"
METRIC_DIR = ARTIFACTS / "metrics"
CACHE_DIR = ARTIFACTS / "cache"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PROJECT_NAME = "MediScan AI"
PROJECT_SUBTITLE = "Image-Matching Disease Prediction using Deep Features and Supervised Learning"

# severity -> (foreground colour, background colour)
SEVERITY = {
    "ok": ("#15803d", "#dcfce7"),
    "warn": ("#b45309", "#fef3c7"),
    "alert": ("#b91c1c", "#fee2e2"),
}


def _c(display, severity, headline, note):
    return dict(display=display, severity=severity, headline=headline, note=note)


DATASETS = {
    "chest_xray": dict(
        title="Chest X-ray", icon="🫁", condition="Pneumonia screening",
        folder="chest_xray", zip="chest_xray_small.zip", layout="flat",
        normal_class="NORMAL", positive_class="PNEUMONIA",
        blurb="Frontal chest radiographs - Normal vs Pneumonia.",
        classes={
            "NORMAL": _c("Normal", "ok", "No pneumonia detected",
                         "Lung fields appear clear."),
            "PNEUMONIA": _c("Pneumonia", "alert", "Pneumonia detected",
                            "Opacity pattern consistent with pneumonia."),
        },
    ),
    "brain_mri": dict(
        title="Brain MRI", icon="🧠", condition="Brain tumour classification",
        folder="brain_mri", zip="brain_mri_small.zip", layout="split",
        normal_class="notumor", positive_class=None,
        blurb="Axial MRI - Glioma, Meningioma, Pituitary tumour or No tumour.",
        classes={
            "glioma": _c("Glioma", "alert", "Glioma pattern detected", "Intra-axial tumour pattern."),
            "meningioma": _c("Meningioma", "alert", "Meningioma pattern detected", "Extra-axial mass pattern."),
            "notumor": _c("No tumour", "ok", "No tumour detected", "No focal mass pattern found."),
            "pituitary": _c("Pituitary tumour", "alert", "Pituitary tumour pattern detected", "Sellar / suprasellar mass pattern."),
        },
    ),
    "ct_scan": dict(
        title="Head CT", icon="🩻", condition="Intracranial haemorrhage",
        folder="ct_scan", zip="ct_scan_small.zip", layout="split",
        normal_class="CT Normal", positive_class="CT Hemorrhage",
        blurb="Non-contrast head CT - Haemorrhage vs Normal.",
        classes={
            "CT Hemorrhage": _c("Haemorrhage", "alert", "Haemorrhage detected", "Hyper-dense bleed pattern."),
            "CT Normal": _c("Normal", "ok", "No haemorrhage detected", "No hyper-dense collection found."),
        },
    ),
    "thyroid_ultrasound": dict(
        title="Thyroid Ultrasound", icon="🦋", condition="TI-RADS risk grading",
        folder="thyroid_ultrasound", zip="thyroid_ultrasound_small.zip", layout="split",
        normal_class=None, positive_class=None,
        blurb="Thyroid nodule ultrasound graded TI-RADS 2 to 5.",
        classes={
            "TI-RADS_2": _c("TI-RADS 2", "ok", "TI-RADS 2 - Benign", "Benign nodule pattern."),
            "TI-RADS_3": _c("TI-RADS 3", "ok", "TI-RADS 3 - Probably benign", "Probably benign; routine follow-up."),
            "TI-RADS_4a": _c("TI-RADS 4a", "warn", "TI-RADS 4a - Low suspicion", "Low suspicion of malignancy."),
            "TI-RADS_4b": _c("TI-RADS 4b", "warn", "TI-RADS 4b - Moderate suspicion", "Moderate suspicion of malignancy."),
            "TI-RADS_4c": _c("TI-RADS 4c", "alert", "TI-RADS 4c - High suspicion", "High suspicion of malignancy."),
            "TI-RADS_5": _c("TI-RADS 5", "alert", "TI-RADS 5 - Highly suspicious", "Highly suspicious for malignancy."),
        },
    ),
}


def class_info(ds_key: str, cls: str) -> dict:
    return DATASETS[ds_key]["classes"].get(cls, _c(cls, "warn", cls, ""))
