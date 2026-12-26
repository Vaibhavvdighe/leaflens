"""Model preprocessing, output validation and honest ranking of predictions."""
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageOps


def read_config(path: Path):
    config = json.loads(path.read_text(encoding="utf-8"))
    labels = config["class_labels"]
    if not isinstance(labels, list) or len(labels) < 2 or any(not isinstance(x, str) or not x.strip() for x in labels) or len(set(labels)) != len(labels):
        raise ValueError("Supply the actual ordered, unique training class labels.")
    if not all(isinstance(config[key], int) and 16 <= config[key] <= 2048 for key in ("image_width", "image_height")):
        raise ValueError("Set the trained image width and height.")
    if config["preprocessing"] not in {"raw_0_255", "unit_0_1", "signed_minus1_1"}:
        raise ValueError("Select the preprocessing used when training this model.")
    if config["resize_method"] not in {"nearest", "bilinear"}:
        raise ValueError("Select the resizing method used for inference.")
    if config["output_type"] not in {"probabilities", "logits"}:
        raise ValueError("Specify whether the model outputs probabilities or logits.")
    return config


def split_label(label):
    for separator in (" — ", " - "):
        if separator in label:
            return tuple(label.split(separator, 1))
    return label, ""


def preprocess(image, config):
    # Match the original team's deployed inference implementation: RGB, 128x128,
    # raw 0–255 intensities, and nearest-neighbor resize (Keras load_img default).
    image = ImageOps.exif_transpose(image).convert("RGB")
    resize = Image.Resampling.NEAREST if config["resize_method"] == "nearest" else Image.Resampling.BILINEAR
    image = image.resize((config["image_width"], config["image_height"]), resize)
    pixels = np.asarray(image, dtype=np.float32)
    if config["preprocessing"] == "unit_0_1":
        pixels = pixels / 255.0
    elif config["preprocessing"] == "signed_minus1_1":
        pixels = pixels / 127.5 - 1.0
    return pixels


def predict_scores(model, image, config):
    output = np.asarray(model.predict(preprocess(image, config)[None, ...], verbose=0), dtype=np.float64)
    labels = config["class_labels"]
    if output.shape != (1, len(labels)) or not np.isfinite(output).all():
        raise ValueError("Model output does not match the supplied class metadata.")
    scores = output[0]
    if config["output_type"] == "logits":
        exps = np.exp(scores - scores.max())
        scores = exps / exps.sum()
    elif np.any(scores < 0) or np.any(scores > 1) or not np.isclose(scores.sum(), 1, atol=0.02):
        raise ValueError("The output does not look like the configured probabilities.")
    return scores.tolist()


def rank_scores(labels, scores, crop_hint=None):
    """Crop selection never changes the classifier output or normalizes scores."""
    if len(labels) != len(scores) or len(labels) < 2:
        raise ValueError("Invalid score vector")
    ranked = sorted(
        [{"label": label, "crop": split_label(label)[0], "condition": split_label(label)[1], "score": float(score)} for label, score in zip(labels, scores)],
        key=lambda item: item["score"], reverse=True,
    )
    top, runner_up = ranked[:2]
    crop_matches = [item for item in ranked if item["crop"] == crop_hint] if crop_hint else []
    mismatch = bool(crop_hint and top["crop"] != crop_hint)
    # These rules flag cases for human review, not a calibrated rejection model.
    low_or_close = top["score"] < .60 or top["score"] - runner_up["score"] < .15
    return {"top": top, "ranked": ranked, "crop_matches": crop_matches, "selected_top": crop_matches[0] if crop_matches else None, "mismatch": mismatch, "low_or_close": low_or_close}
