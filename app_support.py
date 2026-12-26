"""Local input validation, sample integrity, and plain-text report export."""
from pathlib import Path
import hashlib
import io
import json
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000


def decode_image(raw):
    if not raw:
        raise ValueError("The selected file is empty.")
    if len(raw) > MAX_BYTES:
        raise ValueError("Select a file smaller than 10 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ValueError("Choose a JPG or PNG image.")
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Choose an image smaller than 25 megapixels.")
            if getattr(source, "is_animated", False):
                raise ValueError("Choose a single still image.")
            source.load()
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("This file is not a readable JPG or PNG image.") from exc


def load_samples(folder: Path):
    """Return only intact, local, attributed sample files."""
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    samples = []
    for record in manifest:
        try:
            file = folder / record["file"]
            if file.resolve().parent != folder.resolve():
                continue
            raw = file.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                continue
            decode_image(raw)
            samples.append({**record, "raw": raw})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return samples


def score_text(score):
    return "<0.1%" if 0 < score < 0.001 else ">99.9%" if 0.9995 <= score < 1 else f"{score:.1%}"


def create_report(result, crop_hint, elapsed_seconds, image_name, sample=None):
    top = result["top"]
    selected = result["selected_top"] or top
    safe_name = " ".join(str(image_name).splitlines())
    lines = ["LEAFLENS", "Plant disease detection - analysis report (research prototype)", "",
             f"Image: {safe_name}", f"Known crop: {crop_hint or 'Auto-detect'}",
             f"Inference time (preprocessing + model prediction): {elapsed_seconds:.3f} s",
             "", f"Displayed candidate: {selected['label']} ({score_text(selected['score'])})",
             f"Overall model match: {top['label']} ({score_text(top['score'])})"]
    if result["mismatch"]:
        lines.append("REVIEW REQUIRED: the model's overall crop disagrees with the selected crop. Inconclusive result.")
    elif result["low_or_close"]:
        lines.append("REVIEW REQUIRED: low or competing model scores.")
    else:
        lines.append("UNVERIFIED: model prediction, not a confirmed diagnosis.")
    if sample:
        lines.extend(["", f"Reference label: {sample['label']}", f"Sample source: {sample['source']}", f"Sample license: {sample['license']} ({sample['license_url']})"])
    lines.extend(["", "Top overall scores:"])
    lines.extend(f"  {i}. {x['label']}: {score_text(x['score'])}" for i,x in enumerate(result["ranked"][:3],1))
    if crop_hint:
        lines.extend(["", f"Matches within {crop_hint} (original scores):"])
        lines.extend(f"  {i}. {x['label']}: {score_text(x['score'])}" for i,x in enumerate(result["crop_matches"],1))
    lines.extend(["", "Scores are not calibrated probabilities. Crop selection does not alter the model's predictions. This prototype is not a substitute for expert agricultural assessment.", "No image pixels are included in this report."])
    return "\n".join(lines) + "\n"
