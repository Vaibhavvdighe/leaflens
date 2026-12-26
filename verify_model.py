"""Check the expected team model without loading or executing it."""
from pathlib import Path
import hashlib
import json
import zipfile

root = Path(__file__).resolve().parent
model = root / "model" / "classifier.keras"
expected_size = 94_194_956
expected_git_blob_sha = "99ac3dbda3ba28e64d45be4b2cacda2cba591045"

if not model.is_file():
    raise SystemExit("Missing model/classifier.keras. Copy the original team model into this location.")
size = model.stat().st_size
digest = hashlib.sha1(f"blob {size}\0".encode())
with model.open("rb") as source:
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
if size != expected_size or digest.hexdigest() != expected_git_blob_sha:
    raise SystemExit("Model differs from the recorded original GitHub blob. Verify the source and version before using it.")
config = json.loads((root / "model_config.json").read_text(encoding="utf-8"))
assert len(config["class_labels"]) == 38 and len(set(config["class_labels"])) == 38
with zipfile.ZipFile(model) as archive:
    print("Archive files:", ", ".join(archive.namelist()))
    if "metadata.json" in archive.namelist():
        print("Keras metadata:", archive.read("metadata.json").decode("utf-8"))
print("Original team model verified by size and Git blob SHA; live inference testing is still required.")
