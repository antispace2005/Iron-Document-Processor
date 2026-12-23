"""Register a test manifest in the local viewer's JSON index."""
import argparse
import json
import os
from pathlib import Path
import re
import tempfile

VIEWER_ROOT = Path(__file__).resolve().parent
INDEX_PATH = VIEWER_ROOT / "tests.json"
ID_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        json.dump(data, temp, indent=2, ensure_ascii=False, allow_nan=False)
        temp.write("\n")
        temp_path = Path(temp.name)
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def register_test(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    relative = manifest_path.relative_to(VIEWER_ROOT).as_posix()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_id = manifest["id"]
    if not ID_PATTERN.fullmatch(test_id):
        raise ValueError("Test ID must be YYYY-MM-DD-name (lowercase letters, digits and hyphens)")
    if manifest["status"] not in {"completed", "planned", "partial"}:
        raise ValueError("Test status must be completed, partial or planned")
    stages = manifest["stages"]
    stage_ids = [stage["id"] for stage in stages]
    if not stage_ids or len(set(stage_ids)) != len(stage_ids):
        raise ValueError("Stages must have unique IDs")
    if manifest["status"] in {"completed", "partial"} and not manifest["pages"]:
        raise ValueError("A completed test must include pages")
    for page in manifest["pages"]:
        for stage_id, result in page["stages"].items():
            if stage_id not in stage_ids:
                raise ValueError(f"Unknown stage {stage_id}")
            image_path = (VIEWER_ROOT / result["image"]).resolve()
            image_path.relative_to(VIEWER_ROOT)
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8")) if INDEX_PATH.exists() else {"schema_version": 1, "tests": []}
    entry = {"id": test_id, "name": manifest["name"], "status": manifest["status"], "manifest": relative}
    if manifest.get("configuration", {}).get("transport"):
        metrics = manifest["metrics"]
        entry["summary"] = {key: metrics.get(key) for key in (
            "pages", "expected_pages", "processing_pages_per_second", "end_to_end_pages_per_second",
            "gpu_peak_allocated_mib", "gpu_name", "dtype")}
        entry["summary"]["transport"] = manifest["configuration"]["transport"]
    for position, previous in enumerate(index["tests"]):
        if previous["id"] == test_id:
            index["tests"][position] = entry
            break
    else:
        index["tests"].append(entry)
    write_json(INDEX_PATH, index)
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(register_test(args.manifest), indent=2))
