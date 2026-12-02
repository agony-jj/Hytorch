"""Prepare the small, guarded real-data acceptance subset from the Udacity archive."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("data/udacity/data.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/udacity"))
    args = parser.parse_args()
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if digest != "7ca6aba7f72df475de32959b3b7a5a825b345c94307e715639dc2a13eb61dd0c":
        raise ValueError("Unexpected archive SHA-256")
    images = args.output / "donkey_center"
    if images.exists() and any(images.iterdir()):
        raise ValueError("Image output directory must be empty")
    definitions = [("train", 0, 64), ("validation", 96, 112), ("test", 144, 160)]
    with zipfile.ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC check failed")
        names = [name for name in archive.namelist() if "__MACOSX" not in name]
        log = next(name for name in names if name.endswith("driving_log.csv"))
        rows = list(csv.reader(io.StringIO(archive.read(log).decode("utf8"))))
        if rows[0][0].strip() == "center":
            rows = rows[1:]
        indexed = {Path(name).name: name for name in names if "/IMG/" in name}
        images.mkdir(parents=True, exist_ok=True)
        for _, start, stop in definitions:
            for frame in range(start, stop):
                row = rows[frame]
                name = row[0].strip().replace("\\", "/").rsplit("/", 1)[-1]
                (images / f"{frame}_{float(row[3]):.7f}.jpg").write_bytes(archive.read(indexed[name]))
    manifest = {"schema_version": "1.0", "guard_frames": 32, "segments": [
        {"segment_id": name, "recording_id": "udacity-track1", "split": name,
         "start_frame": start, "end_frame_exclusive": stop} for name, start, stop in definitions]}
    (args.output / "benchmark_split.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Prepared 64 training, 16 validation and 16 test center-camera frames")


if __name__ == "__main__":
    main()
