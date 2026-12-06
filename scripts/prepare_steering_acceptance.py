"""Prepare center frames and the guarded steering split from the Udacity archive."""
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
    parser.add_argument("--full", action="store_true", help="Prepare the complete 30-epoch DonkeyNet benchmark")
    args = parser.parse_args()
    if not args.full:
        digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
        if digest != "7ca6aba7f72df475de32959b3b7a5a825b345c94307e715639dc2a13eb61dd0c":
            raise ValueError("Unexpected archive SHA-256")
    images = args.output / ("donkey_center_full" if args.full else "donkey_center")
    if images.exists() and any(images.iterdir()):
        raise ValueError("Image output directory must be empty")
    definitions = [("train", 0, 64), ("validation", 96, 112), ("test", 144, 160)]
    with zipfile.ZipFile(args.archive) as archive:
        if not args.full and archive.testzip() is not None:
            raise ValueError("Archive CRC check failed")
        names = [name for name in archive.namelist() if "__MACOSX" not in name]
        log = next(name for name in names if name.endswith("driving_log.csv"))
        rows = list(csv.reader(io.StringIO(archive.read(log).decode("utf8"))))
        if rows[0][0].strip() == "center":
            rows = rows[1:]
        if args.full:
            definitions = [("train", 0, 6400), ("validation", 6432, 7500), ("test", 7532, len(rows))]
        indexed = {Path(name).name: name for name in names if "/IMG/" in name}
        images.mkdir(parents=True, exist_ok=True)
        ranges = [("all", 0, len(rows))] if args.full else definitions
        for _, start, stop in ranges:
            for frame in range(start, stop):
                row = rows[frame]
                name = row[0].strip().replace("\\", "/").rsplit("/", 1)[-1]
                angle = format(float(row[3]), ".8f" if args.full else ".7f")
                (images / f"{frame}_{angle}.jpg").write_bytes(archive.read(indexed[name]))
    manifest = {"schema_version": "1.0", "guard_frames": 32, "segments": [
        {"segment_id": name, "recording_id": "udacity-track1", "split": name,
         "start_frame": start, "end_frame_exclusive": stop} for name, start, stop in definitions]}
    split_file = "full_split.json" if args.full else "benchmark_split.json"
    (args.output / split_file).write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(", ".join(f"{name}: {stop-start}" for name, start, stop in definitions))


if __name__ == "__main__":
    main()
