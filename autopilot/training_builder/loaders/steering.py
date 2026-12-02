"""Fixed temporal splits for prepared DonkeyDataset center-camera frames."""
from dataclasses import dataclass
import json
import hashlib
from pathlib import Path

from donkeycar_hy.tub_dataset import DonkeyDataset


@dataclass
class SteeringView:
    source: object
    indices: list
    transform: object

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, target = self.source[self.indices[i]]
        return self.transform(x), target


def steering_splits(config, transforms):
    from .dataset import Splits

    raw = Path(config["split"]["path"]).read_bytes()
    manifest = json.loads(raw.decode("utf-8-sig"))
    if manifest.get("schema_version") != "1.0":
        raise ValueError("Unsupported driving manifest version")
    guard = manifest["guard_frames"]
    if type(guard) is not int or guard < 0:
        raise ValueError("guard_frames must be a nonnegative integer")
    segments = manifest["segments"]
    ids = set()
    for segment in segments:
        identifier = segment["segment_id"]
        if identifier in ids:
            raise ValueError("Duplicate segment_id")
        ids.add(identifier)
        start, end = segment["start_frame"], segment["end_frame_exclusive"]
        if type(start) is not int or type(end) is not int or start < 0 or start >= end:
            raise ValueError("Invalid frame interval")
        if segment["split"] not in ("train", "validation", "test"):
            raise ValueError("Invalid segment split")
    for i, left in enumerate(segments):
        for right in segments[i+1:]:
            if left["recording_id"] != right["recording_id"]:
                continue
            a, b = sorted((left, right), key=lambda x: x["start_frame"])
            gap = b["start_frame"] - a["end_frame_exclusive"]
            if gap < 0 or (a["split"] != b["split"] and (guard == 0 or gap < guard)):
                raise ValueError("Overlapping segments or insufficient guard frames")
    root = Path(config["source"]["params"]["data_dir"])
    sources = {}
    groups = {"train": [], "validation": [], "test": []}
    for segment in segments:
        recording = segment["recording_id"]
        if not isinstance(recording, str) or not recording or Path(recording).name != recording:
            raise ValueError("recording_id must be a single directory name")
        folder = root / recording
        if recording not in sources:
            if not folder.is_dir():
                if len({s["recording_id"] for s in segments}) != 1:
                    raise ValueError("Multiple recordings require separate recording_id directories")
                folder = root
            sources[recording] = DonkeyDataset(str(folder), augment=False)
        source = sources[recording]
        if len(set(source.frame_indices)) != len(source.frame_indices):
            raise ValueError("Duplicate frame indices")
        lookup = {frame: i for i, frame in enumerate(source.frame_indices)}
        frames = range(segment["start_frame"], segment["end_frame_exclusive"])
        if any(frame not in lookup for frame in frames):
            raise ValueError("Manifest references missing frames")
        indices = [lookup[frame] for frame in frames]
        phase = transforms.train if segment["split"] == "train" else transforms.eval
        view = SteeringView(source, indices, phase)
        view.segment = dict(segment)
        groups[segment["split"]].append(view)
    if any(not views for views in groups.values()):
        raise ValueError("train, validation and test must all be nonempty")
    splits = Splits(*(JoinedViews(groups[name]) for name in ("train", "validation", "test")))
    for dataset in (splits.train, splits.validation, splits.test):
        dataset.manifest_sha256 = hashlib.sha256(raw).hexdigest()
    return splits


class JoinedViews:
    def __init__(self, views):
        self.views = views
        self.items = [(view, i) for view in views for i in range(len(view))]

    def identity(self, index):
        view, offset = self.items[index]
        return {"recording_id": view.segment["recording_id"],
                "segment_id": view.segment["segment_id"],
                "frame_index": view.source.frame_indices[view.indices[offset]]}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        view, i = self.items[index]
        return view[i]
