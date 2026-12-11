"""Score class-matched boxes on the manually reviewed frame indices."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from video_review.detectors import CLASSES, iou


def match(boxes, references, threshold):
    if not boxes or not references:
        return []
    overlap = np.array([[iou(np.asarray(a["box"]), np.asarray(b["box"])) for b in references] for a in boxes])
    # First maximize the number of valid matches, then prefer larger overlap.
    scores = (overlap >= threshold) * (max(overlap.shape) + 1) + overlap
    rows, cols = linear_sum_assignment(scores, maximize=True)
    return [(int(a), int(b), float(overlap[a, b])) for a, b in zip(rows, cols) if overlap[a, b] >= threshold]


def summarize(stats, overlaps):
    tp, fp, fn = (stats[key] for key in ("tp", "fp", "fn"))
    return {"tp": tp, "fp": fp, "fn": fn, "references": tp + fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "f1": round(2 * tp / (2 * tp + fp + fn), 4) if 2 * tp + fp + fn else None,
            "mean_matched_iou": round(float(np.mean(overlaps)), 4) if overlaps else None,
            "frames_reviewed": stats["frames"]}


def evaluate(annotation_path, run_path, threshold=.5):
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    report = json.loads((run_path / "report.json").read_text(encoding="utf-8"))
    if data["resolution"] != [report["video"]["width"], report["video"]["height"]]:
        raise ValueError("Reference and analysis resolutions differ.")
    frames = {}
    for frame in data["frames"]:
        index = frame["frame"]
        if index in frames or not 0 <= index < report["video"]["frames"]:
            raise ValueError(f"Invalid or duplicate reference frame: {index}")
        width, height = data["resolution"]
        for item in frame["objects"] + frame.get("ignore", []):
            x1, y1, x2, y2 = item["box"]
            if item["class"] not in CLASSES or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Invalid reference box at frame {index}: {item}")
        frames[index] = frame

    names = ("end_to_end", "detector_only")
    totals = {name: defaultdict(Counter) for name in names}
    overlaps = {name: defaultdict(list) for name in names}
    matches_for_id = defaultdict(list)
    details = []
    with (run_path / "observations.jsonl").open(encoding="utf-8") as observations:
        found = set()
        for line in observations:
            prediction = json.loads(line)
            idx = prediction["frame"]
            if idx not in frames:
                continue
            found.add(idx)
            truth = frames[idx]
            row = {"frame": idx, "seconds": prediction["seconds"]}
            for name in names:
                row[name] = {}
                predictions = prediction["tracks"] if name == "end_to_end" else [d for d in prediction["detections"] if d["strong"]]
                for label in CLASSES:
                    if name == "detector_only" and label not in prediction["inferred_classes"]:
                        continue
                    refs = [b for b in truth["objects"] if b["class"] == label]
                    ignore = [b for b in truth.get("ignore", []) if b["class"] == label]
                    estimates = [b for b in predictions if b["class"] == label]
                    pairs = match(estimates, refs, threshold)
                    matched_indices = {a for a, _, _ in pairs}
                    # Check size/overlap with ambiguous objects only after scoring real labels.
                    ignored = sum(any(iou(np.asarray(p["box"]), np.asarray(b["box"])) >= .25 for b in ignore)
                                  for a, p in enumerate(estimates) if a not in matched_indices)
                    tp, fp, fn = len(pairs), len(estimates) - len(pairs) - ignored, len(refs) - len(pairs)
                    totals[name][label].update(tp=tp, fp=fp, fn=fn, ignored=ignored, frames=1)
                    overlaps[name][label].extend(overlap for _, _, overlap in pairs)
                    row[name][label] = {"tp": tp, "fp": fp, "fn": fn, "ignored_predictions": ignored}
                    if name == "end_to_end":
                        for a, b, overlap in pairs:
                            track_key = refs[b].get("track")
                            if track_key:
                                matches_for_id[track_key].append((idx, estimates[a]["id"], overlap))
            details.append(row)
    if found != set(frames):
        raise ValueError("Some manually reviewed frames are missing from the analysis log.")

    ids = {key: {"matches": len(values), "distinct_predicted_ids": len({t for _, t, _ in values}),
                 "matched_id_changes": sum(a[1] != b[1] for a, b in zip(values, values[1:]))}
           for key, values in matches_for_id.items()}
    return {"clip": data["clip"], "frames_reviewed": len(frames), "iou_threshold": threshold,
            "method": data["method"], "reference_notes": data.get("notes", ""),
            "end_to_end": {label: summarize(totals["end_to_end"][label], overlaps["end_to_end"][label]) for label in CLASSES},
            "detector_only": {label: summarize(totals["detector_only"][label], overlaps["detector_only"][label]) for label in CLASSES},
            "reference_track_continuity": ids, "frames": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--iou", type=float, default=.5)
    args = parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error("--iou must be between 0 and 1")
    report = evaluate(args.reference, args.result, args.iou)
    path = args.result / "evaluation.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"clip": report["clip"], "frames": report["frames_reviewed"], **report["end_to_end"]}, indent=2))


if __name__ == "__main__":
    main()
