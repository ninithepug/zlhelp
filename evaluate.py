"""Compare binary output to locked visual outlines on four demonstration scans."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent


def overlap(prediction, reference):
    intersection = np.count_nonzero(prediction & reference)
    union = np.count_nonzero(prediction | reference)
    positives = np.count_nonzero(prediction) + np.count_nonzero(reference)
    return {"iou": float(intersection / union), "dice": float(2 * intersection / positives)}


def evaluate(results, split="holdout"):
    outlines = json.loads((ROOT / "evaluation/outlines.json").read_text(encoding="utf-8"))
    rows = []
    for case, specification in outlines[split].items():
        run = results / case
        report = json.loads((run / "report.json").read_text(encoding="utf-8"))
        if (report["width"], report["height"]) != (720, 540):
            raise ValueError(f"{case}: outlines apply only to the supplied 720 x 540 image")
        row = {"case": case, "status": report["status"]}
        for key in ("primer", "impression"):
            user_mask = Image.new("1", (720, 540))
            draw = ImageDraw.Draw(user_mask)
            if key == "primer":
                draw.ellipse(specification["primer_box"], fill=1)
            else:
                draw.polygon([tuple(p) for p in specification["impression_polygon"]], fill=1)
            with Image.open(run / f"{key}.png") as image:
                row[key] = overlap(np.asarray(image.convert("1")), np.asarray(user_mask))
        rows.append(row)
    means = {key: {metric: float(np.mean([r[key][metric] for r in rows]))
                   for metric in ("iou", "dice")} for key in ("primer", "impression")}
    return {"split": split, "reference": "approximate visual outlines; empty predictions score zero",
            "cases": rows, "macro_mean": means}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="output directory created by mask_cases.py")
    parser.add_argument("--split", choices=("holdout", "development"), default="holdout")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.results, args.split), indent=2))
