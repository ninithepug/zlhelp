"""Transfer a detected impression between two explicitly paired views of one specimen."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage as ndi
from scipy.optimize import minimize

from cartridge_mask import PROFILES, load_scan, segment


ANGLES = np.deg2rad(np.arange(360))


def edge_image(image):
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    return np.log1p(np.hypot(*np.gradient(ndi.gaussian_filter(gray, 1.25))))


def sample(edge, centre, radius, fractions, angle=0.0):
    """Sample equal-weight rings and suppress rotationally symmetric edge responses."""
    angles = ANGLES + np.deg2rad(angle)
    x = centre[0] + radius * fractions[:, None] * np.cos(angles)
    y = centre[1] + radius * fractions[:, None] * np.sin(angles)
    profile = ndi.map_coordinates(edge, [y, x], order=1, mode="constant", cval=np.nan)
    if not np.isfinite(profile).all():
        return None
    profile -= profile.mean(axis=1, keepdims=True)
    return profile / np.maximum(profile.std(axis=1, keepdims=True), 0.12)


def angles_and_margin(reference, target):
    scores = np.array([(reference * np.roll(target, -i, axis=1)).mean()
                       for i in range(360)])
    index = int(scores.argmax())
    separation = abs((np.arange(360) - index + 180) % 360 - 180)
    return index, float(scores[index] - scores[separation >= 15].max())


def register(reference, target, reference_fit, target_fit):
    """Estimate translation, isotropic scale and clockwise rotation in image pixels."""
    ref = reference_fit["metrics"]
    tgt = target_fit["metrics"]
    if "radius_px" not in ref or "radius_px" not in tgt:
        return {"status": "unresolved", "reason": "Both views require a visible primer rim."}
    cr, ct = np.array(ref["center_xy"]), np.array(tgt["center_xy"])
    rr, rt = ref["radius_px"], tgt["radius_px"]
    re, te = edge_image(reference), edge_image(target)
    # Fit on inner annulus excluding central mark. Reserve outer casing detail
    # for a separate check that never enters the transform optimization.
    train, check = np.linspace(0.58, 0.91, 24), np.linspace(1.12, 1.28, 18)
    profiles = [sample(edge, c, r, rings) for rings in (train, check)
                for edge, c, r in ((re, cr, rr), (te, ct, rt))]
    if any(p is None for p in profiles):
        return {"status": "unresolved", "reason": "One of the registration annuli is clipped."}
    train_ref, train_target, check_ref, check_target = profiles
    initial, margin = angles_and_margin(train_ref, train_target)
    check_angle, check_margin = angles_and_margin(check_ref, check_target)
    delta = abs((initial - check_angle + 180) % 360 - 180)
    diagnostics = {"fit_angle_margin": round(margin, 3),
                   "outer_angle_margin": round(check_margin, 3),
                   "initial_angle_disagreement_deg": int(delta)}
    if min(margin, check_margin) < 0.08 or delta > 5:
        return {"status": "unresolved", "reason": "No unique common angular alignment.", **diagnostics}

    def objective(params):
        dx, dy, factor, angle = params
        target_profile = sample(te, ct + [dx, dy], rt * factor, train, angle)
        return 1.0 if target_profile is None else -float(np.mean(train_ref * target_profile))

    shift = max(2.0, rt * 0.032)
    solution = minimize(objective, [0, 0, 1, initial], method="Powell",
                        bounds=[(-shift, shift), (-shift, shift), (0.96, 1.04),
                                (initial - 3, initial + 3)],
                        options={"maxiter": 30, "xtol": 0.0004})
    dx, dy, factor, angle = solution.x
    ct = ct + np.array([dx, dy])
    target_check = sample(te, ct, rt * factor, check, angle)
    if target_check is None:
        return {"status": "unresolved", "reason": "Outer validation annulus is clipped.", **diagnostics}
    products = check_ref * target_check
    quadrants = []
    for a, b in zip(np.hsplit(check_ref, 4), np.hsplit(target_check, 4)):
        av, bv = a - a.mean(), b - b.mean()
        denom = np.sqrt(np.sum(av * av) * np.sum(bv * bv))
        quadrants.append(float(np.sum(av * bv) / max(denom, 1e-12)))
    fit = -float(solution.fun)
    diagnostics.update(fit_correlation=round(fit, 3),
                       outer_correlation=round(float(products.mean()), 3),
                       outer_quadrant_correlations=[round(v, 3) for v in quadrants])
    if not solution.success or min(fit, products.mean()) < 0.32 or min(quadrants) < 0.15:
        return {"status": "unresolved", "reason": "Insufficient cross-view edge agreement.", **diagnostics}
    return {"status": "aligned", "source_center_xy": cr.tolist(),
            "mapped_center_xy": ct.tolist(), "scale": float(rt * factor / rr),
            "rotation_clockwise_deg": float((angle + 180) % 360 - 180), **diagnostics}


def project(mask, transform, shape):
    """Inverse-map target pixel centres to reference coordinates with nearest neighbours."""
    angle = np.deg2rad(transform["rotation_clockwise_deg"])
    x0, y0 = transform["source_center_xy"]
    cx, cy = transform["mapped_center_xy"]
    y, x = np.indices(shape, dtype=np.float32)
    x, y = (x - cx) / transform["scale"], (y - cy) / transform["scale"]
    sx = x0 + np.cos(angle) * x + np.sin(angle) * y
    sy = y0 - np.sin(angle) * x + np.cos(angle) * y
    return ndi.map_coordinates(mask, [sy, sx], order=0, mode="constant")


def panel(images, masks):
    tile = (360, 270)
    canvas = Image.new("RGB", (3*372, 313), "#faf9f6")
    draw = ImageDraw.Draw(canvas)
    titles = ("Reference detection", "Target detection alone", "Target with projected mask")
    for i, (title, image, mask) in enumerate(zip(titles, images, masks)):
        a = np.array(image)
        a[mask] = 0.54 * a[mask] + 0.46 * np.array([48, 207, 227])
        thumb = ImageOps.contain(Image.fromarray(a), tile)
        left = i*372 + 6
        draw.text((left, 8), title, font=ImageFont.load_default(size=17), fill="#253148")
        canvas.paste(thumb, (left+(360-thumb.width)//2, 32+(270-thumb.height)//2))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--same-specimen", action="store_true", required=True,
                        help="declare these are two views of the same physical specimen")
    parser.add_argument("--framing", choices=tuple(PROFILES), default="nist",
                        help="use nist for bundled close-ups or broad for unfamiliar framing")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    images = []
    records = []
    for path in (args.reference, args.target):
        try:
            images.append(load_scan(path))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except (OSError, ValueError) as exc:
            parser.error(f"{path.name}: {exc}")
        records.append({"input": path.name, "sha256": digest})
    if records[0]["sha256"] == records[1]["sha256"]:
        parser.error("supply two distinct views")
    ref, tgt = (segment(im, primer_radius_range=PROFILES[args.framing]) for im in images)
    for record, result in zip(records, (ref, tgt)):
        record.update(independent_status=result["status"], independent_reason=result["reason"])
    reg = (register(*images, ref, tgt) if ref["status"] == "ok" else
           {"status": "unresolved", "reason": "Reference view needs an accepted impression."})
    report = {"caller_declared_same_specimen": True, "framing": args.framing, "reference": records[0], "target": records[1],
              "registration": reg}
    if reg["status"] == "aligned":
        transferred = project(ref["impression"], reg, tgt["primer"].shape)
        if not transferred.any() or (transferred & ~tgt["primer"]).any():
            reg.update(status="unresolved", reason="Projection extends beyond the target primer.")
    args.out.mkdir(parents=True, exist_ok=False)
    if reg["status"] == "aligned":
        Image.fromarray(transferred).save(args.out / "target_impression_projected.png")
        Image.fromarray(tgt["impression"]).save(args.out / "target_impression_independent.png")
        panel([images[0], images[1], images[1]], [ref["impression"], tgt["impression"], transferred]
              ).save(args.out / "comparison.jpg", quality=88)
        report["target_projected_pixels"] = int(transferred.sum())
        report["target_independent_pixels"] = int(tgt["impression"].sum())
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if reg["status"] == "aligned" else 2


if __name__ == "__main__":
    raise SystemExit(main())
