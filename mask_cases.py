"""Batch CLI for reviewing a single case-head image per frame."""
import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage as ndi

from cartridge_mask import segment
from fine_marks import analyze_fine_marks

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
PROFILES = {"broad": (0.14, 0.56), "nist": (0.31, 0.42)}
COLORS = {
    "breech_face_candidate": (219, 58, 56),
    "aperture_shear": (62, 192, 94),
    "firing_pin_shear": (168, 79, 208),
    "impression": (47, 201, 219),
    "drag": (34, 97, 253),
}


def contact_texture(gray, primer, impression):
    """Select sustained surface texture within the primer, away from the rim.

    The lower-frequency shading is removed before estimating local texture.
    Strong rims can also be textured, so exclude a narrow boundary band.
    This is a candidate for visible contact texture, not a contact measurement.
    """
    if not np.any(primer) or not np.any(impression):
        return np.zeros_like(primer)
    radius = math.sqrt(primer.sum() / math.pi)
    sigma = max(1.0, radius * 0.009)
    residual = gray - ndi.gaussian_filter(gray, sigma)
    energy = np.sqrt(ndi.gaussian_filter(residual**2, max(1.5, radius * 0.027)))
    support = (ndi.distance_transform_edt(primer) > radius * 0.055) & ~impression
    support &= ndi.distance_transform_edt(~impression) > radius * 0.035
    if support.sum() < 30:
        return np.zeros_like(primer)
    low, high = np.percentile(energy[support], [15, 80])
    if high < 3 or high - low < 1.1:
        return np.zeros_like(primer)
    # Keep connected texture patches at the local scale, suppress single scratches.
    candidate = (energy >= low + (high - low) * 0.34) & support
    density = ndi.gaussian_filter(candidate.astype(np.float32), max(1.5, radius * 0.025))
    patches, count = ndi.label((density > 0.54) & support)
    sizes = np.bincount(patches.ravel(), minlength=count + 1)
    keep = sizes >= max(10, 0.007 * primer.sum())
    keep[0] = False
    return keep[patches]


def _draw_arrow(draw, start, end, color, width):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    delta = end - start
    length = np.linalg.norm(delta)
    if length < 2:
        return
    delta /= length
    head = min(length * 0.40, width * 5)
    side = np.array([-delta[1], delta[0]]) * head * 0.45
    base = end - delta * head
    draw.line((tuple(start), tuple(end)), fill=color, width=width)
    draw.polygon([tuple(end), tuple(base + side), tuple(base - side)], fill=color)


def preview(original, masks, fine, name, status):
    """Display material texture through translucent area fills; keep all raw layers."""
    w, h = 442, 342
    tile = ImageOps.contain(original, (w, h), method=Image.Resampling.LANCZOS)
    masks = {key: np.asarray(Image.fromarray(mask).resize(tile.size, Image.Resampling.NEAREST))
             for key, mask in masks.items()}
    pixels = np.array(tile, dtype=np.float32)
    outline = masks["primer"] & ~ndi.binary_erosion(masks["primer"])
    pixels[outline] = (250, 215, 119)
    # Give purple intersection pixels to the more specific shear candidate.
    for key, color in COLORS.items():
        region = masks[key]
        if key == "impression":
            region = region & ~masks["firing_pin_shear"]
        if key == "drag":
            region = region ^ ndi.binary_erosion(region)
        pixels[region] = 0.46 * pixels[region] + 0.54 * np.array(color)
    layered = Image.fromarray(np.rint(pixels).astype(np.uint8))
    drag = fine["drag"]
    if drag["status"] == "candidate" and drag.get("start_xy") and drag.get("end_xy"):
        factor = np.array(tile.size) / original.size
        _draw_arrow(ImageDraw.Draw(layered), np.array(drag["start_xy"]) * factor,
                    np.array(drag["end_xy"]) * factor, COLORS["drag"], 2)
    board = Image.new("RGB", (2*w+54, h+153), "#f6f5f1")
    draw = ImageDraw.Draw(board)
    title = ImageFont.load_default(size=19)
    body = ImageFont.load_default(size=14)
    small = ImageFont.load_default(size=13)
    ink = "#20313a"
    draw.text((18, 11), name, font=title, fill=ink)
    for j, (label, img) in enumerate((("Original scan", original), ("Automatic overlay", layered))):
        x = 18 + j*(w+18)
        draw.text((x, 44), label, font=body, fill=ink)
        draw.rectangle((x, 68, x+w-1, 68+h-1), fill="#152128")
        tile = ImageOps.contain(img, (w, h), method=Image.Resampling.LANCZOS)
        board.paste(tile, (x + (w-tile.width)//2, 68 + (h-tile.height)//2))
    labels = (("primer","Inner primer edge"), ("breech_face_candidate","Breech-face texture"), ("aperture_shear","Aperture shear"),
              ("firing_pin_shear","Pin shear"), ("impression","Pin impression"), ("drag","Drag"))
    x = 18
    for key, label in labels:
        y = 87+h
        draw.rectangle((x, y, x+13, y+13), fill=COLORS.get(key, (250, 215, 119)), outline="#59666c")
        draw.text((x+20,y-2), label, fill=ink, font=body)
        x += 37 + round(draw.textlength(label, font=body))
    candidates = [label for key, label in (("aperture_shear","aperture shear"),
                  ("firing_pin_shear","pin shear"), ("drag","drag")) if fine[key]["status"] == "candidate"]
    footer = "Fine-mark candidates: " + (", ".join(candidates) if candidates else "none flagged")
    if status != "ok":
        footer = "Impression unresolved; fine marks unassessed" if status == "partial" else "Primer unresolved; fine marks unassessed"
    draw.text((18, 119+h), f"Primary masks: {status}   |   {footer}", fill=ink, font=small)
    return board


def detail_layers(rgb, core):
    # A common working scale bounds texture bandwidth and memory on large imagery.
    size = rgb.size
    work = rgb.copy()
    work.thumbnail((720, 720), Image.Resampling.LANCZOS)
    primer = np.asarray(Image.fromarray(core["primer"]).resize(work.size, Image.Resampling.NEAREST))
    pin = np.asarray(Image.fromarray(core["impression"]).resize(work.size, Image.Resampling.NEAREST))
    layers, fine = analyze_fine_marks(work, primer, pin)
    layers["breech_face_candidate"] = contact_texture(
        np.asarray(work.convert("L"), dtype=np.float32), primer, pin)
    if work.size != size:
        scale = np.array(size) / work.size
        for key, mask in layers.items():
            inside_pin = key in {"drag", "firing_pin_shear"}
            support = core["impression"] if inside_pin else core["primer"] & ~core["impression"]
            layers[key] = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST)) & support
            if key in fine and "area_px" in fine[key]:
                fine[key]["area_px"] = int(layers[key].sum())
        drag = fine["drag"]
        if drag.get("start_xy") and drag.get("end_xy"):
            for key in ("start_xy", "end_xy"):
                drag[key] = ((np.array(drag[key]) + 0.5) * scale - 0.5).round(2).tolist()
            dx, dy = np.subtract(drag["end_xy"], drag["start_xy"])
            drag["direction_degrees"] = round(float(np.degrees(np.arctan2(dy, dx))) % 360, 1) % 360
    return layers, fine, work.size


def process_one(source, output, framing="broad"):
    with Image.open(source) as file:
        if getattr(file, "n_frames", 1) != 1:
            raise ValueError("use one image file per scan; split multi-page stacks first")
        if file.mode not in {"L", "RGB", "RGBA", "P", "1", "CMYK", "LA"}:
            raise ValueError("export a display-scaled 8-bit image before running")
        original = ImageOps.exif_transpose(file).convert("RGBA")
        rgb = Image.new("RGB", original.size, "white")
        rgb.paste(original, mask=original.getchannel("A"))
    core = segment(rgb, primer_radius_range=PROFILES[framing])
    extras, fine, detail_size = detail_layers(rgb, core)
    masks = {key: core[key] for key in ("primer", "primer_surface", "impression")}
    masks.update(extras)
    report = {"input": source.name, "framing": framing, "detail_work_size": detail_size, "width": rgb.width, "height": rgb.height,
              "status": core["status"], "reason": core["reason"], "metrics": core["metrics"],
              "fine_marks": fine, "pixels": {key: int(val.sum()) for key, val in masks.items()}}
    destination = output / source.stem
    if destination.exists():
        raise FileExistsError(f"choose a new output directory; {destination} already exists")
    with tempfile.TemporaryDirectory(dir=output, prefix=".working-") as temp:
        staged = Path(temp) / "case"
        staged.mkdir()
        for key, mask in masks.items():
            Image.fromarray(mask).save(staged / f"{key}.png")
        preview(rgb, masks, fine, source.stem, core["status"]).save(staged / "comparison.jpg", quality=88)
        (staged / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        staged.rename(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="one 8-bit image or a directory of images")
    parser.add_argument("--out", type=Path, default=Path("results"), help="parent for new per-image directories")
    parser.add_argument("--framing", choices=tuple(PROFILES), default="broad",
                        help="nist uses the scale of the bundled close-ups; broad searches unfamiliar framing")
    args = parser.parse_args()
    if args.input.is_dir():
        images = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    else:
        images = [args.input] if args.input.is_file() else []
    if not images:
        parser.error("no supported input image found")
    if len({p.stem.casefold() for p in images}) != len(images):
        parser.error("duplicate image stems would collide; give the images distinct names")
    args.out.mkdir(parents=True, exist_ok=True)
    failures = []
    for source in images:
        try:
            result = process_one(source, args.out, args.framing)
            print(f"{source.name}: {result['status']} | {result['reason']}")
        except (OSError, ValueError) as exc:
            failures.append(f"{source.name}: {exc}")
    if failures:
        parser.exit(1, "\n".join(failures)+"\n")


if __name__ == "__main__":
    main()
