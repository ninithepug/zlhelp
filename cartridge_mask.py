"""Classical image segmentation for a single, front-facing cartridge case scan.

Pixels are in the input image's coordinate frame. All returned masks are boolean
arrays. The primer surface is a geometric support region, not a classification
of fine toolmarks. No parameters use firearm or specimen identifiers.
"""

from typing import NamedTuple

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi


PROFILES = {"broad": (0.14, 0.56), "nist": (0.31, 0.42)}


def load_scan(source):
    """Read one display-scaled frame as oriented RGB, compositing alpha on white."""
    with Image.open(source) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("use one image file per scan; split multi-page stacks first")
        if image.mode not in {"L", "RGB", "RGBA", "P", "1", "CMYK", "LA"}:
            raise ValueError("export a display-scaled 8-bit image before running")
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        return rgb


class _Circle(NamedTuple):
    score: float
    x: float
    y: float
    radius: float
    coverage: float
    visible: float


def _grayscale(image):
    if not isinstance(image, Image.Image):
        array = np.asarray(image)
        is_color = array.ndim == 3 and array.shape[2] in (3, 4)
        if array.dtype != np.uint8 or not (array.ndim == 2 or is_color):
            raise ValueError("Pass an 8-bit grayscale/RGB(A) array or a PIL image.")
        image = Image.fromarray(array)
    if image.mode in ("I", "F") or image.mode.startswith("I;16"):
        raise ValueError("Map high-bit-depth input to an 8-bit display image first.")
    return ImageOps.grayscale(image)


def _circle_search(gray, radius_range):
    """Search a coarse grid, then refine the best circle centres and radii."""
    height, width = gray.shape
    short = min(gray.shape)
    low, high = radius_range
    rmin, rmax = low * short, high * short
    smooth = ndi.gaussian_filter(gray, 1.45)
    gy, gx = np.gradient(smooth)
    magnitude = np.hypot(gx, gy)
    noise = max(0.003, float(np.quantile(magnitude, 0.64)))
    angles = np.arange(72) * (2 * np.pi / 72)
    dx, dy = np.cos(angles), np.sin(angles)

    def evaluate(cx, cy, radii):
        x = cx + radii[:, None] * dx
        y = cy + radii[:, None] * dy
        valid = (x >= 2) & (x < width - 2) & (y >= 2) & (y < height - 2)
        visible = valid.mean(axis=1)
        ix = np.clip(x.round().astype(int), 0, width - 1)
        iy = np.clip(y.round().astype(int), 0, height - 1)
        radial_gradient = gx[iy, ix] * dx + gy[iy, ix] * dy
        # A circle should have support around its circumference. A few bright
        # lines from lettering or specular highlights cannot dominate the score.
        strength = np.minimum(abs(radial_gradient) / noise, 10)
        support = (strength >= 1.65) & valid
        n = np.maximum(valid.sum(axis=1), 1)
        coverage = support.sum(axis=1) / n
        balance = abs((np.sign(radial_gradient) * support).sum(axis=1)) / n
        signal = (np.sqrt(strength) * valid).sum(axis=1) / n
        score = signal * (0.36 + 0.64 * coverage) * (0.84 + 0.16 * balance)
        score *= np.sqrt(visible)
        score[(visible < 0.59) | (radii < rmin) | (radii > rmax)] = 0
        return score, coverage, visible

    step = max(3, round(short / 30))
    radii = np.arange(rmin, rmax + 1, max(1, round(step / 3)))
    # Only one isolated case per image. Leave enough room for off-centre crops.
    best = []
    for cy in np.arange(0.20 * height, 0.81 * height, step):
        for cx in np.arange(0.20 * width, 0.81 * width, step):
            scores, _, _ = evaluate(cx, cy, radii)
            # Keep separate radius bands so an outer case rim cannot suppress
            # a smaller primer candidate during refinement.
            for ids in np.array_split(np.arange(len(radii)), 4):
                if len(ids):
                    i = ids[np.argmax(scores[ids])]
                    best.append((scores[i], cx, cy, radii[i]))
    seeds = []
    for candidate in sorted(best, reverse=True):
        _, x, y, r = candidate
        if all(abs(r - old[3]) > step or np.hypot(x - old[1], y - old[2]) > 2 * step
               for old in seeds):
            seeds.append(candidate)
        if len(seeds) == 14:
            break

    refined = []
    offset = np.arange(-step, step + 1, max(1, step // 3))
    for _, cx, cy, radius in seeds:
        best_fit = (0, cx, cy, radius, 0, 0)
        radii = np.arange(max(rmin, radius - step), min(rmax, radius + step) + 0.1, 1)
        for x in cx + offset:
            for y in cy + offset:
                scores, coverage, visible = evaluate(x, y, radii)
                i = np.argmax(scores)
                if scores[i] > best_fit[0]:
                    best_fit = (scores[i], x, y, radii[i], coverage[i], visible[i])
        refined.append(_Circle(*best_fit))

    # For a whole-head photograph two concentric rims are often visible. The
    # smaller ring is preferred when the outer ring is close to twice its size.
    # A scan tightly cropped to the primer can instead have a large single rim.
    ranked = []
    for circle in refined:
        score, x, y, r, _, _ = circle
        for outer in refined:
            if (
                1.78 < outer.radius / r < 2.5
                and np.hypot(outer.x - x, outer.y - y) < r * 0.21
                and outer.score > 1.1 and outer.coverage > 0.57
                and outer.radius > short * 0.41 and r < short * 0.27
            ):
                score *= 1.42
                break
        for inner in refined:
            if (
                1.78 < r / inner.radius < 2.5
                and np.hypot(inner.x - x, inner.y - y) < r * 0.11
                and r > short * 0.41 and inner.radius < short * 0.27
                and inner.score > 1.1 and inner.coverage > 0.57
            ):
                score *= 0.76
                break
        ranked.append((score, circle))
    return max(ranked)[1]


def _find_impression(gray, cx, cy, radius):
    """Rank compact, enclosed components extracted at multiple contrast levels."""
    yy, xx = np.ogrid[:gray.shape[0], :gray.shape[1]]
    dist = np.hypot(xx - cx, yy - cy)
    interior = dist < radius * 0.84
    smooth = ndi.gaussian_filter(gray, max(0.9, radius * 0.021))
    gradient = np.hypot(*np.gradient(smooth))
    edge_floor = max(0.002, float(np.percentile(gradient[interior], 60)))
    local_scale = max(0.055, float(np.std(smooth[interior])))
    highpass = smooth - ndi.gaussian_filter(smooth, max(3, radius * 0.24))
    best_score, best_mask = 0.0, None
    min_area = max(12, np.pi * (radius * 0.10) ** 2)
    max_area = np.pi * (radius * 0.54) ** 2
    ring = max(1, round(radius * 0.036))
    structure = np.ones((3, 3), dtype=bool)

    def consider(binary):
        nonlocal best_score, best_mask
        labels, count = ndi.label(binary & interior, structure)
        if not count:
            return
        counts = np.bincount(labels.ravel())
        windows = ndi.find_objects(labels)
        in_range = (counts[1:] >= min_area * 0.43) & (counts[1:] <= max_area)
        for label in np.flatnonzero(in_range) + 1:
            ys, xs = windows[label - 1]
            h, w = ys.stop - ys.start, xs.stop - xs.start
            if (min(h, w) < radius * 0.15 or max(h, w) > radius * 1.4
                    or max(h, w) / min(h, w) > 3.4):
                continue
            pad = 2 * ring + 2
            ys = slice(max(0, ys.start - pad), min(gray.shape[0], ys.stop + pad))
            xs = slice(max(0, xs.start - pad), min(gray.shape[1], xs.stop + pad))
            component = labels[ys, xs] == label
            # Interruptions in a dark rim can connect a central reflection to
            # its surroundings. Bridge narrow gaps before filling the contour.
            closed = ndi.binary_closing(component, iterations=max(1, round(radius * 0.034)))
            candidate = ndi.binary_fill_holes(closed)
            area = candidate.sum()
            if not min_area <= area <= max_area or area / (w * h) < 0.43:
                continue
            radial = dist[ys, xs]
            if radial[candidate].max() >= radius * 0.80:
                continue
            y, x = ndi.center_of_mass(candidate)
            offset = np.hypot(xs.start + x - cx, ys.start + y - cy) / radius
            if offset > 0.48:
                continue
            perimeter = candidate & ~ndi.binary_erosion(candidate, structure)
            compactness = min(1.0, 4 * np.pi * area / (perimeter.sum() ** 2))
            if compactness < 0.34:
                continue
            edge_strength = float(np.median(gradient[ys, xs][perimeter])) / edge_floor
            if edge_strength < 1.32:
                continue
            outside = ndi.binary_dilation(candidate, iterations=2 * ring) & ~candidate
            inside = candidate & ~ndi.binary_erosion(candidate, iterations=2 * ring)
            pixels = smooth[ys, xs]
            contrast = abs(np.median(pixels[inside]) - np.median(pixels[outside])) / local_scale
            if contrast < 0.16:
                continue
            # Prefer a central, compact, closed boundary with broadly supported
            # edge contrast. No fixed template determines its shape.
            equivalent_r = np.sqrt(area / np.pi) / radius
            size_prior = np.exp(-0.5 * (np.log(equivalent_r / 0.35) / 0.46) ** 2)
            score = (min(edge_strength, 6) ** 0.5 * min(contrast, 2.8) ** 0.36
                     * (0.58 + 0.42 * compactness) * (1 - 0.95 * offset)
                     * (0.15 + 0.85 * size_prior))
            if score > best_score:
                best_score = score
                best_mask = np.zeros_like(gray, dtype=bool)
                best_mask[ys, xs] = candidate

    percentiles = [4, 9, 16, 25, 37, 50, 63, 75, 84, 91, 96]
    for field in (smooth, highpass):
        for level in np.unique(np.percentile(field[interior], percentiles)):
            consider(field < level)
            consider(field > level)
    # Dark or bright rims can have centres with the same intensity as the
    # surrounding surface. Closed gradient contours recover those interiors.
    for level in np.unique(np.percentile(gradient[interior], [60, 72, 82, 90])):
        edges = ndi.binary_closing(gradient > level, iterations=max(1, round(radius * 0.025)))
        consider(~edges)
    return best_mask, float(best_score)


def segment(image, *, primer_radius_range=(0.14, 0.56)):
    """Return primer, impression and remaining primer masks plus fit diagnostics.

    The fitted rim approximates the visible inner primer face. For microscopy
    scans this is often the transition between the textured face and smooth
    outer rim. Radius limits are fractions of the shorter frame dimension.
    A clipped rim must still have enough visible arc. Status is 'ok' for two
    accepted regions, 'partial' for primer only, or 'review' for no detection.
    The remaining-surface mask is emitted only after the impression is resolved.
    The fit scores are heuristic diagnostics, not calibrated probabilities.
    """
    low, high = primer_radius_range
    if not 0 < low < high <= 1.0:
        raise ValueError("Expected 0 < minimum primer radius < maximum <= 1.")
    src = _grayscale(image)
    w, h = src.size
    empty = np.zeros((h, w), dtype=bool)
    result = {
        "primer": empty.copy(), "impression": empty.copy(),
        "primer_surface": empty, "status": "review", "reason": "", "metrics": {},
    }
    if min(w, h) < 48:
        result["reason"] = "Image is too small to resolve a supported rim."
        return result
    scale = min(1, 340 / max(w, h))
    shape = max(1, round(w * scale)), max(1, round(h * scale))
    if min(shape) < 48:
        result["reason"] = "Image aspect ratio leaves too few pixels on the shorter axis."
        return result
    if high * min(shape) < 4:
        result["reason"] = "The requested radius range is below the working image resolution."
        return result
    gray = np.asarray(src.resize(shape, Image.Resampling.LANCZOS), dtype=np.float32)
    dark, bright = np.percentile(gray, [1, 99])
    if bright - dark < 10:
        result["reason"] = "Image has insufficient intensity contrast."
        return result
    gray = np.clip((gray - dark) / (bright - dark), 0, 1).astype(np.float32)
    score, cx, cy, r, coverage, visible = _circle_search(gray, (low, high))
    result["metrics"].update(rim_score=round(float(score), 3),
                             rim_coverage=round(float(coverage), 3),
                             rim_visible_fraction=round(float(visible), 3))
    if score < 1.04 or coverage < 0.55 or r < 4:
        result["reason"] = "No candidate rim had sufficient circumferential edge support."
        return result
    sx, sy = shape[0] / w, shape[1] / h
    # Pixel-centre convention is consistent with Pillow's resizing transform.
    yy, xx = np.ogrid[:h, :w]
    dx = (xx + 0.5) * sx - 0.5 - cx
    dy = (yy + 0.5) * sy - 0.5 - cy
    primer = dx**2 + dy**2 <= r**2
    result["metrics"].update(
        center_xy=[round(float((cx + 0.5) / sx - 0.5), 2), round(float((cy + 0.5) / sy - 0.5), 2)],
        radius_px=round(float(r / np.sqrt(sx * sy)), 2),
    )
    result.update(primer=primer, status="partial",
                  reason="Primer accepted; central impression needs review.")
    component, quality = _find_impression(gray, cx, cy, r)
    result["metrics"]["impression_score"] = round(quality, 3)
    if component is not None and quality >= 0.93:
        impression = np.asarray(Image.fromarray(component).resize((w, h), Image.Resampling.NEAREST))
        impression = impression & primer
        result.update(impression=impression, primer_surface=primer & ~impression, status="ok",
                      reason="Accepted rim and central impression candidates.")
    return result
