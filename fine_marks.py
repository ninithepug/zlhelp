"""Conservative 2-D review candidates for fine markings on a cartridge-case primer.

The two "shear" labels describe localized bands of parallel intensity variations.
Position relative to the supplied impression provides a working label. Ordinary
toolmarks, glare and surface rendering can produce the same signal. The drag
arrow is a separate shape measurement pointing toward a narrower end of the
impression. No class or physical direction of travel is established by these
measurements. All thresholds are prototype settings, without trained calibration.
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks


MARKS = ("aperture_shear", "firing_pin_shear", "drag")


def _result(status, reason, **details):
    return {"status": status, "reason": reason, "direction_degrees": None,
            "axis_degrees": None, **details}


def _grayscale(image):
    values = np.asarray(image, dtype=np.float32)
    if values.ndim == 3 and values.shape[-1] in (3, 4):
        values = values[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    if values.ndim != 2:
        raise ValueError("Expected a grayscale, RGB, or RGBA image.")
    return values


def _texture_fields(gray, radius):
    """Suppress slow shading, then measure energy and alignment of local gradients."""
    fine = float(np.clip(radius / 140, 0.65, 2.5))
    window = max(2.5, radius * 0.042)
    detail = ndi.gaussian_filter(gray, fine) - ndi.gaussian_filter(gray, 3.4 * fine)
    gy, gx = np.gradient(detail)
    xx = ndi.gaussian_filter(gx * gx, window)
    yy = ndi.gaussian_filter(gy * gy, window)
    xy = ndi.gaussian_filter(gx * gy, window)
    energy = xx + yy
    coherence = np.hypot(xx - yy, 2 * xy) / (energy + 1e-12)
    # Double-angle vector of the stripe tangent (perpendicular to the gradient).
    return detail, energy, coherence, yy - xx, -2 * xy, window


def _repeating_ridges(detail, tx, ty, window, prominence):
    """Screen each pixel for alternating extrema across its local stripe direction."""
    normal = (np.degrees(np.arctan2(ty, tx)) / 2 + 90) % 180
    directions = np.rint(normal / 45).astype(np.int8) % 4
    repeating = np.zeros(detail.shape, dtype=bool)
    for idx, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        previous = ndi.shift(detail, (dy, dx), order=0, mode="nearest")
        following = ndi.shift(detail, (-dy, -dx), order=0, mode="nearest")
        peaks = (detail > 0.35 * prominence) & (detail >= previous) & (detail > following)
        troughs = (detail < -0.35 * prominence) & (detail <= previous) & (detail < following)
        half = max(3, round(1.6 * window / np.hypot(dx, dy)))
        offsets = np.arange(-half, half + 1)
        kernel = np.zeros((2 * half * abs(dy) + 1, 2 * half * abs(dx) + 1), dtype=np.uint8)
        kernel[half * abs(dy) + dy * offsets, half * abs(dx) + dx * offsets] = 1
        n_peaks = ndi.correlate(peaks.astype(np.uint16), kernel, mode="constant")
        n_troughs = ndi.correlate(troughs.astype(np.uint16), kernel, mode="constant")
        repeating |= (directions == idx) & (n_peaks >= 2) & (n_troughs >= 2)
    return repeating


def _cross_sections_repeat(detail, component, roi, axis, window, prominence):
    """Reject a lone border. Two parallel cross-sections must show repeated ridges."""
    y, x = np.unravel_index(np.argmax(ndi.distance_transform_edt(component)),
                            component.shape)
    normal = np.array([-np.sin(axis), np.cos(axis)])
    tangent = np.array([np.cos(axis), np.sin(axis)])
    half = max(6, int(round(2.7 * window)))
    transverse = np.arange(-half, half + 1)
    hits = 0
    for offset in (-window / 2, 0, window / 2):
        xs, ys = (np.array([[x], [y]]) + offset * tangent[:, None]
                  + transverse * normal[:, None])
        positions = np.stack((ys, xs))
        valid = ndi.map_coordinates(roi, positions, order=0, mode="constant")
        if not valid[half]:
            continue
        left = np.flatnonzero(~valid[:half])
        right = np.flatnonzero(~valid[half + 1:])
        lo = left[-1] + 1 if left.size else 0
        hi = half + 1 + right[0] if right.size else len(transverse)
        profile = ndi.map_coordinates(detail, positions[:, lo:hi], order=1,
                                      mode="nearest")
        peaks = find_peaks(profile, prominence=prominence)[0]
        troughs = find_peaks(-profile, prominence=prominence)[0]
        if min(len(peaks), len(troughs)) >= 2:
            hits += 1
    return hits >= 2


def _shear(roi, fields, repeating, cutoff, prominence, radius, location):
    detail, energy, coherence, tx, ty, window = fields
    empty = np.zeros_like(roi)
    min_area = max(18, int(0.004 * radius**2))
    searchable_area = np.count_nonzero(roi)
    if searchable_area < 4 * min_area:
        return empty, _result("unresolved", "Insufficient searchable surface.")
    regions, count = ndi.label(roi & repeating & (energy > cutoff) & (coherence > 0.70))
    areas = np.bincount(regions.ravel(), minlength=count + 1)
    candidates = []
    for label, box in enumerate(ndi.find_objects(regions), start=1):
        if not min_area <= areas[label] <= 0.60 * searchable_area:
            continue
        # Keep the expensive operations local while retaining cross-section context.
        pad = int(np.ceil(4 * window)) + 3
        crop = tuple(slice(max(0, s.start - pad), min(n, s.stop + pad))
                     for s, n in zip(box, roi.shape))
        support = regions[crop] == label
        off_axis = np.sum(ty[crop][support], dtype=float)
        on_axis = np.sum(tx[crop][support], dtype=float)
        axial_agreement = np.hypot(on_axis, off_axis) / energy[crop][support].sum()
        if axial_agreement < 0.72:
            continue
        axis = 0.5 * np.arctan2(off_axis, on_axis)
        if _cross_sections_repeat(detail[crop], support, roi[crop], axis, window,
                                  prominence):
            score = float(areas[label] * np.median(energy[crop][support]))
            candidates.append((score, label, float(np.degrees(axis) % 180)))
    if not candidates:
        return empty, _result("not_detected", "No localized repeatable stripe band passed the screen.")
    candidates.sort(reverse=True)
    if len(candidates) > 1 and candidates[1][0] >= 0.8 * candidates[0][0]:
        return empty, _result("unresolved", "Several stripe bands have comparable support.",
                              plausible_regions=len(candidates))
    _, label, angle = candidates[0]
    region = regions == label
    return region, _result("candidate", f"Localized parallel texture {location}; review its cause.",
                           axis_degrees=round(angle, 1) % 180, area_px=int(region.sum()))


def _drag(gray, primer, impression, radius):
    """Fit the dominant axis, then compare robust widths at opposing ends."""
    empty = np.zeros_like(primer)
    ys, xs = np.nonzero(impression)
    points = np.column_stack((xs, ys))
    centre = points.mean(axis=0)
    cov = np.cov(points - centre, rowvar=False)
    eig, vectors = np.linalg.eigh(cov)
    aspect = float(np.sqrt(eig[1] / max(eig[0], 1e-9)))
    if aspect < 1.40:
        return empty, _result("not_detected", "Impression has no pronounced long axis.",
                              aspect_ratio=round(aspect, 2))
    axis = vectors[:, 1]
    along = (points - centre) @ axis
    across = (points - centre) @ np.array([-axis[1], axis[0]])
    low, high = np.percentile(along, [1, 99])
    t = (along - low) / max(high - low, 1)
    widths = []
    for start in np.arange(0.1, 0.9, 0.1):
        section = across[(t >= start) & (t < start + 0.1)]
        if len(section) < 5:
            return empty, _result("unresolved", "Too few pixels across the long-axis profile.")
        widths.append(float(np.ptp(np.percentile(section, [5, 95]))))
    early = float(np.median(widths[0:3]))
    late = float(np.median(widths[-3:]))
    taper = min(early, late) / max(early, late, 1e-6)
    if taper > 0.72:
        return empty, _result("unresolved", "Long axis visible; ends have similar widths.",
                              aspect_ratio=round(aspect, 2), width_ratio=round(taper, 2))
    if early < late:
        t, axis = 1 - t, -axis
    tail = np.zeros_like(primer)
    tail[ys[t >= 0.57], xs[t >= 0.57]] = True
    # Corroborate the distal boundary against nearby, non-impression primer pixels.
    border = impression & ~ndi.binary_erosion(impression)
    cap_border = border & tail
    nearby = ndi.distance_transform_edt(~cap_border) <= max(2.5, radius * 0.034)
    inside = nearby & impression
    outside = nearby & primer & ~impression
    if min(inside.sum(), outside.sum()) < 8:
        return empty, _result("unresolved", "Insufficient pixels flanking the narrower end.")
    contrast = abs(float(np.median(gray[inside]) - np.median(gray[outside])))
    if contrast < 0.08:
        return empty, _result("unresolved", "Narrow end lacks local intensity contrast.",
                              local_contrast=round(contrast, 3))
    start_xy = points[(t >= 0.20) & (t < 0.42)].mean(axis=0)
    end_xy = points[t >= 0.98].mean(axis=0)
    vector_xy = end_xy - start_xy
    angle = float(np.degrees(np.arctan2(vector_xy[1], vector_xy[0])) % 360)
    return tail, _result("candidate", "Contrast-supported taper; arrow points toward the narrower end.",
                         start_xy=start_xy.round(2).tolist(), end_xy=end_xy.round(2).tolist(),
                         direction_degrees=round(angle, 1) % 360, aspect_ratio=round(aspect, 2),
                         width_ratio=round(taper, 2), local_contrast=round(contrast, 3))


def analyze_fine_marks(image, primer_mask, impression_mask):
    """Return same-sized bool masks and a JSON-serializable report, each keyed by MARKS.

    Inputs are one grayscale or RGB(A) image and its two registered masks.
    'not_detected' means no qualifying signal under these rules. 'unresolved'
    means available data are insufficient or admit competing interpretations.
    'candidate' always requires visual review. Angles use image coordinates,
    increasing clockwise from right; orientations are modulo 180 degrees.
    """
    gray = _grayscale(image)
    primer = np.asarray(primer_mask, dtype=bool)
    impression = np.asarray(impression_mask, dtype=bool)
    if gray.shape != primer.shape or gray.shape != impression.shape:
        raise ValueError("Both masks must match the image height and width.")
    masks = {name: np.zeros_like(primer) for name in MARKS}

    def unresolved(reason):
        return masks, {name: _result("unresolved", reason) for name in MARKS}

    radius = float(np.sqrt(primer.sum() / np.pi))
    if radius < 24 or impression.sum() < 36:
        return unresolved("Primer or firing-pin impression is missing or too small.")
    if (impression & ~primer).any() or ndi.label(impression)[1] != 1:
        return unresolved("Impression must be one connected region within the primer.")
    gray = gray.copy()
    if not np.isfinite(gray[primer]).all():
        return unresolved("Non-finite primer pixels prevent fine texture analysis.")
    low, high = np.percentile(gray[primer], [1, 99])
    if high <= low:
        return unresolved("Insufficient tonal range in the primer.")
    gray[~np.isfinite(gray)] = low
    gray = np.clip((gray - low) / (high - low), 0, 1).astype(np.float32)
    fields = _texture_fields(gray, radius)
    detail, energy = fields[:2]
    margin = max(2.5, radius * 0.047)
    primer_depth = ndi.distance_transform_edt(np.pad(primer, 1))[1:-1, 1:-1]
    interior = primer_depth > margin
    impression_depth = ndi.distance_transform_edt(impression)
    offset = ndi.distance_transform_edt(~impression)
    # Exclude the high-contrast outlines of both supplied masks. The outer ROI
    # includes the periphery in addition to the area just outside the depression.
    outer = (interior & (offset > margin) &
             ((offset < 0.48 * radius) | (primer_depth < 0.32 * radius)))
    inner = interior & (impression_depth > max(2.0, 0.55 * margin))
    baseline = interior & ((offset > margin) | inner)
    if baseline.sum() < 80:
        return unresolved("Insufficient surface away from segmentation boundaries.")
    typical = np.median(energy[baseline])
    mad = np.median(abs(energy[baseline] - typical))
    cutoff = max(0.000025, float(typical + 2.5 * mad))
    prominence = max(0.012, float(np.median(abs(detail[baseline]))) * 1.4)
    repeating = _repeating_ridges(detail, fields[3], fields[4], fields[5], prominence)
    report = {}
    for name, roi, location in (("aperture_shear", outer, "outside the impression"),
                                ("firing_pin_shear", inner, "within the impression")):
        masks[name], report[name] = _shear(roi, fields, repeating, cutoff, prominence, radius, location)
    masks["drag"], report["drag"] = _drag(gray, primer, impression, radius)
    return masks, report
