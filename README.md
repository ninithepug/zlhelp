# Automatic masking of cartridge-case scans

A CPU-only Python pipeline locates the visible inner primer face and the central firing-pin impression in a front-facing microscopy scan. It preserves the original image and writes individual binary masks, a translucent overlay and a JSON report. Finer surface marks are returned as candidates for visual review.

![Fadul 7-1 under ring lighting, original and automatic overlay](examples/comparisons/fadul-7-1-ring.jpg)

## Run the example

Tested with Python 3.12 and the versions in `requirements.txt`. From the repository root, run the following commands in a Python environment. The bundled images work offline.

```sh
python -m pip install -r requirements.txt
python mask_cases.py examples/inputs --framing nist --out results
python evaluate.py results
python -m unittest -v test_masks
```

For one image with a different or unknown crop, use the broad radius search. Use a fresh output directory for a repeat run. The program reports unreadable files, processes other valid files in the batch, and preserves existing per-image results.

```sh
python mask_cases.py path/to/scan.png --framing broad --out my-results
```

## What the masks represent

| Layer | Colour in preview | Decision rule |
| --- | --- | --- |
| Inner primer face | Gold outline | Fit a circular rim to a distributed set of radial edges. The target includes the central impression and ends at the visible inner face, inside the smooth outer rim. |
| Breech-face impression candidate | Red | Estimate sustained local texture on the primer surface. Low-contrast contact may be missed and rough unmarked areas can be included. |
| Aperture shear candidate | Green | Look for a localized patch of recurring parallel light and dark lines outside the central impression. Competing patches can trigger review. |
| Firing-pin shear candidate | Purple | Apply the stripe test inside the impression. A single highlight or edge supplies insufficient support. |
| Firing-pin impression | Cyan | Rank central, enclosed components using local contrast, boundary support, shape and size. Enclosed highlights are filled so they stay part of the depression. |
| Firing-pin drag candidate | Blue perimeter and arrow | Test an elongated impression for unequal end widths and local contrast. The arrow points toward the narrower end in image coordinates. |

The broader `primer_surface.png` is the accepted primer minus its accepted impression. The more selective `breech_face_candidate.png` marks textured patches on that surface. The masks preserve overlaps, including a possible shear or drag inside the impression. In the preview, purple stays visible over cyan. Each machine-readable PNG has the same dimensions and orientation as the decoded, EXIF-corrected input.

## How to read a result

An `ok` report means both primary regions passed the algorithm's image-quality checks. A `partial` result preserves the primer outline and leaves the central and dependent layers empty. A `review` result means that even the primer boundary is unresolved. Each fine mark independently reports `candidate`, `not_detected` or `unresolved`. An empty layer can mean either insufficient image evidence or no qualifying pattern. The corresponding reason is in `report.json`.

The `nist` profile searches for a primer radius between 31% and 42% of the shorter image dimension. On the first two Fadul ring-light examples the visible face radius was about 36%. This narrower search avoids selecting a sharper, smaller ring within the impression. The default `broad` profile searches from 14% to 56% and is more sensitive to concentric-ring confusion. Both modes estimate the centre and radius separately for each frame. Binary outputs retain source resolution. The rim search uses a maximum working dimension of 340 pixels and the fine-texture stage uses up to 720 pixels.

## Results on real images

The Fadul set contains ten 9 mm specimens and one additional view of specimen 1-1 under side lighting. The ring-light scans from groups 1–6 were used during development. Groups 7–10 were set aside until the profile and primary segmentation were frozen. The table compares predictions with approximate visual outlines drawn for this project on those four images before reviewing their predictions. An IoU of 1 means exact pixel overlap. Each image has equal weight, and an empty prediction against a marked region scores zero.

| Ring-light specimen | Inner primer IoU | Firing-pin impression IoU |
| --- | ---: | ---: |
| Fadul 7-1 | 0.992 | 0.954 |
| Fadul 8-1 | 0.982 | 0.923 |
| Fadul 9-1 | 0.983 | 0.917 |
| Fadul 10-1 | 0.990 | 0.948 |
| **Mean, four specimens** | **0.987** | **0.935** |

All ten ring-light images yielded both primary masks. On the second view of Fadul 1-1, directional lighting changed the central contrast enough that the independent detector returned only the primer. Seven of the ten ring-light views produced an aperture-shear candidate. No ring-light view in this 9 mm set produced a firing-pin-shear or drag candidate. The reference outlines cover the two primary regions only. Class-specific accuracy for the red, green, purple and blue layers requires expert labels. The five unit tests exercise positive and ambiguous image patterns, including rotation of a tapered outline.

A separate Lightstone specimen, catalogued by NIST as **40/10 mm**, produced both primary masks using the same fixed settings. The central mask follows the visibly asymmetric depression. Its aspect ratio of 1.27 falls below the drag threshold of 1.40, so the algorithm leaves the arrow blank. This is a single cross-calibre example with no reference outline. [Lightstone comparison](examples/comparisons/lightstone-40-ring.jpg)

- [All side-by-side comparisons](examples/comparisons) and [per-image reports](examples/reports.json)
- [Example binary masks](examples/masks/fadul-7-1-ring)
- [Scoring results](evaluation/results.json) and [visual scoring outlines](evaluation/outlines.json)
- [NIST source records, attribution and download instructions](DATA.md)

## Two scans of the same specimen

Fadul 1-1 has both ring-light and side-light images. The standalone target result preserves the primer and leaves the central impression empty. The optional two-view command uses the ring-light detection as a reference, aligns the images using surface edges, and projects the reference mask onto the target. It writes the independently detected target mask and the projection to separate files.

```sh
python pair_views.py examples/inputs/fadul-1-1-ring.png examples/inputs/fadul-1-1-side.png --same-specimen --framing nist --out paired-results
```

The program requires the caller to establish that the two images show the same physical specimen. It estimates translation, rotation and scale on one annulus, then checks agreement on a separate annulus. For Fadul 1-1, outer-annulus correlation was 0.778. The source mask projected onto 22,805 target pixels while the independent target mask remained empty. As a negative control, pairing specimen 1-1 with 2-1 returned an unresolved result and no projected mask. Correlation measures alignment; this experiment has no examiner outline for the side-lit impression. [Three-panel result](examples/paired/comparison.jpg) · [Alignment diagnostics](examples/paired/report.json)

## Assumptions and limits

Use a single, reasonably front-facing case head per 8-bit image. Strong tilt, overlapping objects, a cut-off central region, heavy blur and inconsistent magnification can move the selected rim or suppress a detection. Whole-head photographs with lettering present more competing edges than the microscope crops. The input reader accepts standard raster images. Export a display-scaled 2-D image before processing a height map or a multi-page stack.

The four scored specimens share one study and imaging setup. A broader evaluation would group all views of a specimen together, reserve entire studies for testing and use examiner-drawn contours for each feature. Fine striations can disappear on resizing. A 2-D texture or taper indicates where to review the original scan and cannot establish a physical cause on its own.
