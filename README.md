# Automatic masking of cartridge-case scans

## How does the algorithm turn a scan into masks?

Use the circular primer rim to exclude the outer casing. Inside that rim, find the firing-pin impression first. Its boundary tells the algorithm where to search for each finer mark.

**One scan reader for both workflows.** Single-scan masking and paired-scan alignment call `load_scan()`. It applies the image's orientation, composites transparency on white, and flags multi-page stacks or unscaled 16-bit grayscale scans before detection. This keeps hidden pixels in a transparent image from producing a projected mask. [Design reference · Matt Pocock’s codebase-design skill](https://github.com/mattpocock/skills/blob/72188b29f453b07d5759c56e303e1542cb1cea92/skills/engineering/codebase-design/SKILL.md)

- **Prepare the scan.** Start with one front-facing case head per 8-bit image. Convert to grayscale and normalize contrast between the 1st and 99th intensity percentiles.
- **Find the inner primer face.** Score candidate circles by how consistently an edge appears around 72 angles. For the bundled NIST close-ups, restrict the radius to 31–42% of the shorter image side. This helps prevent a sharp ring *inside* the impression from being selected as the primer rim.
- **Find the firing-pin impression.** Inside the primer, test several brightness thresholds for enclosed regions. Rank them by edge strength, local contrast, size, shape and distance from the centre. Fill holes so a reflection inside the depression stays inside its mask.
- **Separate the surfaces.** Subtract the accepted impression from the primer mask. Search the remaining surface for breech-face texture and aperture shear, and search inside the impression for firing-pin shear and drag.

```mermaid
flowchart TD
    A[Normalize scan and fit circles] --> B{Primer rim supported?}
    B -->|No| R[Review scan]
    B -->|Yes| C{Central impression supported?}
    C -->|No| P[Keep primer outline only]
    C -->|Yes| D[Search inside and outside the impression]
    D --> E[Save binary masks, overlay and JSON report]
```

## In what order are the masks displayed?

1. **Red · Breech-face impression candidate.** Highlight sustained rough texture on the primer surface, away from its borders.
2. **Green · Aperture shear candidate.** Find a localized band of repeating parallel lines outside the firing-pin impression.
3. **Purple · Firing-pin shear candidate.** Apply the same stripe test inside the impression.
4. **Light blue · Firing-pin impression.** Fill the detected depression. Purple stays visible where the two masks overlap.
5. **Blue arrow · Firing-pin drag candidate.** If the impression is elongated, tapered and has a distinct edge, point the arrow toward its narrower end.

The gold outline marks the primer boundary. An empty fine-mark layer has a reason in `report.json`. Blur, glare, tilt or a clipped rim can leave a feature unresolved.

![Fadul 7-1 under ring lighting, with the original on the left and generated masks on the right](examples/comparisons/fadul-7-1-ring.jpg)

## What if two scans show the same specimen?

```mermaid
sequenceDiagram
    participant R as Ring-light scan
    participant A as Alignment
    participant S as Side-light scan
    R->>A: Supply detected impression and surface edges
    S->>A: Supply independently detected rim and surface edges
    A->>A: Fit shift, rotation and scale on one ring
    A->>A: Check agreement on a separate ring
    alt Alignment passes
        A-->>S: Save projected mask alongside independent result
    else Alignment fails
        A-->>S: Report unresolved
    end
```

On Fadul 1-1, side lighting exposed the primer rim but left the central impression unresolved. The ring-light view supplied a mask that could be projected after alignment. [See the three views](examples/paired/comparison.jpg)

## How well did it work?

- **9 mm baseline.** Both primary masks were detected on all ten Fadul ring-light scans. On four held-out specimens, mean intersection over union (IoU) was **0.987 for the inner primer** and **0.935 for the firing-pin impression**, against approximate project-drawn outlines. The four finer surface-mark classes still need examiner labels for scoring. [Per-specimen results](evaluation/results.json)
- **Cross-calibre check.** The same settings detected both primary regions on one NIST specimen catalogued as 40/10 mm. [Comparison](examples/comparisons/lightstone-40-ring.jpg) · [Image sources](DATA.md)

## Run it

From the repository root with Python 3.12, run the bundled examples offline after installing the dependencies. Choose a fresh output directory for each run.

```sh
python -m pip install -r requirements.txt
python mask_cases.py examples/inputs --framing nist --out results
python evaluate.py results
python -m unittest discover -v
```

For an unfamiliar crop, use `--framing broad`. Use the following command for two known views of one specimen.

```sh
python pair_views.py examples/inputs/fadul-1-1-ring.png examples/inputs/fadul-1-1-side.png --same-specimen --framing nist --out paired-results
```

[All sample overlays](examples/comparisons) · [Example binary masks](examples/masks/fadul-7-1-ring) · [Per-image reports](examples/reports.json)
