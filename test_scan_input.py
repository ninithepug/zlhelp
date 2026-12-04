"""Exercise the image-input contract through both command-line programs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image


ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "examples" / "inputs"
RING = SAMPLES / "fadul-1-1-ring.png"
SIDE = SAMPLES / "fadul-1-1-side.png"


def run_cli(script, *arguments):
    return subprocess.run(
        [sys.executable, str(ROOT / script), *map(str, arguments)],
        capture_output=True, text=True, timeout=45,
    )


class ScanInputTest(unittest.TestCase):
    def check_rejection(self, folder, source, pair, message):
        single_out = folder / "single"
        paired_out = folder / "paired"
        scripts = [
            ("mask_cases.py", (source, "--out", single_out), single_out),
            ("pair_views.py", (*pair, "--same-specimen", "--out", paired_out), paired_out),
        ]
        for script, arguments, output in scripts:
            with self.subTest(script=script):
                result = run_cli(script, *arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(any(p.is_file() for p in output.rglob("*")))

    def test_both_commands_reject_multi_page_scans(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            stack = folder / "two-frames.tiff"
            with Image.open(RING) as first_frame:
                first_frame.save(stack, save_all=True,
                                 append_images=[Image.new("L", first_frame.size)])
            self.check_rejection(folder, stack, (stack, SIDE), "split multi-page stacks")

    def test_both_commands_reject_unscaled_16_bit_scans(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "height-map.tiff"
            Image.new("I;16", (96, 96), 4000).save(source)
            self.check_rejection(folder, source, (RING, source), "8-bit")

    def test_hidden_rgb_pixels_cannot_align_a_transparent_scan(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            transparent = folder / "transparent.png"
            with Image.open(SIDE) as side:
                hidden = side.convert("RGBA")
                hidden.putalpha(0)
                hidden.save(transparent)

            single_out = folder / "single"
            single = run_cli("mask_cases.py", transparent, "--framing", "nist",
                             "--out", single_out)
            self.assertEqual(single.returncode, 0, single.stderr)
            scan = json.loads((single_out / "transparent" / "report.json").read_text())
            self.assertEqual(scan["status"], "review")

            paired_out = folder / "paired"
            paired = run_cli("pair_views.py", RING, transparent, "--same-specimen",
                             "--framing", "nist", "--out", paired_out)
            self.assertEqual(paired.returncode, 2, paired.stderr)
            report = json.loads((paired_out / "report.json").read_text())
            self.assertEqual(report["target"]["independent_status"], scan["status"])
            self.assertEqual(report["registration"]["status"], "unresolved")
            self.assertFalse((paired_out / "target_impression_projected.png").exists())


if __name__ == "__main__":
    unittest.main()
