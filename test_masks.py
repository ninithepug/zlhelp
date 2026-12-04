"""Regression checks on constructed signals. These are not forensic reference labels."""
import unittest

import numpy as np

from fine_marks import analyze_fine_marks


class FineMarkTest(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[:301, :301]
        self.primer = (self.x - 150)**2 + (self.y - 150)**2 < 120**2
        self.round_pin = (self.x - 147)**2 + (self.y - 144)**2 < 38**2

    def image(self, impression):
        image = np.full(self.primer.shape, 0.1)
        image[self.primer] = 0.63
        image[impression] = 0.24
        return image

    def add_stripes(self, image, y, x, height, width):
        patch = np.s_[y:y + height, x:x + width]
        image[patch] += 0.16 * np.cos(self.y[patch] * np.pi / 2)

    def assert_axis_near(self, observed, expected):
        # 0 and 180 represent the same unoriented stripe axis.
        self.assertLess(abs((observed - expected + 90) % 180 - 90), 4.0)

    def test_local_stripes_inside_and_outside_impression_rotate(self):
        image = self.image(self.round_pin)
        self.add_stripes(image, 120, 49, 30, 31)
        self.add_stripes(image, 139, 137, 28, 25)
        for turns, expected_axis in ((0, 0), (1, 90)):
            with self.subTest(quarter_turns=turns):
                primer = np.rot90(self.primer, turns)
                pin = np.rot90(self.round_pin, turns)
                masks, report = analyze_fine_marks(np.rot90(image, turns), primer, pin)
                for name, support in (("aperture_shear", primer & ~pin),
                                      ("firing_pin_shear", pin)):
                    self.assertEqual(report[name]["status"], "candidate")
                    self.assert_axis_near(report[name]["axis_degrees"], expected_axis)
                    self.assertIsNone(report[name]["direction_degrees"])
                    self.assertTrue(masks[name].any())
                    self.assertFalse((masks[name] & ~support).any())

    def test_drag_arrow_follows_taper_after_rotation(self):
        bulb = (self.x - 139)**2 + (self.y - 145)**2 < 28**2
        tail = ((self.x >= 137) & (self.x < 213)
                & (abs(self.y - 145) < (214 - self.x) * 0.35))
        pin = bulb | tail
        image = self.image(pin)
        for turns, expected_angle in ((0, 0), (1, 270)):
            with self.subTest(quarter_turns=turns):
                rotated_pin = np.rot90(pin, turns)
                masks, report = analyze_fine_marks(np.rot90(image, turns),
                                                   np.rot90(self.primer, turns), rotated_pin)
                drag = report["drag"]
                self.assertEqual(drag["status"], "candidate")
                self.assertLess(abs((drag["direction_degrees"] - expected_angle + 180) % 360 - 180), 4)
                self.assertTrue(masks["drag"].any())
                self.assertFalse((masks["drag"] & ~rotated_pin).any())
                start = np.array(drag["start_xy"])
                end = np.array(drag["end_xy"])
                self.assertGreater(np.linalg.norm(end - start), 40)

    def test_smooth_round_impression_has_no_fine_candidates(self):
        masks, report = analyze_fine_marks(self.image(self.round_pin), self.primer,
                                          self.round_pin)
        for name, entry in report.items():
            self.assertEqual(entry["status"], "not_detected")
            self.assertFalse(masks[name].any())
            self.assertIsNone(entry["direction_degrees"])

    def test_comparable_stripe_patches_and_symmetric_ends_abstain(self):
        image = self.image(self.round_pin)
        for x in (45, 225):
            self.add_stripes(image, 135, x, 28, 28)
        masks, report = analyze_fine_marks(image, self.primer, self.round_pin)
        self.assertEqual(report["aperture_shear"]["status"], "unresolved")
        self.assertFalse(masks["aperture_shear"].any())

        ellipse = ((self.x - 148) / 53)**2 + ((self.y - 149) / 18)**2 < 1
        masks, report = analyze_fine_marks(self.image(ellipse), self.primer, ellipse)
        self.assertEqual(report["drag"]["status"], "unresolved")
        self.assertIsNone(report["drag"]["direction_degrees"])
        self.assertFalse(masks["drag"].any())

    def test_missing_impression_leaves_fine_marks_unresolved(self):
        masks, report = analyze_fine_marks(self.image(self.round_pin), self.primer,
                                          np.zeros_like(self.primer))
        self.assertTrue(all(entry["status"] == "unresolved" for entry in report.values()))
        self.assertFalse(any(mask.any() for mask in masks.values()))


if __name__ == "__main__":
    unittest.main()
