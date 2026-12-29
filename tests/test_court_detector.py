"""Synthetic, full-resolution regression cases for the far baseline (#20)."""
import unittest

import cv2
import numpy as np

from badminton_analysis.court.detector import _dedupe_lines, auto_detect_court_corners
from badminton_analysis.court.reference import BADMINTON_BACK_SERVICE_OFFSET, BadmintonCourtReference


FULL_COURT = [(344, 84), (736, 84), (944, 642), (136, 642)]


def draw_court(corners, *, outline_only=False, omit_far_service=False):
    image = np.full((720, 1080, 3), (92, 127, 38), dtype=np.uint8)
    if outline_only:
        cv2.polylines(image, [np.int32(corners)], True, (255, 255, 255), 4, cv2.LINE_AA)
        return image

    reference = BadmintonCourtReference()
    if omit_far_service:
        reference.lines = [line for line in reference.lines if line[0][1] != BADMINTON_BACK_SERVICE_OFFSET]
    for start, end, _ in reference.project_lines(corners):
        cv2.line(image, tuple(start.round().astype(int)), tuple(end.round().astype(int)),
                 (255, 255, 255), 4, cv2.LINE_AA)
    return image


class CourtDetectorTests(unittest.TestCase):
    def assert_court(self, image, expected):
        corners, _, _ = auto_detect_court_corners(image)
        self.assertIsNotNone(corners)
        # Allow for stroke thickness and small differences in Hough endpoints.
        np.testing.assert_allclose(corners, expected, rtol=0, atol=8)

    def test_full_court_uses_far_baseline_instead_of_interior_line(self):
        self.assert_court(draw_court(FULL_COURT), FULL_COURT)

    def test_far_baseline_close_to_doubles_service_line(self):
        for corners in (
            [(363, 177), (717, 177), (860, 631), (220, 631)],
            [(360, 224), (720, 224), (845, 586), (235, 586)],
        ):
            with self.subTest(corners=corners):
                self.assert_court(draw_court(corners), corners)

    def test_nearby_full_lines_survive_but_short_fragments_do_not(self):
        baseline = {"mid": (540, 224), "length": 360, "angle": 0}
        service = {"mid": (540, 238), "length": 370, "angle": 0}
        fragment = {"mid": (500, 209), "length": 150, "angle": 0}
        lines = _dedupe_lines([baseline, fragment, service], "horizontal", 14)
        self.assertCountEqual(lines, [baseline, service])

    def test_longer_line_above_the_court_is_not_a_baseline(self):
        image = draw_court(FULL_COURT)
        cv2.line(image, (200, 40), (880, 40), (255, 255, 255), 4, cv2.LINE_AA)
        self.assert_court(image, FULL_COURT)

    def test_only_an_outline_is_insufficient_for_high_framing(self):
        corners, _, _ = auto_detect_court_corners(draw_court(FULL_COURT, outline_only=True))
        self.assertIsNone(corners)

    def test_outline_with_two_rear_service_lines_is_still_insufficient(self):
        image = draw_court(FULL_COURT, outline_only=True)
        cv2.line(image, (338, 100), (742, 100), (255, 255, 255), 4, cv2.LINE_AA)
        cv2.line(image, (159, 580), (921, 580), (255, 255, 255), 4, cv2.LINE_AA)
        corners, _, _ = auto_detect_court_corners(image)
        self.assertIsNone(corners)

    def test_rejected_promotion_keeps_the_original_baseline(self):
        corners = [(340, 245), (740, 245), (890, 665), (190, 665)]
        image = draw_court(corners, omit_far_service=True)
        # With no nearby service line the promotion heuristic tries this stripe.
        cv2.line(image, (200, 210), (880, 210), (255, 255, 255), 4, cv2.LINE_AA)
        self.assert_court(image, corners)

    def test_lower_framing_still_detects_the_court(self):
        corners = [(365, 275), (715, 275), (830, 655), (250, 655)]
        self.assert_court(draw_court(corners), corners)


if __name__ == "__main__":
    unittest.main()
