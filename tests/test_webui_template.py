"""Run with python -m unittest discover -s tests (including requirements-webui.txt)."""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from webui import app, pipeline


class TemplateFrameTests(unittest.TestCase):
    def test_frame_selection(self):
        # Two frames per second, including the exact 10 s boundary.
        for count, expected in [(24, 20), (20, 10), (6, 3), (1, 0)]:
            with self.subTest(count=count):
                cap = Mock()
                cap.get.side_effect = [2, count]
                first = np.zeros((12, 24, 3), np.uint8)
                target = np.full_like(first, 100)
                cap.read.side_effect = [(True, first), (True, target)]
                with patch.object(cv2, "VideoCapture", return_value=cap):
                    result = pipeline.extract_template_frame("match.mp4")
                if expected:
                    cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, expected)
                    self.assertIs(result, target)
                else:
                    cap.set.assert_not_called()
                    self.assertIs(result, first)
                cap.release.assert_called_once()

    def test_unknown_duration_and_failed_seek_keep_first_frame(self):
        for seek_ok in (False, True):
            with self.subTest(seek_ok=seek_ok):
                cap = Mock()
                cap.get.side_effect = [float("nan"), 0]
                cap.set.return_value = seek_ok
                first = np.ones((12, 24, 3), np.uint8)
                cap.read.side_effect = [(True, first), (False, None)]
                with patch.object(cv2, "VideoCapture", return_value=cap):
                    self.assertIs(pipeline.extract_template_frame("match.mp4"), first)
                cap.set.assert_called_once_with(cv2.CAP_PROP_POS_MSEC, 10000)
                cap.release.assert_called_once()

    def test_unreadable_video(self):
        for opened in (False, True):
            with self.subTest(opened=opened):
                cap = Mock()
                cap.isOpened.return_value = opened
                cap.read.return_value = (False, None)
                with patch.object(cv2, "VideoCapture", return_value=cap):
                    with self.assertRaises(app.gr.Error):
                        app.detect_court("bad.mp4", None, "en")
                cap.release.assert_called_once()

    def test_decoder_error_reports_an_actionable_message(self):
        with patch.object(cv2, "VideoCapture", side_effect=cv2.error("bad stream")):
            with self.assertRaisesRegex(app.gr.Error, "upload a court template"):
                app.detect_court("bad.mp4", None, "en")

    def test_size_limit_checked_before_decoding(self):
        with patch.object(app, "_MAX_VIDEO_BYTES", 0), patch.object(app, "extract_template_frame") as extract:
            with self.assertRaises(app.gr.Error):
                app.detect_court(__file__, None, "en")
        extract.assert_not_called()

    def test_uploaded_template_has_priority(self):
        image = np.zeros((60, 80, 3), np.uint8)
        with patch.object(app, "imread_safe", return_value=image), \
                patch.object(app, "extract_template_frame") as extract:
            _, template, _, _, _ = app.detect_court("match.mp4", "court.png", "en")
        extract.assert_not_called()
        self.assertIs(template["image"], image)

    def test_input_change_invalidates_corners(self):
        self.assertEqual(app.reset_court("en")[:4], (None, None, [], None))
        old = {"video": "old.mp4", "file": None}
        with self.assertRaises(app.gr.Error):
            self.analyze("new.mp4", old, [(0, 0)] * 4)
        with self.assertRaises(app.gr.Error):
            app.on_court_image_select([], None, SimpleNamespace(index=(1, 1)))

    @staticmethod
    def analyze(video, template, corners):
        return app.run_full_analysis(
            video, None, template, corners, "yolo-pose", "balanced", "en", audio=False,
            show_skeletons=False, show_player_trajectories=False, show_court_trajectory=False,
            show_shuttlecock_trajectory=False, show_player_stats=False, show_pose_roi=False,
            visualize_positions=False, yolo_pose_model="", ball_model="",
        )

    def test_manual_correction_and_analysis_use_unmarked_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                self.check_video_workflow()
            finally:
                os.chdir(previous)

    def check_video_workflow(self):
        video = "short.avi"
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 2, (80, 60))
        if not writer.isOpened():
            self.skipTest("MJPEG video writer unavailable")
        try:
            for i in range(6):
                writer.write(np.full((60, 80, 3), i * 30, np.uint8))
        finally:
            writer.release()

        preview, template, clicks, corners, _ = app.detect_court(video, None, "en")
        self.assertIsNone(corners)
        self.assertAlmostEqual(float(preview.mean()), 90, delta=2)
        original = template["image"].copy()
        points = [(20, 5), (60, 5), (75, 55), (5, 55)]
        for point in points:
            _, clicks, _, _ = app.on_court_image_select(clicks, template, SimpleNamespace(index=point))
        _, corners = app.apply_manual_corners(template, clicks)
        self.assertEqual(corners, points)

        # Exercise the real template handoff without downloading inference weights.
        with patch.object(pipeline, "_ensure_dependencies"), \
                patch.object(pipeline, "BadmintonAnalysisSystem") as engine:
            engine.return_value.output_video_path = "result.mp4"
            engine.return_value.metadata_path = "metadata.json"
            engine.return_value.detections_path = "detections.jsonl"
            self.analyze(video, template, corners)
            engine.return_value.process_video.assert_called_once()
            saved = engine.call_args.kwargs["template_path"]
            np.testing.assert_array_equal(cv2.imread(saved), original)
            np.testing.assert_array_equal(template["image"], original)


if __name__ == "__main__":
    unittest.main()
