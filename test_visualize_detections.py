import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from visualize_detections import compose_preview, export_video


class PreviewTests(unittest.TestCase):
    def test_preview_preserves_both_frames_and_pads_odd_height(self):
        source = np.full((61, 120, 3), 40, dtype=np.uint8)
        overlay = np.full_like(source, 180)
        preview = compose_preview(source, overlay)

        self.assertEqual(preview.shape, (104, 240, 3))
        np.testing.assert_array_equal(preview[42:103, :120], source)
        np.testing.assert_array_equal(preview[42:103, 120:], overlay)

    def test_mismatched_overlay_is_rejected(self):
        source = np.zeros((64, 160, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "different dimensions"):
            compose_preview(source, source[:-1])


class VideoExportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.source = root / "source.mp4"
        self.output = root / "preview.mp4"
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (160, 64))
        try:
            self.assertTrue(writer.isOpened(), "OpenCV must have an MP4 encoder")
            for index in range(50):
                writer.write(np.full((64, 160, 3), index * 4, dtype=np.uint8))
        finally:
            writer.release()

    def test_sampled_frames_are_synchronized_in_one_mp4(self):
        self.assertEqual(export_video(self.source, self.output, 10, lambda frame: frame.copy()), (20, 10))

        capture = cv2.VideoCapture(str(self.output))
        levels = []
        try:
            self.assertTrue(capture.isOpened())
            self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 10)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                self.assertEqual(frame.shape, (106, 320, 3))
                left, right = frame[42:, :160], frame[42:, 160:]
                self.assertAlmostEqual(float(left.mean()), float(right.mean()), delta=3)
                levels.append(float(left.mean()))
        finally:
            capture.release()

        self.assertEqual(len(levels), 20)
        self.assertGreater(levels[-1] - levels[0], 170)
        self.assertTrue(all(before < after for before, after in zip(levels, levels[1:])))

    def test_requested_fps_is_capped_at_source_rate(self):
        self.assertEqual(export_video(self.source, self.output, 60, lambda frame: frame), (50, 25))

    def test_inference_failure_preserves_existing_output(self):
        self.output.write_bytes(b"previous output")
        calls = 0

        def annotate(frame):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("inference failed")
            return frame

        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            export_video(self.source, self.output, 10, annotate)
        self.assertEqual(self.output.read_bytes(), b"previous output")
        self.assertEqual(set(self.output.parent.iterdir()), {self.source, self.output})

    def test_cannot_overwrite_input_video(self):
        with self.assertRaisesRegex(ValueError, "must be different files"):
            export_video(self.source, self.source, 10, lambda frame: frame)


if __name__ == "__main__":
    unittest.main()
