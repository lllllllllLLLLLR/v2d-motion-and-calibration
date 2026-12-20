import unittest
from unittest.mock import patch, MagicMock

import numpy as np
from calibration_audit import inspect_camera
from v2d_cpu_utils import finite_difference, quat_angle_rad, sample_video


class TestGeometry(unittest.TestCase):
    def test_quaternions(self):
        q = [1, 0, 0, 0]
        np.testing.assert_allclose(quat_angle_rad(q, [[-2, 0, 0, 0], [1, 1, 0, 0]]), [0, np.pi/2])
        with self.assertRaises(ValueError):
            quat_angle_rad(q, [0]*4)

    def test_acceleration(self):
        t = np.arange(10) * .1
        np.testing.assert_allclose(finite_difference(t*t, .1, 2), 2)
        with self.assertRaises(ValueError):
            finite_difference(t, 0)

    def test_missing_frame(self):
        cap = MagicMock()
        frame = np.zeros((4, 4, 3))
        cap.read.side_effect = [(True, frame), (False, None), (True, frame)]
        with patch("v2d_cpu_utils.video_info", return_value=dict(fps=30, frame_count=7)),              patch("cv2.VideoCapture", return_value=cap):
            frames, meta = sample_video("mock", 3)
        self.assertEqual(len(frames), 2)
        self.assertEqual(meta["sample_indices"], [0, 6])
        self.assertEqual(meta["sample_fps"], 5)
        cap.release.assert_called_once()

    def test_intrinsics(self):
        c = dict(resolution=[640, 480], fx=500, fy=500, cx=320, cy=240,
                 intrinsic_matrix=[[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                 distortion_model="Perspective", distortion_coefficients=[0]*5)
        self.assertLess(inspect_camera(c), 1e-8)
        with self.assertRaises(ValueError):
            inspect_camera(dict(c, fx=300))
