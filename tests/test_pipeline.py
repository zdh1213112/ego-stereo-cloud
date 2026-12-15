"""Small CPU-only checks without model files or recordings."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ego_stereo.filters import SurfaceFilter
from ego_stereo.motion import stabilized
from ego_stereo.quad import fuse
from ego_stereo.recording import begin
from ego_stereo.stereo import full_depth


class PipelineTests(TestCase):
    def test_full_scene_accepts_near_and_far_but_not_invalid_matches(self):
        d = np.array([100, 1, 0, -2, np.nan, np.inf, 101], dtype="f")
        z, valid = full_depth(d, np.full_like(d, 100), 10)
        np.testing.assert_array_equal(
            valid, [True, True, False, False, False, False, False]
        )
        np.testing.assert_allclose(z, [0.1, 10, 0, 0, 0, 0, 0])

    def test_short_and_long_sequences(self):
        for n in [1, 7, 20, 21, 41, 75]:
            positions = np.sin(np.arange(n) * 0.3)

            def frames():
                for i, dx in enumerate(np.diff(positions, prepend=positions[0])):
                    step = np.eye(4)
                    step[0, 3] = -dx
                    yield step, (i, np.zeros((1, 3)), None, None)

            output = list(stabilized(frames()))
            self.assertEqual([row[0] for row in output], list(range(n)))
            np.testing.assert_allclose(
                [row[1][0, 0] for row in output],
                positions - gaussian_filter1d(positions, 5, mode="nearest"),
                atol=1e-6,
            )

    def test_priority_and_holes(self):
        grid = np.zeros((4, 4))
        grid[2, 2] = 1

        def layer(points):
            p = np.array(points, dtype="f")
            return p, np.zeros_like(p, dtype="B"), grid

        pts, _ = fuse(
            [
                layer([[0, 0, 1]]),
                layer([[0, 0, 2], [0.5, 0, 1]]),
                layer([[0.5, 0, 1], [-2, 0, 1]]),
            ]
        )
        np.testing.assert_allclose(pts, [[0, 0, 1], [0.5, 0, 1], [-2, 0, 1]])

    def test_isolated_point(self):
        identity = (np.eye(3), np.zeros(3), "head")
        filt = SurfaceFilter(identity, identity, 16, 16)
        pts, _ = filt.apply(
            np.array([[0, 0, 1]], dtype="f"), np.zeros((1, 3), dtype="B")
        )
        self.assertEqual(len(pts), 0)

    def test_existing_recording_is_safe(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "demo.rrd"
            target.write_bytes(b"original")
            with ExitStack() as stack:
                _, tmp, final = begin(target, "camera", stack)
            self.assertTrue(tmp.is_file())
            self.assertNotEqual(target, final)
            self.assertEqual(target.read_bytes(), b"original")
