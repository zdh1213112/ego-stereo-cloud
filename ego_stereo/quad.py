"""Export four-camera, stabilized full-scene or hand-centered point clouds directly from MCAP."""

import argparse
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from . import ROOT
from .capture import BASE, geometry, pairs
from .filters import History, SurfaceFilter, project
from .hands import Hands, hand_options
from .motion import motion, stabilized
from .recording import begin
from .stereo import full_depth, matcher

CAMERAS = (*BASE, "/camera/head/side_left", "/camera/head/side_right")
GROUPS = ((0, 1), (2, 0), (1, 3))


class StereoView:
    def __init__(self, path, indices, compute, front=None):
        self.indices = indices
        self.compute = compute
        self.side = front is not None
        w, h = (384, 256) if self.side else (768, 512)
        calib, self.pose = geometry(
            path, (w, h), [CAMERAS[i] for i in indices], with_pose=True
        )
        self.raw, self.maps, K, b = calib
        self.fb = K[0, 0] * b
        if front is None:
            front = self.pose
        r, t, parent = self.pose
        rf, tf, root = front
        if parent != root:
            raise ValueError("Expected a common rig frame")
        y, x = np.indices((h, w), dtype=np.float32)
        self.y, self.x = y, x
        rays = np.dstack(
            ((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x))
        )
        self.rays = (rays[::2, ::2] @ (rf.T @ r).T).astype("f")
        self.offset = (rf.T @ (t - tf)).astype("f")
        self.filter = SurfaceFilter(self.pose, front, w, h)
        self.history = History(self.pose, front, w // 2, h // 2)

    def estimate(self, images, full_scene=False):
        left, right = [
            cv2.remap(images[i], *m, cv2.INTER_LINEAR)
            for i, m in zip(self.indices, self.maps)
        ]
        d = self.compute(left, right)
        z, valid = full_depth(d, self.x, self.fb)
        if not full_scene:
            valid &= (z >= 0.15) & (z <= 3)
        if self.side:
            aligned = cv2.remap(right, self.x - d, self.y, cv2.INTER_LINEAR)
            err = cv2.blur(cv2.absdiff(left, aligned), (3, 3)).mean(axis=2)
            spread = cv2.dilate(d, None) - cv2.erode(d, None)
            valid &= (self.x >= d + 2) & (err < 28) & (spread < np.maximum(2, d * 0.14))
        z[~valid] = 0
        use = valid[::2, ::2]
        points = self.rays[use] * z[::2, ::2][use, None] + self.offset
        pts, c = self.filter.apply(points, left[::2, ::2][use])
        return left, z, pts, c


def fuse(layers):
    """Give front pixels priority and use sides for holes and peripheral coverage."""
    points, colors, grid = layers[0]
    occupied = grid > 0
    clouds = [points]
    rgbs = [colors]
    h, w = grid.shape
    for pts, c, _ in layers[1:]:
        x, y = project(pts, w, h)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (pts[:, 2] > 0)
        keep = np.ones(len(pts), bool)
        keep[inside] = ~occupied[y[inside], x[inside]]
        occupied[y[inside], x[inside]] = True
        clouds.append(pts[keep])
        rgbs.append(c[keep])
    return np.vstack(clouds), np.vstack(rgbs)


def working_volume(path, args, tracker):
    front = StereoView(
        path, GROUPS[0], matcher(SimpleNamespace(backend="ffs", iters=8, max_disp=256))
    )
    side_model = matcher(SimpleNamespace(backend="ffs", iters=4, max_disp=96))
    views = [front] + [StereoView(path, g, side_model, front.pose) for g in GROUPS[1:]]
    if any(v.raw != front.raw for v in views):
        raise ValueError("All cameras must have the same video size")
    previous = previous_depth = None
    source = pairs(path, front.raw, [c + "/video" for c in CAMERAS])
    for i, frames in enumerate(islice(source, args.frames or None)):
        if i == 0:
            origin = frames[0].pts
        ts = frames[0].pts - origin
        images = [f.to_ndarray(format="rgb24") for f in frames]
        layers = []
        for view in views:
            left, z, p, c = view.estimate(images, args.full_scene)
            if view is front:
                gray = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
                step = (
                    motion(previous, gray, previous_depth)
                    if previous is not None
                    else None
                )
                if step is None:
                    step = np.eye(4)
                previous, previous_depth = gray, z
                if tracker is None:
                    overlay = left
                else:
                    bgr = cv2.cvtColor(left, cv2.COLOR_RGB2BGR)
                    tracker.update(bgr, z, ts * 1e-9)
                    overlay = tracker.overlay(bgr)[:, :, ::-1].copy()
            pts, grid = view.history.update(p, c, step.astype("f"))
            layers.append((pts, c, grid))
        pts, c = fuse(layers)
        if tracker is not None:
            keep = (
                tracker.mask(pts) & (pts[:, 2] >= args.near) & (pts[:, 2] <= args.far)
            )
            pts, c = pts[keep], c[keep]
        yield step, (ts, pts, c, overlay)


def export(path, args):
    tracker = None if args.full_scene else Hands(args)
    suffix = "_quad_full" if args.full_scene else f"_hands_{args.margin * 100:g}cm"
    target = args.output / (path.name.removesuffix(".xhe.mcap") + suffix + ".rrd")
    count = 0
    with ExitStack() as stack:
        rr, tmp, target = begin(target, "scene", stack)
        for count, (ts, pts, colors, overlay) in enumerate(
            stabilized(working_volume(path, args, tracker)), 1
        ):
            rr.set_time("time", duration=np.timedelta64(ts, "ns"))
            rr.log(
                "scene/cloud" if args.full_scene else "scene/roi",
                rr.Points3D(pts, colors=colors),
            )
            rr.log(
                "rgb" if args.full_scene else "tracking",
                rr.Image(overlay).compress(jpeg_quality=85),
            )
            if count == 1 or count % 100 == 0:
                print(count, len(pts), flush=True)
    if not count:
        raise ValueError("No synchronized four-camera frames")
    tmp.replace(target)
    print(target, count, "frames", flush=True)
    if tracker is not None:
        print("0/1/2 hands:", tracker.stats, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/quad")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--near", type=float)
    parser.add_argument("--far", type=float)
    parser.add_argument(
        "--full-scene",
        action="store_true",
        help="All valid scene points without hand tracking or range cropping",
    )
    hand_options(parser)
    args = parser.parse_args()
    if args.full_scene and (args.near is not None or args.far is not None):
        parser.error("Use --full-scene without --near or --far")
    if args.near is None:
        args.near = 0.15
    if args.far is None:
        args.far = 1.35
    if not 0.15 <= args.near < args.far <= 3 or args.frames < 0:
        parser.error("Use 0.15 <= near < far <= 3 and nonnegative frames")
    cv2.setNumThreads(4)
    for path in args.paths:
        export(path, args)
