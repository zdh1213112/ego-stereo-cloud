"""Hand-centered working volume for rectified EGO images and metric point clouds."""

from pathlib import Path

import cv2
import numpy as np

from .models import GLOVE, require_file, verify


def hand_options(parser):
    parser.add_argument(
        "--hand-model",
        type=Path,
        help="Override the default glove checkpoint with a trusted local file",
    )
    parser.add_argument(
        "--margin", type=float, default=0.36, help="Metres around detected hand centers"
    )


class Hands:
    def __init__(self, args):
        from ultralytics import YOLO

        if args.margin <= 0:
            raise ValueError("Use a positive --margin")
        weights = require_file(args.hand_model) if args.hand_model else verify(GLOVE)
        self.detector = YOLO(str(weights))
        self.margin = args.margin
        self.near, self.far = args.near, args.far
        self.tracks = []
        self.volume = None
        self.stats = np.zeros(3, int)

    def update(self, bgr, z, time):
        h, w = z.shape
        result = self.detector(
            bgr,
            imgsz=640,
            conf=0.45,
            iou=0.45,
            agnostic_nms=True,
            verbose=False,
            device=0,
            half=True,
        )[0]
        found = []
        for x, y, bw, bh in result.boxes.xywh.cpu().numpy():
            if not (
                0.055 * w < bw < 0.4 * w
                and 0.09 * h < bh < 0.62 * h
                and 0.48 < bw / bh < 2.1
            ):
                continue
            patch = z[
                max(0, int(y - 0.21 * bh)) : int(y + 0.21 * bh),
                max(0, int(x - 0.21 * bw)) : int(x + 0.21 * bw),
            ]
            good = patch[(patch >= self.near) & (patch <= self.far)]
            if len(good) < max(8, 0.25 * patch.size):
                continue
            depth = float(np.median(good))
            if not 0.045 < max(bw, bh) * depth / (w / 2) < 0.31:
                continue
            point = (
                np.array(
                    [(x - (w - 1) / 2) / (w / 2), (y - (h - 1) / 2) / (w / 2), 1.0]
                )
                * depth
            )
            if any(np.linalg.norm(point - p) < 0.05 for p in found):
                continue
            found.append(point)
            if len(found) == 2:
                break
        self.stats[len(found)] += 1
        old = [(p, t) for p, t in self.tracks if time - t < 0.35]
        tracks = []
        for p in found:
            if old:
                distances = [np.linalg.norm(p - q) for q, _ in old]
                k = int(np.argmin(distances))
                if distances[k] < 0.20:
                    q, _ = old.pop(k)
                    p = 0.55 * p + 0.45 * q
            tracks.append((p, time))
        self.tracks = (tracks + old)[:2]
        if self.tracks:
            pos = np.array([p for p, t in self.tracks])
            bounds = np.stack([pos.min(0) - self.margin, pos.max(0) + self.margin])
        else:
            # A limited central workspace when neither hand is visible.
            bounds = np.array(
                [
                    [-0.15 - self.margin, 0.02 - self.margin, self.near],
                    [0.15 + self.margin, 0.18 + self.margin, self.far],
                ]
            )
        if self.volume is None:
            self.volume = bounds
        else:
            expand = np.array([[-1], [1]]) * (bounds - self.volume) > 0
            self.volume += np.where(expand, 0.52, 0.14) * (bounds - self.volume)
        return self.volume

    def mask(self, xyz):
        lo, hi = self.volume
        x, y, z = xyz.T
        return (
            (x >= lo[0])
            & (x <= hi[0])
            & (y >= lo[1])
            & (y <= hi[1])
            & (z >= lo[2])
            & (z <= hi[2])
        )

    def overlay(self, bgr):
        out = bgr.copy()
        h, w = bgr.shape[:2]
        for p, _ in self.tracks:
            uv = (p[:2] / p[2] * w / 2 + [w / 2, h / 2]).round().astype(int)
            cv2.circle(out, tuple(uv), max(5, w // 90), (70, 255, 40), 2)
        if not self.tracks:
            cv2.putText(out, "Workspace fallback", (12, 26), 0, 0.6, (0, 200, 255), 2)
        return out
