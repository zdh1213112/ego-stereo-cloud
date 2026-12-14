"""Spatial support and motion-compensated temporal depth filters."""

import cv2
import numpy as np


class SurfaceFilter:
    def __init__(self, pose, front, w, h):
        rf, tf, _ = front
        r, t, _ = pose
        self.rotation = (rf.T @ r).astype("f")
        self.offset = (rf.T @ (t - tf)).astype("f")
        self.shape = (h // 2, w // 2)
        self.previous = None

    def apply(self, points, rgb):
        q = (points - self.offset) @ self.rotation
        h, w = self.shape
        uv = np.rint((q[:, :2] / q[:, 2:] * w + [w - 0.5, h - 0.5]) * 0.5).astype(
            np.int32
        )
        x, y = uv.T
        z = np.zeros((h, w), "f")
        z[y, x] = q[:, 2]
        # Count neighboring samples on the same surface, including diagonals.
        pad = cv2.copyMakeBorder(z, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
        support = np.zeros_like(z, dtype="uint8")
        tol = 0.005 + 0.036 * z
        for j in range(3):
            for i in range(3):
                support += cv2.absdiff(z, pad[j : j + h, i : i + w]) < tol
        keep = (z > 0) & (support >= 4)
        median = cv2.medianBlur(z, 3)
        smooth = np.where(
            (support >= 6) & (np.abs(z - median) < tol), 0.4 * z + 0.6 * median, z
        )
        color = np.zeros((h, w, 3), np.uint8)
        color[y, x] = rgb
        if self.previous is not None:
            prev, prev_out, prev_c = self.previous
            delta = np.abs(z - prev)
            gate = 0.003 + 0.014 * z
            stable = (
                keep
                & (prev_out > 0)
                & (delta < gate)
                & (np.abs(z - prev_out) < gate)
                & (cv2.cvtColor(cv2.absdiff(color, prev_c), cv2.COLOR_RGB2GRAY) < 12)
            )
            smooth = np.where(stable, 0.62 * prev_out + 0.38 * smooth, smooth)
        self.previous = (z, np.where(keep, smooth, 0), color)
        idx = keep[y, x]
        ratio = smooth[y, x][idx] / q[idx, 2]
        return (points[idx] - self.offset) * ratio[:, None] + self.offset, rgb[idx]


def project(pts, w, h):
    uv = pts[:, :2] / np.maximum(pts[:, 2:], 0.001) * (w * 0.5)
    uv[:, 0] += w * 0.5 - 0.25
    uv[:, 1] += h * 0.5 - 0.25
    return np.rint(uv).astype("i").T


class History:
    def __init__(self, pose, ref, w, h):
        r, t, _ = pose
        rf, tf, _ = ref
        self.axes = (rf.T @ r).astype("f")
        self.offset = (rf.T @ (t - tf)).astype("f")
        self.size = w, h
        self.old = None

    def update(self, p, c, step):
        w, h = self.size
        q = (p - self.offset) @ self.axes
        x, y = project(q, w, h)
        z = np.zeros((h, w), "f")
        colors = np.zeros((h, w, 3), "B")
        colors[y, x] = c
        if self.old is not None and len(p):
            old, rgb = self.old
            back = ((p - step[:3, 3]) @ step[:3, :3] - self.offset) @ self.axes
            u, v = project(back, w, h)
            inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            u = u.clip(0, w - 1)
            v = v.clip(0, h - 1)
            residual = old[v, u] - back[:, 2]
            threshold = 0.004 + 0.022 * q[:, 2]
            mask = (
                inside
                & (np.abs(residual) < threshold)
                & (np.max(cv2.absdiff(rgb[v, u], c), axis=1) < 19)
            )
            # Reduce temporal blending for near objects such as hands.
            weight = np.where(q[:, 2] < 0.65, 0.35, 0.74).astype("f")
            shift = np.where(mask, residual * weight, 0)
            p = (p - self.offset) * (1 + shift / q[:, 2])[:, None] + self.offset
            q[:, 2] += shift
        z[y, x] = q[:, 2]
        self.old = z, colors
        return p, z
