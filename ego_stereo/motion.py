"""Local pose estimation from background features in 768x512 front images."""

import cv2
import numpy as np

K = np.array([[384.0, 0, 383.5], [0, 384.0, 255.5], [0, 0, 1.0]])


def motion(prev, gray, z):
    mask = np.uint8((z > 0.48) & (z < 2.9))
    mask[175:, 150:610] = 0
    corners = cv2.goodFeaturesToTrack(prev, 320, 0.006, 10, mask=mask)
    if corners is None or len(corners) < 22:
        return None
    uv = corners.reshape(-1, 2)
    q, status, err = cv2.calcOpticalFlowPyrLK(
        prev, gray, uv, None, winSize=(17, 17), maxLevel=3
    )
    ok = (status.ravel() > 0) & (err.ravel() < 18)
    if ok.sum() < 20:
        return None
    x, y = uv[ok].astype(int).T
    xyz = np.column_stack(((uv[ok] - K[:2, 2]) / 384, np.ones(len(x)))) * z[y, x, None]
    good, r, t, ids = cv2.solvePnPRansac(
        xyz,
        q[ok],
        K,
        None,
        iterationsCount=80,
        reprojectionError=1.8,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not good or len(ids) < max(16, len(x) * 0.45):
        return None
    selected = ids.ravel()
    if np.ptp(x[selected]) < 180 or np.ptp(y[selected]) < 80:
        return None
    r, t = cv2.solvePnPRefineLM(xyz[selected], q[ok][selected], K, None, r, t)
    if np.linalg.norm(r) > 0.07 or np.linalg.norm(t) > 0.05:
        return None
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(r)[0]
    pose[:3, 3] = t.ravel()
    return pose


def stabilized(stream):
    """Apply centered Gaussian pose smoothing with 20 frames of lookahead."""
    from collections import deque

    from scipy.ndimage import gaussian_filter1d

    poses = deque(maxlen=41)
    queue = deque()
    world = np.eye(4)

    def emit():
        index = len(poses) - len(queue)
        average = gaussian_filter1d(np.stack(poses), 5, axis=0, mode="nearest")[index]
        u, _, vt = np.linalg.svd(average[:3, :3])
        average[:3, :3] = u @ vt
        A = (np.linalg.inv(average) @ poses[index]).astype("f")
        t, pts, colors, preview = queue.popleft()
        return t, pts @ A[:3, :3].T + A[:3, 3], colors, preview

    for step, frame in stream:
        world = world @ np.linalg.inv(step)
        poses.append(world)
        queue.append(frame)
        if len(queue) > 20:
            yield emit()
    while queue:
        yield emit()
