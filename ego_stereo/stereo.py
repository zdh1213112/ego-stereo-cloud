"""Disparity estimation for rectified RGB pairs."""

import cv2
import numpy as np

from .models import FFS, verify


def matcher(args):
    if args.backend == "sgbm":
        stereo = cv2.StereoSGBM_create(
            0,
            getattr(args, "max_disp", 96),
            5,
            P1=200,
            P2=800,
            uniquenessRatio=10,
            speckleWindowSize=60,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

        def compute(left, right):
            return (
                stereo.compute(
                    *[cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (left, right)]
                )
                / 16.0
            )

        return compute
    import torch
    from Utils import AMP_DTYPE

    model = (
        torch.load(
            verify(FFS),
            map_location="cpu",
            weights_only=False,
        )
        .cuda()
        .eval()
    )
    model.args.max_disp = getattr(args, "max_disp", 96)
    model.args.valid_iters = args.iters

    @torch.inference_mode()
    def compute(left, right):
        x = (
            torch.as_tensor(np.stack([left, right]), device="cuda")
            .float()
            .permute(0, 3, 1, 2)
        )
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            d = model.forward(
                x[:1],
                x[1:],
                iters=args.iters,
                test_mode=True,
                optimize_build_volume="pytorch1",
            )
        return d.float().cpu().numpy().reshape(left.shape[:2])

    return compute


def full_depth(disparity, x, fb):
    """Return positive finite depth for all geometrically valid correspondences."""
    valid = np.isfinite(disparity) & (disparity > 0) & (disparity <= x)
    depth = np.zeros_like(disparity, dtype=np.float32)
    with np.errstate(over="ignore"):
        np.divide(float(fb), disparity, where=valid, out=depth)
    valid &= np.isfinite(depth) & (depth > 0)
    depth[~valid] = 0
    return depth, valid
