"""Preview front stereo and export a selected work volume."""

import argparse
import time
from contextlib import ExitStack
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from . import ROOT
from .capture import geometry, pairs, playback
from .region import check_region, region_options, select_region
from .stereo import full_depth, matcher


def start_recording(args, stack):
    from .recording import begin

    bounds = "_".join(map(str, args.roi)) if args.roi else "full"
    if args.hands:
        bounds = f"hands_{args.margin:g}m"
    base = args.path.name.removesuffix(".xhe.mcap")
    target = (
        args.rrd
        or ROOT
        / "outputs"
        / "selected"
        / f"{base}_roi_{bounds}_z{args.near:g}-{args.far:g}.rrd"
    )
    if args.full_scene and not args.rrd:
        target = ROOT / "outputs/full" / f"{base}_stereo_full.rrd"
    return begin(target, "camera", stack)


def run(args):
    with ExitStack() as stack:
        result = process(args, stack)
    if result:
        tmp, target, count, duration = result
        tmp.replace(target)
        print(f"已保存 {target}，共 {count} 帧，{duration:.3f} 秒", flush=True)


def process(args, stack):

    try:
        import open3d as o3d
    except ModuleNotFoundError as exc:
        if exc.name != "open3d":
            raise
        raise SystemExit(
            "当前环境缺少 Open3D，请在项目根目录执行 python -m pip install -r requirements.txt"
        ) from exc

    cv2.setNumThreads(4)
    raw, maps, K, b = geometry(args.path, (args.width, args.height))
    print(f"{raw} baseline={b * 1000:.3f} mm", flush=True)
    record = not args.no_rrd and (
        args.full_scene
        or args.hands
        or args.select
        or args.roi is not None
        or args.rrd is not None
    )
    if record:
        args.all = True
    tracker = None
    if args.hands:
        from .hands import Hands

        tracker = Hands(args)
    compute = None
    y, x = np.indices((args.height, args.width), dtype=np.float32)
    rays = np.dstack(
        ((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x))
    )
    cloud = o3d.geometry.PointCloud()
    vis = None
    count = skipped = 0
    start = None
    stream = enumerate(pairs(args.path, raw))
    if not args.all:
        stream = playback(stream, Event())
    for index, (left_frame, right_frame) in stream:
        skipped = index - count
        left, right = [
            cv2.remap(frame.to_ndarray(format="rgb24"), *m, cv2.INTER_LINEAR)
            for frame, m in zip((left_frame, right_frame), maps)
        ]
        if not count and args.select:
            args.roi = select_region(left)
        if compute is None:
            if record:
                rr, tmp, target = start_recording(args, stack)
                origin = left_frame.pts
            print("正在加载模型并计算首帧…", flush=True)
            compute = matcher(args)
        disp = compute(left, right)
        z, valid = full_depth(disp, x, K[0, 0] * b)
        if not args.full_scene:
            valid &= (z >= args.near) & (z <= args.far)
        if args.roi:
            x0, y0, x1, y1 = args.roi
            valid &= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        if tracker:
            img = cv2.cvtColor(left, cv2.COLOR_RGB2BGR)
            tracker.update(img, np.where(valid, z, 0), left_frame.pts * 1e-9)
            lo, hi = tracker.volume
            valid &= (z >= lo[2]) & (z <= hi[2])
            for j in (0, 1):
                coord = rays[:, :, j] * z
                valid &= (coord >= lo[j]) & (coord <= hi[j])
        xyz = rays[valid] * z[valid, None]
        if record:
            duration = (left_frame.pts - origin) * 1e-9
            rr.set_time("time", duration=duration)
            if tracker:
                rr.log(
                    "tracking",
                    rr.Image(tracker.overlay(img)[:, :, ::-1].copy()).compress(
                        jpeg_quality=85
                    ),
                )
            rr.log(
                "camera/cloud" if args.full_scene else "camera/roi",
                rr.Points3D(xyz.astype(np.float32), colors=left[valid]),
            )
        cloud.points = o3d.utility.Vector3dVector(xyz)
        cloud.colors = o3d.utility.Vector3dVector(left[valid] / 255.0)
        if not args.headless:
            if vis is None and len(xyz):
                vis = o3d.visualization.Visualizer()
                if not vis.create_window("EGO stereo | metres", 1100, 760):
                    raise RuntimeError("No display. Use --headless")
                vis.get_render_option().point_size = 3
                vis.add_geometry(cloud)
                ctl = vis.get_view_control()
                ctl.set_front([0, 0, -1])
                ctl.set_up([0, -1, 0])
            elif vis is not None:
                vis.update_geometry(cloud)
            elif not count:
                print(
                    "选区内暂无有效点，等待下一帧。可尝试扩大选区或增加 --far。",
                    flush=True,
                )
        if vis is not None:
            if not vis.poll_events():
                if not record:
                    break
                vis.destroy_window()
                vis = None
                args.headless = True
                print("预览已关闭，继续导出剩余帧。Ctrl+C 可中止。", flush=True)
            else:
                vis.update_renderer()
        count += 1
        if count == 1 and args.save:
            args.save.mkdir(exist_ok=True, parents=True)
            if not o3d.io.write_point_cloud(str(args.save / "cloud.ply"), cloud):
                raise RuntimeError("PLY export failed")
            depth = cv2.applyColorMap(
                np.uint8(np.clip(255 * (1 - z / args.far), 0, 255)), cv2.COLORMAP_TURBO
            )
            depth[~valid] = 0
            cv2.imwrite(
                str(args.save / "preview.jpg"), np.hstack([left[:, :, ::-1], depth])
            )
        if start is None:
            start = time.perf_counter()
        if count == 1 or count % 60 == 0 or count == args.frames:
            elapsed = time.perf_counter() - start
            print(
                f"{count=} {skipped=} points={len(xyz)} sync_us={abs(left_frame.pts - right_frame.pts) / 1000:.1f} "
                f"fps={(count - 1) / max(elapsed, 1e-6):.2f}",
                flush=True,
            )
        if count == args.frames:
            break
    if not args.all:
        stream.close()
    if vis:
        vis.destroy_window()
    if not count:
        raise RuntimeError("No synchronized stereo pairs")
    if record:
        return tmp, target, count, duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--backend", choices=["ffs", "sgbm"], default="ffs")
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--iters", type=int, default=3)
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--rrd",
        type=Path,
        help="Save every pair to this RRD (automatic with --select or --roi)",
    )
    output.add_argument(
        "--no-rrd",
        action="store_true",
        help="Preview only, without automatic ROI recording",
    )
    from .hands import hand_options

    parser.add_argument(
        "--full-scene",
        action="store_true",
        help="All valid scene points without hand tracking or range cropping",
    )
    hand_options(parser)
    parser.add_argument(
        "--hands",
        action="store_true",
        help="Follow the hands and save the working volume to RRD",
    )
    region_options(parser, None, None)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument(
        "--save", type=Path, help="Save the first cloud and preview here"
    )
    parser.add_argument(
        "--all", action="store_true", help="Process every pair without pacing"
    )
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if any(n % 32 or n < 128 for n in (args.width, args.height)):
        parser.error("Use dimensions >=128 divisible by 32")
    if args.full_scene and (
        args.select
        or args.roi
        or args.hands
        or args.near is not None
        or args.far is not None
    ):
        parser.error(
            "Use --full-scene without --select, --roi, --hands, --near or --far"
        )
    if args.hands and (args.roi or args.select):
        parser.error("Use --hands without a fixed ROI")
    if args.near is None:
        args.near = 0.15 if args.hands else 0.22
    if args.far is None:
        args.far = 1.35 if args.hands else 3.0
    check_region(parser, args, args.width, args.height)
    run(args)
