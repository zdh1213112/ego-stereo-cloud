"""Interactive rectangular ROI in the rectified left image."""

import cv2


def select_region(left):
    import tkinter as tk

    scale = max(1, 768 // left.shape[1])
    preview = cv2.resize(left, None, fx=scale, fy=scale)
    height, width = preview.shape[:2]
    root = tk.Tk()
    root.title("框选区域 | 拖动鼠标，回车确认，C 全图，Esc 退出")
    photo = tk.PhotoImage(
        data=f"P6\n{width} {height}\n255\n".encode() + preview.tobytes(), format="PPM"
    )
    canvas = tk.Canvas(root, width=width, height=height, highlightthickness=0)
    canvas.pack()
    canvas.create_image(0, 0, anchor="nw", image=photo)
    box = canvas.create_rectangle(0, 0, 0, 0, outline="#28ff80", width=2)
    status = tk.Label(
        root, text="拖动鼠标框选区域，按 Enter 或空格确认。按 C 显示全图，Esc 退出。"
    )
    status.pack()
    start = None
    selected = None
    cancelled = True

    def press(event):
        nonlocal start, selected
        start = (event.x, event.y)
        selected = None
        canvas.coords(box, *start, *start)

    def drag(event):
        nonlocal selected
        if start is None:
            return
        x0, x1 = sorted((start[0], max(0, min(event.x, width))))
        y0, y1 = sorted((start[1], max(0, min(event.y, height))))
        canvas.coords(box, x0, y0, x1, y1)
        selected = (x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None

    def confirm(event):
        nonlocal cancelled, selected
        if event.keysym.lower() == "c":
            selected = None
        elif selected is None:
            status.configure(text="请先拖动鼠标画框，或按 C 显示全图。")
            return
        cancelled = False
        root.destroy()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", drag)
    for key in ("Return", "KP_Enter", "space", "c", "C"):
        root.bind("<" + key + ">", confirm)
    root.bind("<Escape>", lambda event: root.destroy())
    root.lift()
    root.mainloop()
    if cancelled:
        raise SystemExit("已取消框选")
    if selected is None:
        return None
    x, y, w, h = selected
    region = (
        x // scale,
        y // scale,
        (x + w - 1) // scale + 1,
        (y + h - 1) // scale + 1,
    )
    print("Replay with --roi", *region, flush=True)
    return region


def region_options(parser, near=0.22, far=3.0):
    parser.add_argument("--near", type=float, default=near)
    parser.add_argument("--far", type=float, default=far)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--select",
        action="store_true",
        help="Draw a rectangle on the first rectified left image",
    )
    group.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Rectified pixel bounds, end exclusive",
    )


def check_region(parser, args, w, h):
    if not (0 < args.near < args.far):
        parser.error("Require 0 < near < far")
    if args.roi:
        x0, y0, x1, y1 = args.roi
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            parser.error(f"ROI must be inside {w} x {h}")
    if args.select and getattr(args, "headless", False):
        parser.error("Use --roi in headless mode")
