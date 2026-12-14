"""Publish only completed Rerun files. Preserve previous runs."""

from pathlib import Path

import rerun as rr


def begin(target: Path, entity, stack):
    if target.suffix.lower() != ".rrd":
        raise ValueError("Expected a .rrd output path")
    target.parent.mkdir(parents=True, exist_ok=True)
    base = target
    number = 1
    while True:
        temp = target.with_suffix(".partial.rrd")
        if not target.exists():
            try:
                temp.touch(exist_ok=False)
                break
            except FileExistsError:
                pass
        number += 1
        target = base.with_name(f"{base.stem}_{number}.rrd")
    rr.init("EGO " + target.stem, strict=True)
    rr.save(str(temp))
    stack.callback(rr.disconnect)
    rr.log(entity, rr.ViewCoordinates.RDF, static=True)
    print(f"逐帧导出，不跳帧。完成后保存至 {target}", flush=True)
    return rr, temp, target
