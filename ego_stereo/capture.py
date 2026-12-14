"""H.264 decoding, synchronization and fisheye calibration."""

import time
from threading import Condition, Thread

import av
import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.spatial.transform import Rotation

BASE = ["/camera/head/front_" + side for side in ("left", "right")]
VIDEO = [name + "/video" for name in BASE]


def messages(path, topics):
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, _, data in reader.iter_decoded_messages(topics=topics):
            yield channel.topic, data


def geometry(path, size, cameras=BASE, *, with_pose=False):
    topics = [name + "/calibration" for name in cameras] + ["/tf_static"]
    info = dict(messages(path, topics))
    left, right, tf = [info[t] for t in topics]
    poses = {p.child_frame_id: p for p in tf.transforms}
    a, b = [poses[c.frame_id] for c in (left, right)]
    if a.parent_frame_id != b.parent_frame_id:
        raise ValueError("Camera transforms need a common parent")

    def pose(p):
        q, t = p.rotation, p.translation
        return Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), np.array(
            [t.x, t.y, t.z]
        )

    ra, ta = pose(a)
    rb, tb = pose(b)
    R, T = rb.T @ ra, rb.T @ (ta - tb)
    raw = left.width, left.height
    params = []
    for c in (left, right):
        if c.distortion_model != "kannala_brandt" or (c.width, c.height) != raw:
            raise ValueError("Expected equal-size KB cameras")
        params.append((np.array(c.K).reshape(3, 3), np.array(c.D)))
    r1, r2, _, p2, _ = cv2.fisheye.stereoRectify(
        *params[0], *params[1], raw, R, T, flags=cv2.CALIB_ZERO_DISPARITY
    )
    if p2[0, 3] >= 0:
        raise ValueError("Expected horizontal left-right stereo")
    w, h = size
    f = w / 2
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    maps = [
        cv2.fisheye.initUndistortRectifyMap(k, d, r, K, size, cv2.CV_16SC2)
        for (k, d), r in zip(params, (r1, r2))
    ]
    result = raw, maps, K, np.linalg.norm(T)
    if with_pose:
        return result, (ra @ r1.T, ta, a.parent_frame_id)
    return result


def pairs(path, raw, topics=VIDEO):
    codecs = [av.CodecContext.create("h264", "r") for _ in topics]
    for codec in codecs:
        codec.thread_count = 4
        codec.thread_type = "SLICE"
    pending = [None] * len(topics)

    def accept(i, frame):
        if (frame.width, frame.height) != raw or frame.pts is None:
            raise ValueError("Invalid frame dimensions or missing timestamp")
        pending[i] = frame
        if all(f is not None for f in pending):
            times = [f.pts for f in pending]
            if max(times) - min(times) <= 1_000_000:
                result = tuple(pending)
                pending[:] = [None] * len(topics)
                yield result
            else:
                pending[times.index(min(times))] = None

    for topic, msg in messages(path, topics):
        i = topics.index(topic)
        if msg.format != "h264":
            raise ValueError(msg.format)
        packet = av.Packet(msg.data)
        packet.pts = msg.timestamp.ToNanoseconds()
        for frame in codecs[i].decode(packet):
            yield from accept(i, frame)
    for i, codec in enumerate(codecs):
        for frame in codec.decode(None):
            yield from accept(i, frame)


def playback(source, stop):
    """Start the recording clock after first inference. Keep just the latest pair."""
    first = next(source, None)
    if first is None:
        return
    yield first
    ready = Condition()
    latest = None
    finished = False
    errors = []

    def decode():
        nonlocal latest, finished
        try:
            clock = time.perf_counter()
            origin = first[1][0].pts
            for pair in source:
                delay = (pair[1][0].pts - origin) * 1e-9 - (time.perf_counter() - clock)
                if stop.wait(max(0, delay)):
                    break
                with ready:
                    latest = pair
                    ready.notify()
        except Exception as exc:
            errors.append(exc)
        finally:
            with ready:
                finished = True
                ready.notify()

    worker = Thread(target=decode, daemon=True)
    worker.start()
    try:
        while True:
            with ready:
                ready.wait_for(lambda: latest is not None or finished)
                if latest is None:
                    break
                pair, latest = latest, None
            yield pair
        if errors:
            raise errors[0]
    finally:
        stop.set()
        worker.join()
