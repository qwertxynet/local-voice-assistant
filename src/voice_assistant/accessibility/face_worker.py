"""CPU-only webcam worker; emits JSON lines to its local parent process.

The camera is opened only when this program is launched. Frames and landmarks
are processed in memory and are never written to disk or sent over a network.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import signal
import sys
import time

from .face_input import iris_ratios


def send(data):
    print(json.dumps(data, separators=(',', ':'), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--fps', type=float, default=10.)
    args = parser.parse_args()
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
    except ImportError as exc:
        send({'type': 'error', 'message': f'Camera dependencies are unavailable: {exc}'})
        return 2
    running = True
    def stop(*_):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        send({'type': 'error', 'message': f'Could not open camera {args.camera}.'})
        cap.release()
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    try:
        base = mp.tasks.BaseOptions(model_asset_path=args.model, delegate=mp.tasks.BaseOptions.Delegate.CPU)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base, running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1, output_face_blendshapes=True)
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as model:
            send({'type': 'ready'})
            last_ms = -1
            failures = 0
            while running:
                start = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 10:
                        send({'type': 'error', 'message': 'Camera stopped supplying frames.'})
                        return 2
                    time.sleep(.1)
                    continue
                failures = 0
                frame = cv2.flip(frame, 1)  # preview and coordinates share the same orientation
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                stamp = max(last_ms + 1, int(time.monotonic() * 1000))
                last_ms = stamp
                result = model.detect_for_video(image, stamp)
                packet = {'type': 'frame', 'timestamp': time.monotonic(), 'face': False}
                if result.face_landmarks and len(result.face_landmarks[0]) > 1:
                    landmarks = result.face_landmarks[0]
                    shapes = {c.category_name: float(c.score) for c in (result.face_blendshapes[0] if result.face_blendshapes else [])
                              if c.category_name and math.isfinite(float(c.score))}
                    nose = landmarks[1]
                    head = [float(nose.x), float(nose.y)]
                    if not all(math.isfinite(x) for x in head):
                        head = None
                    gaze = None
                    try:
                        gx, gy, _, _ = iris_ratios(landmarks)
                        gaze = [gx, gy]
                    except (ValueError, IndexError, TypeError):
                        pass  # closed eyes can still produce valid blink blendshapes
                    packet.update(face=True, gaze=gaze, head=head, shapes=shapes)
                ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
                if ok:
                    packet['jpeg'] = base64.b64encode(jpg).decode('ascii')
                send(packet)
                time.sleep(max(0., 1 / max(1., min(args.fps, 15.)) - (time.monotonic() - start)))
    except BrokenPipeError:
        return 0
    except Exception as exc:
        send({'type': 'error', 'message': f'Camera input failed: {type(exc).__name__}: {exc}'})
        return 2
    finally:
        cap.release()
    return 0


if __name__ == '__main__':
    sys.exit(main())
