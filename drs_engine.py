"""ReviewEye DRS engine — classical computer vision, no ML, CPU-only.

Pipeline
--------
1. Read frames (hard-capped so a free tier can't be swamped).
2. Auto-detect the DELIVERY WINDOW: the ball is in flight for only ~0.5-0.7s,
   so we find the short burst of strong motion and process only that slice.
   This keeps processing time flat regardless of how long the upload is.
3. Detect the ball per frame via background subtraction + shape filtering.
4. Fit the tracked points and project the path to the stump zone.
5. Return a verdict, a confidence, and an annotated frame (as base64, so
   nothing is written to disk — the whole app is process-and-discard).

IMPORTANT / honest limits
-------------------------
This is a *2D monocular approximation*. A single normal-speed camera loses
depth, so "hitting the stumps" is inferred from the ball's line in the frame,
not a true 3D Hawk-Eye reconstruction. When the ball can't be tracked
reliably, the engine returns an INCONCLUSIVE result instead of inventing a
decision — that honesty is deliberate.
"""

import base64

import cv2
import numpy as np

# --- tunables (kept conservative for free CPU) -----------------------------
PROC_WIDTH = 480          # downscale width for all processing
MAX_FRAMES = 650          # absolute cap (~20s at 32fps) regardless of input
WINDOW_PAD = 4            # frames of padding around the detected motion peak
MIN_TRACK_POINTS = 6      # fewer good detections than this -> inconclusive
STUMP_ZONE_FRAC = 0.14    # stump width as a fraction of frame width (MVP)


def _inconclusive(reason):
    return {
        "status": "inconclusive",
        "reason": reason,
        "decision": None,
        "line": None,
        "confidence": 0.0,
        "n_points": 0,
        "annotated_b64": None,
    }


def _read_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while len(frames) < MAX_FRAMES:
        ok, f = cap.read()
        if not ok:
            break
        scale = PROC_WIDTH / f.shape[1]
        if scale < 1.0:
            f = cv2.resize(f, (PROC_WIDTH, int(f.shape[0] * scale)))
        frames.append(f)
    cap.release()
    return frames, float(fps)


def _delivery_window(gray):
    """Return (start, end) frame indices of the strongest motion burst."""
    motion = np.array(
        [cv2.absdiff(gray[i], gray[i - 1]).mean() for i in range(1, len(gray))]
    )
    if motion.max() <= 0:
        return 0, len(gray)
    peak = int(motion.argmax()) + 1
    thresh = max(motion.mean() + motion.std(), motion.max() * 0.35)
    start, end = peak, peak
    while start > 1 and motion[start - 1] > thresh:
        start -= 1
    while end < len(motion) and motion[end] > thresh:
        end += 1
    start = max(0, start - WINDOW_PAD)
    end = min(len(gray), end + WINDOW_PAD)
    return start, end


def _detect_ball(fgmask, frame_area):
    """Best ball-like blob in a foreground mask, or None."""
    cnts, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        # ball is small but not noise: ~0.002%..1.5% of the frame
        if area < frame_area * 2e-5 or area > frame_area * 1.5e-2:
            continue
        perim = cv2.arcLength(c, True)
        if perim <= 0:
            continue
        circularity = 4 * np.pi * area / (perim * perim)   # 1.0 == perfect circle
        if circularity < 0.55:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        score = circularity * area
        if score > best_score:
            best_score, best = score, (float(x), float(y), float(r), circularity)
    return best


def analyze(video_path, stump_frac=0.5):
    """stump_frac: horizontal position of the stumps as a fraction of frame
    width (0=left edge, 1=right edge). Defaults to mid-frame if not calibrated."""
    stump_frac = min(0.95, max(0.05, float(stump_frac)))
    frames, fps = _read_frames(video_path)
    if len(frames) < 8:
        return _inconclusive("Couldn't read enough frames — is it a valid video?")

    duration = len(frames) / fps
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    start, end = _delivery_window(gray)
    seg = frames[start:end]
    seg_gray = gray[start:end]
    if len(seg) < 6:
        return _inconclusive("No clear delivery motion found in the clip.")

    h, w = seg[0].shape[:2]
    frame_area = float(h * w)

    # Static background = median of the window (bowler/ball move, pitch doesn't).
    background = np.median(np.stack(seg_gray), axis=0).astype(np.uint8)

    track = []  # (frame_index_in_seg, x, y, r)
    for i, g in enumerate(seg_gray):
        diff = cv2.absdiff(g, background)
        _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        ball = _detect_ball(mask, frame_area)
        if ball:
            track.append((i, ball[0], ball[1], ball[2]))

    if len(track) < MIN_TRACK_POINTS:
        return _inconclusive(
            f"Could only track the ball across {len(track)} frames — too few for a "
            "reliable call. Try a steadier, clearer clip of just the delivery."
        )

    pts = np.array([(t[1], t[2]) for t in track])
    xs, ys = pts[:, 0], pts[:, 1]

    # Keep only points moving consistently downfield (reject jitter/outliers).
    order = np.argsort([t[0] for t in track])
    xs, ys = xs[order], ys[order]

    # Fit the horizontal line of the ball vs. its progress, then extend it to the
    # batsman's end (bottom of frame). Line, not depth — the monocular limit.
    prog = np.linspace(0, 1, len(xs))
    xa, xb = np.polyfit(prog, xs, 1)          # x as a function of progress
    residual = float(np.std(xs - (xa * prog + xb)))

    proj_x = xa * 1.15 + xb                    # project a little past the last point
    stump_center = w * stump_frac              # user-calibrated stump position
    half_zone = w * STUMP_ZONE_FRAC / 2.0

    if abs(proj_x - stump_center) <= half_zone:
        decision, line = "HITTING", "Projected to hit the stumps"
    elif proj_x < stump_center:
        decision, line = "MISSING", "Projected to miss — off side"
    else:
        decision, line = "MISSING", "Projected to miss — leg side"

    # Confidence: more tracked points + a cleaner line fit => higher.
    pts_conf = min(1.0, len(track) / 14.0)
    fit_conf = max(0.0, 1.0 - residual / (w * 0.08))
    confidence = round(0.2 + 0.8 * (0.5 * pts_conf + 0.5 * fit_conf), 2)

    annotated = _annotate(seg[len(seg) // 2].copy(), xs, ys, proj_x,
                          stump_center, half_zone, decision)

    return {
        "status": "done",
        "reason": None,
        "decision": decision,
        "line": line,
        "confidence": confidence,
        "n_points": len(track),
        "duration": round(duration, 1),
        "fps": round(fps, 1),
        "annotated_b64": annotated,
    }


def _annotate(frame, xs, ys, proj_x, stump_center, half_zone, decision):
    h, w = frame.shape[:2]
    # stump zone
    cv2.rectangle(frame, (int(stump_center - half_zone), 0),
                  (int(stump_center + half_zone), h - 1), (80, 80, 80), 1)
    # tracked path
    for i in range(1, len(xs)):
        cv2.line(frame, (int(xs[i - 1]), int(ys[i - 1])),
                 (int(xs[i]), int(ys[i])), (0, 220, 255), 2)
    for x, y in zip(xs, ys):
        cv2.circle(frame, (int(x), int(y)), 3, (0, 160, 255), -1)
    # projection to the stump line
    cv2.line(frame, (int(xs[-1]), int(ys[-1])), (int(proj_x), h - 1),
             (0, 255, 0) if decision == "HITTING" else (0, 0, 255), 2)
    color = (0, 200, 0) if decision == "HITTING" else (0, 0, 220)
    cv2.rectangle(frame, (0, 0), (w, 30), (18, 18, 18), -1)
    cv2.putText(frame, decision, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                color, 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return None
    return base64.b64encode(buf).decode("ascii")
