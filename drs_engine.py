"""ReviewEye DRS engine — classical computer vision, no ML, CPU-only.

Memory-bounded pipeline (fits a 512 MB free tier)
-------------------------------------------------
1. SCAN pass: stream the whole video one frame at a time, keeping only a tiny
   grayscale thumbnail of the *previous* frame to measure motion. We store just
   a list of motion scores — never the frames — so memory stays flat no matter
   how long or how large the clip is.
2. Find the DELIVERY WINDOW: the ball is in flight for only ~0.5-0.7s, so we
   take the short burst of strongest motion (length-capped).
3. LOAD pass: re-read the video and keep ONLY the window's frames, downscaled.
   That's a few dozen small frames at most.
4. Detect the ball per frame (background subtraction + shape filtering),
   fit its line, and project to the calibrated stump position.

Honest limit: this is a 2D monocular approximation — depth is lost with one
camera, so "hitting the stumps" is inferred from the ball's line, not a true 3D
Hawk-Eye reconstruction. If the ball can't be tracked, it returns INCONCLUSIVE
rather than inventing a verdict.
"""

import base64

import cv2
import numpy as np

# --- tunables (conservative for a 512 MB / 0.1 CPU free tier) --------------
PROC_WIDTH = 360          # width of frames kept for detection
MOTION_WIDTH = 160        # width of thumbnails used only for motion scan
MAX_SCAN_FRAMES = 1500    # safety cap on frames scanned (~25s at 60fps)
MAX_WINDOW_FRAMES = 45    # cap on frames kept in memory for detection
WINDOW_PAD = 3            # frames of padding around the motion burst
MIN_TRACK_POINTS = 6      # fewer good detections than this -> inconclusive
STUMP_ZONE_FRAC = 0.14    # stump width as a fraction of frame width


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


def _scan_motion(path):
    """Pass 1: stream the video, return per-frame motion scores (no frames kept)."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    scores, prev, n = [], None, 0
    while n < MAX_SCAN_FRAMES:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        sh = max(1, int(g.shape[0] * MOTION_WIDTH / g.shape[1]))
        small = cv2.resize(g, (MOTION_WIDTH, sh))
        if prev is not None:
            scores.append(float(cv2.absdiff(small, prev).mean()))
        prev = small
        n += 1
    cap.release()
    return scores, float(fps), n


def _window_from_scores(scores, nframes):
    """Frame range [start, end) of the strongest motion burst, length-capped."""
    m = np.asarray(scores, dtype=np.float64)
    if m.size == 0 or m.max() <= 0:
        c = nframes // 2                      # fallback: middle chunk
        return max(0, c - MAX_WINDOW_FRAMES // 2), min(nframes, c + MAX_WINDOW_FRAMES // 2)
    peak = int(m.argmax())                    # motion between frame `peak` and `peak`+1
    thr = max(m.mean() + m.std(), m.max() * 0.35)
    s = e = peak
    while s > 0 and m[s - 1] > thr:
        s -= 1
    while e < m.size - 1 and m[e + 1] > thr:
        e += 1
    start = max(0, s - WINDOW_PAD)
    end = min(nframes, e + 2 + WINDOW_PAD)    # +1 (score->frame) +1 (exclusive)
    if end - start > MAX_WINDOW_FRAMES:       # clamp around the peak
        c = peak + 1
        start = max(0, c - MAX_WINDOW_FRAMES // 2)
        end = min(nframes, start + MAX_WINDOW_FRAMES)
    return start, end


def _read_window(path, start, end):
    """Pass 2: keep only frames in [start, end), downscaled to PROC_WIDTH."""
    cap = cv2.VideoCapture(path)
    frames, idx = [], 0
    while idx < end:
        ok, f = cap.read()
        if not ok:
            break
        if idx >= start:
            scale = PROC_WIDTH / f.shape[1]
            if scale < 1.0:
                f = cv2.resize(f, (PROC_WIDTH, int(f.shape[0] * scale)))
            frames.append(f)
        idx += 1
    cap.release()
    return frames


def _detect_ball(fgmask, frame_area):
    """Best ball-like blob in a foreground mask, or None."""
    cnts, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < frame_area * 2e-5 or area > frame_area * 1.5e-2:
            continue
        perim = cv2.arcLength(c, True)
        if perim <= 0:
            continue
        circularity = 4 * np.pi * area / (perim * perim)
        if circularity < 0.55:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        score = circularity * area
        if score > best_score:
            best_score, best = score, (float(x), float(y), float(r), circularity)
    return best


def analyze(video_path, stump_frac=0.5):
    """stump_frac: horizontal stump position as a fraction of frame width
    (0=left, 1=right). Defaults to mid-frame if not calibrated."""
    stump_frac = min(0.95, max(0.05, float(stump_frac)))

    scores, fps, nframes = _scan_motion(video_path)
    if nframes < 8:
        return _inconclusive("Couldn't read enough frames — is it a valid video?")
    duration = nframes / fps

    start, end = _window_from_scores(scores, nframes)
    seg = _read_window(video_path, start, end)
    if len(seg) < 6:
        return _inconclusive("No clear delivery motion found in the clip.")

    seg_gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in seg]
    h, w = seg[0].shape[:2]
    frame_area = float(h * w)

    # Static background = median of the window (ball/bowler move, pitch doesn't).
    background = np.median(np.stack(seg_gray), axis=0).astype(np.uint8)

    track = []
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
    order = np.argsort([t[0] for t in track])
    xs, ys = pts[order, 0], pts[order, 1]

    prog = np.linspace(0, 1, len(xs))
    xa, xb = np.polyfit(prog, xs, 1)
    residual = float(np.std(xs - (xa * prog + xb)))

    proj_x = xa * 1.15 + xb
    stump_center = w * stump_frac
    half_zone = w * STUMP_ZONE_FRAC / 2.0

    if abs(proj_x - stump_center) <= half_zone:
        decision, line = "HITTING", "Projected to hit the stumps"
    elif proj_x < stump_center:
        decision, line = "MISSING", "Projected to miss — off side"
    else:
        decision, line = "MISSING", "Projected to miss — leg side"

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
    cv2.rectangle(frame, (int(stump_center - half_zone), 0),
                  (int(stump_center + half_zone), h - 1), (80, 80, 80), 1)
    for i in range(1, len(xs)):
        cv2.line(frame, (int(xs[i - 1]), int(ys[i - 1])),
                 (int(xs[i]), int(ys[i])), (0, 220, 255), 2)
    for x, y in zip(xs, ys):
        cv2.circle(frame, (int(x), int(y)), 3, (0, 160, 255), -1)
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
