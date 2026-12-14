# ReviewEye — Instant Cricket DRS (MVP)

A public, no-login web app. A user uploads a short clip of a delivery and gets
a DRS-style call — **HITTING** / **MISSING** the stumps — in seconds. Nothing
is stored: the video is processed in a temp file and deleted immediately.

- No accounts, no database, no saved files → genuinely free to host
- CPU-only classical computer vision (no PyTorch/YOLO, no GPU)
- 20-second upload cap; the engine auto-finds the ~2s delivery window and only
  tracks that, so processing time stays flat regardless of clip length
- Returns an **INCONCLUSIVE** result when it can't track the ball reliably,
  rather than inventing a decision

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py            # http://localhost:5000
```

## Deploy free (Render)

1. Push this folder to a GitHub repo.
2. On Render: **New → Blueprint**, pick the repo. `render.yaml` sets up a free
   web service (installs deps, starts gunicorn). No credit card.
3. Open the generated `…onrender.com` URL — it's public.

Free-tier notes: the service sleeps after 15 min idle (first visit after sleep
waits ~30–60s to wake), and the disk is ephemeral — fine here, since we store
nothing. To avoid cold starts, add a free uptime pinger hitting `/` every
~10 min.

Config via env vars (optional): `MAX_SECONDS` (default 20), `MAX_UPLOAD_MB`
(default 40).

## How the engine works (`drs_engine.py`)

1. **Read frames** (hard-capped so a free CPU can't be swamped), downscaled.
2. **Delivery window** — find the short burst of strong motion (the ball in
   flight) and process only that slice.
3. **Ball detection** — median-background subtraction + shape filtering
   (size + circularity) to find the ball blob per frame.
4. **Track & project** — fit the ball's line and extend it to the stump zone.
5. **Verdict** — HITTING if the projected point falls within the stump zone,
   else MISSING (off/leg), with a confidence from tracked-point count and fit
   quality. Annotated frame returned inline as base64.

### Honest accuracy note
This is a **2D monocular approximation**. One normal-speed camera has no depth,
so the stump line is inferred from the ball's path in the frame — not a true 3D
Hawk-Eye reconstruction, and the stumps are currently assumed mid-frame. It's a
credible indicator, not an official DRS call. The realistic upgrade path:
let the user mark the stumps/crease once (or detect them) to calibrate, and
add a fine-tuned YOLO ball detector for robustness on messy footage.

## Tested
`drs_engine.analyze()` and the upload flow were validated on synthetic
deliveries: a straight ball → HITTING, a ball drifting off → MISSING, and a
ball-less clip → INCONCLUSIVE.
