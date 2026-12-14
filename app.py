"""ReviewEye — single-file build (no templates/ or static/ folders needed).

Everything (HTML + CSS) is inlined, so deploying only needs these files at the
repo root: app.py, drs_engine.py, requirements.txt, Procfile.
"""

import os
import tempfile

import cv2
from flask import Flask, render_template_string, request

import traceback

from drs_engine import analyze, _inconclusive

app = Flask(__name__)

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "40"))
MAX_SECONDS = int(os.environ.get("MAX_SECONDS", "20"))
ALLOWED = {"mp4", "mov", "avi", "mkv", "webm"}
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

CSS = """
*{box-sizing:border-box}
body{margin:0;background:#0e1116;color:#e6e9ef;
  font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
a{color:#19c37d;text-decoration:none}a:hover{text-decoration:underline}
.topbar{display:flex;align-items:center;gap:12px;padding:14px 20px;border-bottom:1px solid #262c36}
.brand{font-weight:700;font-size:20px;color:#e6e9ef}.brand span{color:#19c37d}
.tag{font-size:12px;color:#8b94a3;border:1px solid #262c36;padding:2px 8px;border-radius:999px}
.container{max-width:620px;margin:0 auto;padding:26px 20px}
.footer{text-align:center;color:#8b94a3;padding:26px;font-size:13px}
.hero{text-align:center;padding:12px 0 22px}.hero h1{font-size:30px;margin:0 0 10px}
.lede{color:#8b94a3;margin:0 auto;max-width:460px}
.uploader{background:#171b22;border:1px solid #262c36;border-radius:14px;padding:22px;text-align:center}
.uploader input[type=file]{display:block;margin:0 auto 14px;color:#8b94a3;max-width:100%}
.btn{background:#19c37d;color:#06240f;border:0;border-radius:10px;padding:12px 24px;
  font-weight:700;font-size:15px;cursor:pointer}.btn:hover{filter:brightness(1.05)}
.how{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:22px}
.how div{background:#171b22;border:1px solid #262c36;border-radius:12px;padding:14px}
.how strong{display:block;margin-bottom:4px;font-size:14px}.how span{color:#8b94a3;font-size:13px}
.verdict{font-size:30px;font-weight:800;text-align:center;padding:22px;border-radius:14px;
  background:#171b22;border:1px solid #262c36;margin:16px 0}
.verdict .sub{display:block;font-size:15px;font-weight:500;color:#e6e9ef;margin-top:6px}
.verdict .conf{display:block;font-size:13px;font-weight:500;color:#8b94a3;margin-top:4px}
.verdict.hit{box-shadow:inset 0 0 0 2px #19c37d;color:#19c37d}
.verdict.miss{box-shadow:inset 0 0 0 2px #ff5a5a;color:#ff5a5a}
.verdict.inconclusive{box-shadow:inset 0 0 0 2px #ffb020;color:#ffb020}
.verdict.hit .sub,.verdict.miss .sub,.verdict.inconclusive .sub{color:#e6e9ef}
.annotated{width:100%;border-radius:12px;border:1px solid #262c36;margin-bottom:14px}
.facts{list-style:none;padding:0;margin:0 0 10px}
.facts li{display:flex;justify-content:space-between;padding:11px 2px;border-bottom:1px solid #262c36}
.facts span{color:#8b94a3}
.flash{padding:11px 14px;border-radius:10px;margin-bottom:14px;font-size:14px;background:#3a1515;color:#ffbcbc}
.muted{color:#8b94a3}.small{font-size:13px}
@media(max-width:560px){.how{grid-template-columns:1fr}.hero h1{font-size:25px}}
"""

HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ReviewEye · Instant Cricket DRS</title><style>""" + CSS + """</style></head>
<body><header class="topbar"><a class="brand" href="{{ url_for('index') }}">Review<span>Eye</span></a>
<span class="tag">Instant DRS</span></header><main class="container">"""

FOOT = """</main><footer class="footer">Upload a clip of the delivery · verdict in seconds · nothing stored.</footer></body></html>"""

INDEX_BODY = """
<section class="hero"><h1>Is it hitting the stumps?</h1>
<p class="lede">Upload a short clip of the delivery. ReviewEye tracks the ball and gives you the call — no sign-up, nothing saved.</p></section>
{% if error %}<div class="flash">{{ error }}</div>{% endif %}
<form class="uploader" method="post" action="{{ url_for('analyze_route') }}" enctype="multipart/form-data">
<input type="file" id="videofile" name="video" accept="video/*" required>
<div id="calib" style="display:none;margin-top:14px">
  <p class="muted small" style="margin:0 0 8px">Scrub to the moment the ball reaches the stumps, then slide the green line onto the stumps.</p>
  <div id="pvwrap" style="position:relative;max-width:100%;margin:0 auto">
    <video id="preview" playsinline controls muted style="width:100%;border-radius:10px;display:block"></video>
    <div id="stumpline" style="position:absolute;top:0;bottom:0;left:50%;width:2px;background:#19c37d;box-shadow:0 0 6px #19c37d;pointer-events:none"></div>
  </div>
  <input type="range" id="stumpslider" min="0" max="100" value="50" style="width:100%;margin-top:12px">
  <p class="muted small" style="margin:4px 0 0">Stump line position</p>
</div>
<input type="hidden" name="stump_x" id="stump_x" value="0.5">
<button class="btn" type="submit" style="margin-top:14px">Get the DRS call</button>
<p class="muted small">Normal-speed video is fine · up to {{ max_seconds }}s · max {{ max_mb }} MB · just the delivery works best.</p></form>
<script>
(function(){
  var f=document.getElementById('videofile'),c=document.getElementById('calib'),
      v=document.getElementById('preview'),s=document.getElementById('stumpslider'),
      line=document.getElementById('stumpline'),hid=document.getElementById('stump_x');
  function place(){var p=s.value/100;line.style.left=(p*100)+'%';hid.value=p.toFixed(3);}
  f.addEventListener('change',function(){
    if(f.files&&f.files[0]){v.src=URL.createObjectURL(f.files[0]);c.style.display='block';place();}
  });
  s.addEventListener('input',place);
})();
</script>
<section class="how">
<div><strong>1 · Trim</strong><span>Clip just the delivery — run-up to impact.</span></div>
<div><strong>2 · Upload</strong><span>Any normal phone or broadcast clip.</span></div>
<div><strong>3 · Review</strong><span>Tracked path, projected line, verdict.</span></div></section>
"""

RESULT_BODY = """
<a class="muted" href="{{ url_for('index') }}">&larr; Analyse another clip</a>
{% if r.status == 'done' %}
<div class="verdict {{ 'hit' if r.decision == 'HITTING' else 'miss' }}">{{ r.decision }}
<span class="sub">{{ r.line }}</span>
<span class="conf">confidence {{ (r.confidence * 100) | round }}%</span></div>
{% if r.annotated_b64 %}<img class="annotated" src="data:image/jpeg;base64,{{ r.annotated_b64 }}" alt="Tracked ball path">{% endif %}
<ul class="facts">
<li><span>Ball tracked across</span><strong>{{ r.n_points }} frames</strong></li>
<li><span>Clip</span><strong>{{ r.duration }}s @ {{ r.fps }} fps</strong></li></ul>
<p class="muted small">2D monocular estimate — the stump line is approximated from the ball's path, not a full 3D reconstruction. An indicator, not an official DRS call.</p>
{% else %}
<div class="verdict inconclusive">INCONCLUSIVE<span class="sub">{{ r.reason }}</span></div>
<p class="muted">Tip: a steadier clip framed behind the wicket, showing the ball from release to impact, tracks best.</p>
{% endif %}
"""

INDEX_PAGE = HEAD + INDEX_BODY + FOOT
RESULT_PAGE = HEAD + RESULT_BODY + FOOT


def _ext_ok(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in ALLOWED


def _duration_seconds(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return (n / fps) if fps > 0 else None


def _index(error=None, code=200):
    return render_template_string(INDEX_PAGE, error=error,
                                  max_seconds=MAX_SECONDS, max_mb=MAX_UPLOAD_MB), code


@app.route("/")
def index():
    return _index()


@app.route("/analyze", methods=["POST"])
def analyze_route():
    file = request.files.get("video")
    if not file or file.filename == "":
        return _index("Please choose a video file.", 400)
    if not _ext_ok(file.filename):
        return _index("Use mp4, mov, avi, mkv or webm.", 400)

    fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(file.filename)[1])
    os.close(fd)
    try:
        file.save(tmp)
        dur = _duration_seconds(tmp)
        if dur is None:
            return _index("That file doesn't look like a readable video.", 400)
        if dur > MAX_SECONDS + 1:
            return _index(f"Clip is {dur:.0f}s — please trim to {MAX_SECONDS}s or less "
                          "(just the delivery).", 400)
        try:
            stump_frac = float(request.form.get("stump_x", "0.5"))
        except (TypeError, ValueError):
            stump_frac = 0.5
        try:
            result = analyze(tmp, stump_frac=stump_frac)
        except Exception:
            traceback.print_exc()   # shows in Render logs for debugging
            result = _inconclusive("Couldn't process this clip — try a shorter, "
                                   "clearer video of just the delivery.")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass

    return render_template_string(RESULT_PAGE, r=result)


@app.errorhandler(413)
def too_large(_e):
    return _index(f"File too large — keep it under {MAX_UPLOAD_MB} MB.", 413)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
