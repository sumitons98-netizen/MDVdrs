import os
import tempfile

import cv2
from flask import Flask, render_template, request

from drs_engine import analyze

app = Flask(__name__)

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "40"))
MAX_SECONDS = int(os.environ.get("MAX_SECONDS", "20"))
ALLOWED = {"mp4", "mov", "avi", "mkv", "webm"}

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


def _ext_ok(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in ALLOWED


def _duration_seconds(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return (n / fps) if fps > 0 else None


@app.route("/")
def index():
    return render_template("index.html", max_seconds=MAX_SECONDS,
                           max_mb=MAX_UPLOAD_MB)


@app.route("/analyze", methods=["POST"])
def analyze_route():
    file = request.files.get("video")
    if not file or file.filename == "":
        return render_template("index.html", error="Please choose a video file.",
                               max_seconds=MAX_SECONDS, max_mb=MAX_UPLOAD_MB), 400
    if not _ext_ok(file.filename):
        return render_template("index.html",
                               error="Use mp4, mov, avi, mkv or webm.",
                               max_seconds=MAX_SECONDS, max_mb=MAX_UPLOAD_MB), 400

    # Save to a temp file, analyse, then always delete it (process-and-discard).
    fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(file.filename)[1])
    os.close(fd)
    try:
        file.save(tmp)

        dur = _duration_seconds(tmp)
        if dur is None:
            return render_template("index.html",
                                   error="That file doesn't look like a readable video.",
                                   max_seconds=MAX_SECONDS, max_mb=MAX_UPLOAD_MB), 400
        if dur > MAX_SECONDS + 1:
            return render_template(
                "index.html",
                error=f"Clip is {dur:.0f}s — please trim to {MAX_SECONDS}s or less "
                      "(just the delivery).",
                max_seconds=MAX_SECONDS, max_mb=MAX_UPLOAD_MB), 400

        result = analyze(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass

    return render_template("result.html", r=result)


@app.errorhandler(413)
def too_large(_e):
    return render_template("index.html",
                           error=f"File too large — keep it under {MAX_UPLOAD_MB} MB.",
                           max_seconds=MAX_SECONDS, max_mb=MAX_UPLOAD_MB), 413


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
