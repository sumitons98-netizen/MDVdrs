# Gunicorn auto-loads this file from the repo root, even when Render's start
# command is just "gunicorn app:app" (so it applies without changing any Render
# dashboard setting). The free 0.1-CPU instance needs more than gunicorn's
# default 30s to decode and analyse a video, so we extend the worker timeout.

worker_class = "gthread"   # threads so a long analysis doesn't block health checks
workers = 1                # one worker fits the free tier's memory
threads = 4
timeout = 300              # allow up to 5 min per request (was defaulting to 30s)
graceful_timeout = 300
