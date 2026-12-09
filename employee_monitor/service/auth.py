"""Optional API key: set MONITOR_API_KEY to require it on every request."""
import os
import secrets

from fastapi import HTTPException, Request


def require_key(request: Request):
    key = os.environ.get("MONITOR_API_KEY")
    if not key:
        return
    # header for API clients; ?key= because a browser <img>/MJPEG view cannot send headers
    given = request.headers.get("x-api-key") or request.query_params.get("key") or ""
    if not secrets.compare_digest(given, key):
        raise HTTPException(401, "Wrong or missing API key")
