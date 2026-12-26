"""Keeps the downloads quick.

1. IPv4 addresses first. On some networks IPv6 addresses exist but do not answer. The usual library then
   waits for the full time limit on each of them, a minute per request.
2. At most 5 seconds to connect and 20 seconds of silence, whatever the caller asked for.
3. A site that fails to answer three times in a row is skipped for the rest of the run.
4. The SEC allows ten requests a second. All parts together stay under that.
"""
import socket
import threading
import time
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter

CONNECT, SILENCE, STRIKES = 5, 20, 3
_down, _lock, _last = {}, threading.Lock(), [0.0]


def _ipv4_first(lookup):
    def sorted_lookup(*a, **k):
        return sorted(lookup(*a, **k), key=lambda x: x[0] != socket.AF_INET)
    sorted_lookup.quick = True
    return sorted_lookup


def _limits(timeout):
    c, r = timeout if isinstance(timeout, tuple) else (timeout, timeout)
    return min(c or CONNECT, CONNECT), min(r or SILENCE, SILENCE)


def _careful(send):
    def careful_send(self, request, **k):
        host = urlsplit(request.url).hostname or ""
        if _down.get(host, 0) >= STRIKES:
            raise requests.ConnectionError(f"{host} did not answer {STRIKES} times, skipped")
        if host.endswith("sec.gov"):
            with _lock:
                wait = _last[0] + 0.12 - time.time()
                if wait > 0:
                    time.sleep(wait)
                _last[0] = time.time()
        k["timeout"] = _limits(k.get("timeout"))
        try:
            answer = send(self, request, **k)
        except (requests.ConnectionError, requests.Timeout):
            _down[host] = _down.get(host, 0) + 1
            raise
        _down[host] = 0
        return answer
    careful_send.quick = True
    return careful_send


def install():
    if not hasattr(socket.getaddrinfo, "quick"):
        socket.getaddrinfo = _ipv4_first(socket.getaddrinfo)
    if not hasattr(HTTPAdapter.send, "quick"):
        HTTPAdapter.send = _careful(HTTPAdapter.send)
