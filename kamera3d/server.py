"""Lokaler Server für die Kamera-3D-App.

Der Browser holt sich das Kamerabild, schickt jeden Frame als rohe RGB-Bytes
hierher, das KI-Backend macht daraus Geometrie, und der Server schickt die
Punktwolke (live + Kartendelta) zurück. Bewusst nur mit der Standardbibliothek
gebaut, damit die App auch ohne Zusatzpakete startet.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .backends import Frame, ReconstructionBackend
from .mapping import VoxelMap, transform_points, unproject

STATIC_DIR = Path(__file__).parent / "static"
MAX_BODY = 32 * 1024 * 1024


@dataclass
class Settings:
    voxel_size: float = 0.03
    max_points: int = 600_000
    min_depth: float = 0.05
    max_depth: float = 20.0
    stride: int = 1
    delta_limit: int = 40_000


class Session:
    """Zustand einer laufenden Aufnahme: Backend, Karte, Statistik."""

    def __init__(self, backend: ReconstructionBackend, settings: Settings):
        self.backend = backend
        self.settings = settings
        self.map = VoxelMap(settings.voxel_size, settings.max_points)
        self.lock = threading.Lock()
        self.frames = 0
        self.last_ms = 0.0
        self.last_pose = None
        self.started = time.time()

    def reset(self) -> None:
        with self.lock:
            self.map.clear()
            self.backend.reset()
            self.frames = 0
            self.last_pose = None
            self.started = time.time()

    def process(self, frame: Frame, *, accumulate: bool, stride: int,
                scale: float) -> dict:
        settings = self.settings
        t0 = time.perf_counter()
        result = self.backend.process(frame)
        self.frames += 1

        if result.points is not None:
            positions = transform_points(result.points, result.pose)
            colors = bytes(result.colors or b"")
        else:
            positions, colors = unproject(
                result.depth,
                result.width or frame.width,
                result.height or frame.height,
                result.intrinsics or frame.intrinsics(),
                frame.rgb,
                stride=stride,
                min_depth=settings.min_depth,
                max_depth=settings.max_depth,
                pose=result.pose,
                scale=scale,
            )

        added = self.map.add(positions, colors) if accumulate else 0
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.last_pose = result.pose

        return {
            "positions": positions,
            "colors": colors,
            "added": added,
            "pose": result.pose,
            "info": result.info,
        }


class Handler(BaseHTTPRequestHandler):
    server_version = "kamera3d"
    session: Session  # wird in serve() gesetzt

    # -- Routing ---------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - von BaseHTTPRequestHandler vorgegeben
        route = urlparse(self.path)
        path = route.path
        query = parse_qs(route.query)

        if path in ("/", "/index.html"):
            return self._send_static("index.html")
        if path.startswith("/static/"):
            return self._send_static(path[len("/static/"):])
        if path == "/api/status":
            return self._send_json(self._status())
        if path == "/api/map":
            return self._send_json(self._map_delta(int(_first(query, "since", 0))))
        if path == "/api/export.ply":
            return self._send_download(self.session.map.to_ply(), "modell.ply",
                                       "application/octet-stream")
        if path == "/api/export.obj":
            return self._send_download(self.session.map.to_obj(), "modell.obj",
                                       "text/plain; charset=utf-8")
        self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        route = urlparse(self.path)
        query = parse_qs(route.query)

        if route.path == "/api/reset":
            self.session.reset()
            return self._send_json({"ok": True, **self._status()})
        if route.path == "/api/frame":
            return self._handle_frame(query)
        self._send_json({"error": "not found"}, status=404)

    # -- Endpunkte -------------------------------------------------------
    def _handle_frame(self, query: dict) -> None:
        width = int(_first(query, "w", 0))
        height = int(_first(query, "h", 0))
        length = int(self.headers.get("Content-Length") or 0)

        if width <= 0 or height <= 0 or length <= 0 or length > MAX_BODY:
            return self._send_json({"error": "ungültige Frame-Parameter"}, status=400)
        expected = width * height * 3
        if length != expected:
            return self._send_json(
                {"error": f"Body hat {length} Bytes, erwartet {expected} (RGB)"},
                status=400,
            )

        body = self._read_exact(length)
        session = self.session

        # Ein Frame zur Zeit: Modelle sind nicht threadsicher, und ein Rückstau
        # bringt bei Live-Betrieb nichts -- lieber den Frame verwerfen.
        if not session.lock.acquire(blocking=False):
            return self._send_json({"busy": True}, status=200)
        try:
            frame = Frame(
                rgb=body,
                width=width,
                height=height,
                index=session.frames,
                fov_deg=float(_first(query, "fov", 60.0)),
                timestamp=time.time(),
            )
            out = session.process(
                frame,
                accumulate=_first(query, "accumulate", "0") in ("1", "true"),
                stride=max(1, int(_first(query, "stride", session.settings.stride))),
                scale=float(_first(query, "scale", 1.0)),
            )
            delta = self._map_delta(int(_first(query, "since", 0)))
        except Exception as exc:  # noqa: BLE001 - Fehler an die UI durchreichen
            self.log_error("Frameverarbeitung fehlgeschlagen: %s", exc)
            return self._send_json({"error": str(exc)}, status=500)
        finally:
            session.lock.release()

        self._send_json({
            "ok": True,
            "live": {
                "positions": _b64(out["positions"]),
                "colors": _b64(out["colors"]),
                "count": len(out["positions"]) // 12,
            },
            "map": delta,
            "pose": out["pose"],
            "added": out["added"],
            "ms": round(session.last_ms, 1),
            "frames": session.frames,
            "info": out["info"],
        })

    def _map_delta(self, since: int) -> dict:
        positions, colors, seq = self.session.map.delta(
            since, self.session.settings.delta_limit
        )
        return {
            "positions": _b64(positions),
            "colors": _b64(colors),
            "count": len(positions) // 12,
            "seq": seq,
            "total": len(self.session.map),
            "dropped": self.session.map.dropped,
        }

    def _status(self) -> dict:
        session = self.session
        return {
            "backend": session.backend.status(),
            "settings": vars(session.settings),
            "frames": session.frames,
            "points": len(session.map),
            "last_ms": round(session.last_ms, 1),
            "uptime": round(time.time() - session.started, 1),
        }

    # -- HTTP-Hilfen -----------------------------------------------------
    def _read_exact(self, length: int) -> bytes:
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        self._send_bytes(json.dumps(payload).encode("utf-8"),
                         "application/json; charset=utf-8", status)

    def _send_static(self, relative: str) -> None:
        target = (STATIC_DIR / relative).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            return self._send_json({"error": "not found"}, status=404)
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        self._send_bytes(target.read_bytes(), ctype)

    def _send_download(self, data: bytes, filename: str, ctype: str) -> None:
        self._send_bytes(data, ctype, extra={
            "Content-Disposition": f'attachment; filename="{filename}"'
        })

    def _send_bytes(self, data: bytes, ctype: str, status: int = 200,
                    extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Browser hat abgebrochen -- kein Grund für einen Traceback.

    def log_message(self, fmt: str, *args) -> None:
        if self.path.startswith("/api/frame"):
            return  # sonst flutet jeder Frame das Log
        super().log_message(fmt, *args)


def _first(query: dict, key: str, default):
    values = query.get(key)
    return values[0] if values else default


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def serve(backend: ReconstructionBackend, host: str = "127.0.0.1", port: int = 8000,
          settings: Settings | None = None) -> None:
    session = Session(backend, settings or Settings())
    handler = type("BoundHandler", (Handler,), {"session": session})
    httpd = ThreadingHTTPServer((host, port), handler)

    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    print(f"[kamera3d] Backend: {backend.name} -- {backend.description}")
    print(f"[kamera3d] App läuft auf http://{shown}:{port}")
    print("[kamera3d] Beenden mit Strg+C")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[kamera3d] Beendet.")
    finally:
        httpd.server_close()
