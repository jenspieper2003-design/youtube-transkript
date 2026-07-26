#!/usr/bin/env python3
"""Startet die Kamera-3D-App.

    python run_kamera3d.py                      # bestes verfügbares Backend
    python run_kamera3d.py --backend demo       # ohne KI, nur zum Ausprobieren
    python run_kamera3d.py --backend lingbot --model-path ./ckpt/lingbot-map.pt

Danach http://localhost:8000 im Browser öffnen und Kamera freigeben.
"""

import argparse
import sys
import webbrowser

from kamera3d.backends import BACKEND_NAMES, create_backend
from kamera3d.server import Settings, serve


def main() -> int:
    parser = argparse.ArgumentParser(description="Live-3D-Modell aus dem Kamerabild")
    parser.add_argument("--backend", default="auto",
                        choices=["auto", *BACKEND_NAMES, "depth"],
                        help="KI-Backend (Standard: auto)")
    parser.add_argument("--model-path", help="Checkpoint für LingBot-Map")
    parser.add_argument("--model-id", help="HuggingFace-ID für das Tiefenmodell")
    parser.add_argument("--device", help="cuda, cpu, mps ... (Standard: automatisch)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--voxel-size", type=float, default=0.03,
                        help="Kantenlänge der Voxel in Metern (Standard: 0.03)")
    parser.add_argument("--max-points", type=int, default=600_000,
                        help="Obergrenze für Punkte im Modell")
    parser.add_argument("--min-depth", type=float, default=0.05)
    parser.add_argument("--max-depth", type=float, default=20.0)
    parser.add_argument("--open", action="store_true", help="Browser automatisch öffnen")
    args = parser.parse_args()

    try:
        backend = create_backend(
            args.backend,
            model_path=args.model_path,
            model_id=args.model_id,
            device=args.device,
        )
    except Exception as exc:  # noqa: BLE001 - saubere Fehlermeldung statt Traceback
        print(f"[kamera3d] Start fehlgeschlagen:\n{exc}", file=sys.stderr)
        return 1

    settings = Settings(
        voxel_size=args.voxel_size,
        max_points=args.max_points,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )

    if args.open:
        host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
        webbrowser.open(f"http://{host}:{args.port}")

    serve(backend, host=args.host, port=args.port, settings=settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
