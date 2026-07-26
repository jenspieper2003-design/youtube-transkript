"""Demo-Backend ohne KI-Modell und ohne externe Abhängigkeiten.

Schätzt eine grobe Pseudo-Tiefe aus Helligkeit und lokalem Kontrast. Das ist
*keine* echte Tiefenschätzung -- es dient nur dazu, dass die App sofort
lauffähig ist (UI, Pipeline, Export testen), auch ohne GPU und ohne
Modell-Downloads. Für echte Ergebnisse `--backend lingbot` verwenden.
"""

from __future__ import annotations

from array import array

from .base import Frame, FrameResult, ReconstructionBackend


class DemoBackend(ReconstructionBackend):
    name = "demo"
    description = "Demo-Heuristik (kein KI-Modell, nur zum Ausprobieren)"
    input_size = (160, 120)

    def __init__(self, near: float = 0.6, far: float = 4.0):
        self.near = near
        self.far = far

    def process(self, frame: Frame) -> FrameResult:
        w, h = frame.width, frame.height
        rgb = frame.rgb

        # Graustufen (ganzzahlig, Rec. 601)
        gray = array("f", bytes(w * h * 4))
        for i in range(w * h):
            j = i * 3
            gray[i] = (rgb[j] * 299 + rgb[j + 1] * 587 + rgb[j + 2] * 114) / 255000.0

        depth = array("f", bytes(w * h * 4))
        span = self.far - self.near
        for y in range(h):
            row = y * w
            # Bildunterkante ist in typischen Handaufnahmen näher an der Kamera.
            vertical = 1.0 - (y / max(h - 1, 1)) * 0.45
            for x in range(w):
                i = row + x
                g = gray[i]
                # Lokaler Kontrast: Kanten deuten auf Struktur/Vordergrund hin.
                left = gray[i - 1] if x > 0 else g
                right = gray[i + 1] if x < w - 1 else g
                up = gray[i - w] if y > 0 else g
                down = gray[i + w] if y < h - 1 else g
                contrast = abs(g - left) + abs(g - right) + abs(g - up) + abs(g - down)
                closeness = 0.55 * g + 0.45 * min(contrast * 2.0, 1.0)
                closeness *= vertical
                depth[i] = self.far - span * max(0.0, min(1.0, closeness))

        return FrameResult(
            depth=depth,
            width=w,
            height=h,
            intrinsics=frame.intrinsics(),
            info={"engine": "demo-heuristik"},
        )
