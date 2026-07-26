"""Gemeinsame Schnittstelle für alle Rekonstruktions-Backends.

Ein Backend bekommt einen Kameraframe und liefert entweder
  * eine Tiefenkarte (`depth`, ein Wert pro Pixel), oder
  * direkt eine Punktwolke (`points`, xyz pro Punkt).

Der Server kümmert sich um Entzerrung/Projektion, Weltkoordinaten und das
Zusammensetzen der Karte -- Backends bleiben dadurch klein.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Frame:
    """Ein Kamerabild als rohe RGB-Bytes (Länge = width * height * 3)."""

    rgb: bytes
    width: int
    height: int
    index: int = 0
    fov_deg: float = 60.0
    timestamp: float = 0.0

    def intrinsics(self) -> tuple[float, float, float, float]:
        """Näherung der Kameramatrix aus dem horizontalen Blickwinkel."""
        fx = 0.5 * self.width / math.tan(math.radians(self.fov_deg) * 0.5)
        return fx, fx, self.width * 0.5, self.height * 0.5


@dataclass
class FrameResult:
    """Ergebnis eines Backends für genau einen Frame.

    Entweder `depth` (Länge width*height, Werte in Metern, > 0) oder `points`
    (flache xyz-Liste in Kamerakoordinaten) muss gesetzt sein.
    """

    depth: object | None = None
    points: object | None = None
    colors: object | None = None
    width: int = 0
    height: int = 0
    pose: list[float] | None = None  # 4x4 world_from_cam, zeilenweise
    intrinsics: tuple[float, float, float, float] | None = None
    info: dict = field(default_factory=dict)


class ReconstructionBackend:
    """Basisklasse. Backends überschreiben `process` und optional `reset`."""

    name = "base"
    description = "Basis-Backend"
    #: Auflösung, in der der Browser Frames schicken soll.
    input_size = (192, 144)
    #: True, wenn das Backend selbst die Kamerapose schätzt (echtes Tracking).
    tracks_pose = False

    def load(self) -> None:
        """Modell laden. Wird einmalig vor dem ersten Frame aufgerufen."""

    def process(self, frame: Frame) -> FrameResult:
        raise NotImplementedError

    def reset(self) -> None:
        """Internen Zustand (Tracking, Speicher) verwerfen."""

    def status(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_width": self.input_size[0],
            "input_height": self.input_size[1],
            "tracks_pose": self.tracks_pose,
        }


IDENTITY_POSE = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]
