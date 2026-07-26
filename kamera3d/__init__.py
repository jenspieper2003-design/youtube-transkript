"""kamera3d -- Live-3D-Rekonstruktion aus dem Kamerabild.

Der Browser liefert die Frames, ein KI-Backend (standardmäßig LingBot-Map)
macht daraus Geometrie, und das Ergebnis wird live als Punktwolke gerendert
und als PLY/OBJ exportiert.
"""

from .backends import create_backend
from .server import Settings, serve

__all__ = ["Settings", "create_backend", "serve"]
__version__ = "0.1.0"
