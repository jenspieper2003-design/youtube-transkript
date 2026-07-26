"""Von der Tiefenkarte zur 3D-Karte.

Enthält die Rückprojektion (Pixel + Tiefe -> 3D-Punkt), die Voxelkarte, in der
sich die Frames zu einem Modell aufsummieren, und die Exporter (PLY/OBJ).
"""

from __future__ import annotations

import struct
from array import array

IDENTITY = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def as_float_array(data) -> array:
    """Tiefen-/Punktdaten aus bytes, array oder Liste in ein array('f') bringen."""
    if isinstance(data, array) and data.typecode == "f":
        return data
    if isinstance(data, (bytes, bytearray, memoryview)):
        out = array("f")
        out.frombytes(bytes(data))
        return out
    return array("f", data)


def unproject(depth, width, height, intrinsics, rgb, *, stride=1,
              min_depth=0.05, max_depth=20.0, pose=None, scale=1.0):
    """Tiefenkarte in Weltpunkte umrechnen.

    Kamerakonvention wie in OpenGL: x nach rechts, y nach oben, Blick nach -z.
    Gibt (positions_bytes float32 xyz, colors_bytes uint8 rgb) zurück.
    """
    depth = as_float_array(depth)
    fx, fy, cx, cy = intrinsics
    pose = pose or IDENTITY

    positions = array("f")
    colors = bytearray()

    for v in range(0, height, stride):
        row = v * width
        y_norm = (cy - v) / fy
        for u in range(0, width, stride):
            d = depth[row + u]
            if not (min_depth < d < max_depth):
                continue
            d *= scale
            x = (u - cx) / fx * d
            y = y_norm * d
            z = -d
            positions.append(pose[0] * x + pose[1] * y + pose[2] * z + pose[3])
            positions.append(pose[4] * x + pose[5] * y + pose[6] * z + pose[7])
            positions.append(pose[8] * x + pose[9] * y + pose[10] * z + pose[11])
            j = (row + u) * 3
            colors += rgb[j:j + 3]

    return positions.tobytes(), bytes(colors)


def transform_points(points, pose):
    """Punktwolke (flaches xyz) mit einer 4x4-Matrix in Weltkoordinaten bringen."""
    pts = as_float_array(points)
    if pose is None or tuple(pose) == IDENTITY:
        return pts.tobytes()
    out = array("f", bytes(len(pts) * 4))
    for i in range(0, len(pts) - 2, 3):
        x, y, z = pts[i], pts[i + 1], pts[i + 2]
        out[i] = pose[0] * x + pose[1] * y + pose[2] * z + pose[3]
        out[i + 1] = pose[4] * x + pose[5] * y + pose[6] * z + pose[7]
        out[i + 2] = pose[8] * x + pose[9] * y + pose[10] * z + pose[11]
    return out.tobytes()


class VoxelMap:
    """Akkumuliert Frames zu einem Modell -- ein Punkt je belegtem Voxel.

    Neue Voxel bekommen fortlaufende Indizes; der Client fragt mit `since`
    nur die seither dazugekommenen Punkte ab (Delta-Übertragung).
    """

    def __init__(self, voxel_size: float = 0.03, max_points: int = 600_000):
        self.voxel_size = voxel_size
        self.max_points = max_points
        self._index: dict[tuple[int, int, int], int] = {}
        self._positions = array("f")
        self._colors = array("f")
        self._counts = array("i")
        self.dropped = 0

    def __len__(self) -> int:
        return len(self._counts)

    def clear(self) -> None:
        self._index.clear()
        self._positions = array("f")
        self._colors = array("f")
        self._counts = array("i")
        self.dropped = 0

    def add(self, positions: bytes, colors: bytes) -> int:
        """Punkte einfügen; gibt die Anzahl neu entstandener Voxel zurück."""
        pts = as_float_array(positions)
        inv = 1.0 / self.voxel_size
        added = 0
        full = len(self._counts) >= self.max_points

        for i in range(0, len(pts) - 2, 3):
            x, y, z = pts[i], pts[i + 1], pts[i + 2]
            key = (int(x * inv // 1), int(y * inv // 1), int(z * inv // 1))
            idx = self._index.get(key)
            j = i  # Farbindex läuft synchron zur Position
            if idx is None:
                if full:
                    self.dropped += 1
                    continue
                self._index[key] = len(self._counts)
                self._positions.extend((x, y, z))
                self._colors.extend((colors[j], colors[j + 1], colors[j + 2]))
                self._counts.append(1)
                added += 1
                full = len(self._counts) >= self.max_points
            else:
                # Laufender Mittelwert glättet Rauschen über mehrere Frames.
                n = self._counts[idx] + 1
                p = idx * 3
                w = 1.0 / n
                self._positions[p] += (x - self._positions[p]) * w
                self._positions[p + 1] += (y - self._positions[p + 1]) * w
                self._positions[p + 2] += (z - self._positions[p + 2]) * w
                self._colors[p] += (colors[j] - self._colors[p]) * w
                self._colors[p + 1] += (colors[j + 1] - self._colors[p + 1]) * w
                self._colors[p + 2] += (colors[j + 2] - self._colors[p + 2]) * w
                self._counts[idx] = n
        return added

    def delta(self, since: int, limit: int = 40_000) -> tuple[bytes, bytes, int]:
        """Neue Punkte ab Index `since` (positions, colors, neuer Stand)."""
        since = max(0, min(since, len(self._counts)))
        end = min(len(self._counts), since + limit)
        positions = self._positions[since * 3:end * 3].tobytes()
        colors = bytes(int(c) & 0xFF for c in self._colors[since * 3:end * 3])
        return positions, colors, end

    def to_ply(self) -> bytes:
        """Binäres PLY (Punktwolke mit Farben) -- öffnet u.a. in MeshLab, Blender, CloudCompare."""
        count = len(self._counts)
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            "comment erzeugt von kamera3d\n"
            f"element vertex {count}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        ).encode("ascii")

        body = bytearray()
        pack = struct.Struct("<fffBBB").pack
        for i in range(count):
            p = i * 3
            body += pack(
                self._positions[p], self._positions[p + 1], self._positions[p + 2],
                int(self._colors[p]) & 0xFF,
                int(self._colors[p + 1]) & 0xFF,
                int(self._colors[p + 2]) & 0xFF,
            )
        return header + bytes(body)

    def to_obj(self) -> bytes:
        """OBJ mit Vertexfarben -- simpler Textexport für Blender & Co."""
        lines = ["# erzeugt von kamera3d", f"# {len(self._counts)} Punkte"]
        for i in range(len(self._counts)):
            p = i * 3
            lines.append(
                "v {:.4f} {:.4f} {:.4f} {:.3f} {:.3f} {:.3f}".format(
                    self._positions[p], self._positions[p + 1], self._positions[p + 2],
                    self._colors[p] / 255.0, self._colors[p + 1] / 255.0,
                    self._colors[p + 2] / 255.0,
                )
            )
        return ("\n".join(lines) + "\n").encode("utf-8")
