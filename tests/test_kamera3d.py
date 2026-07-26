"""Tests für kamera3d -- laufen ohne Zusatzpakete: python -m unittest discover tests"""

import base64
import json
import struct
import sys
import threading
import unittest
import urllib.request
from array import array
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kamera3d.backends import create_backend  # noqa: E402
from kamera3d.backends.base import Frame  # noqa: E402
from kamera3d.mapping import VoxelMap, unproject  # noqa: E402
from kamera3d.server import Handler, Session, Settings  # noqa: E402


def make_frame(width=16, height=12):
    """Testbild mit horizontalem Verlauf."""
    rgb = bytearray()
    for y in range(height):
        for x in range(width):
            rgb += bytes((x * 255 // max(width - 1, 1), y * 255 // max(height - 1, 1), 128))
    return Frame(rgb=bytes(rgb), width=width, height=height)


class UnprojectTest(unittest.TestCase):
    def test_mittelpunkt_liegt_auf_der_blickachse(self):
        w, h = 3, 3
        depth = array("f", [2.0] * (w * h))
        positions, colors = unproject(depth, w, h, (1.0, 1.0, 1.5, 1.5), b"\xff\x00\x00" * 9)

        points = array("f")
        points.frombytes(positions)
        self.assertEqual(len(points), 27)
        self.assertEqual(len(colors), 27)
        # Pixel (1,1) liegt fast im Bildzentrum -> z = -Tiefe.
        self.assertAlmostEqual(points[3 * 4 + 2], -2.0, places=5)

    def test_tiefen_ausserhalb_des_bereichs_werden_verworfen(self):
        depth = array("f", [0.0, 5.0, 99.0, 5.0])
        positions, _ = unproject(depth, 2, 2, (1.0, 1.0, 1.0, 1.0), b"\x00" * 12,
                                 min_depth=0.05, max_depth=20.0)
        self.assertEqual(len(positions) // 12, 2)

    def test_pose_verschiebt_in_weltkoordinaten(self):
        pose = [1, 0, 0, 10.0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        positions, _ = unproject(array("f", [1.0]), 1, 1, (1.0, 1.0, 0.0, 0.0),
                                 b"\x00\x00\x00", pose=pose)
        points = array("f")
        points.frombytes(positions)
        self.assertAlmostEqual(points[0], 10.0, places=5)


class VoxelMapTest(unittest.TestCase):
    def test_punkte_im_selben_voxel_werden_zusammengefasst(self):
        vmap = VoxelMap(voxel_size=1.0)
        pts = array("f", [0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 5.0, 5.0, 5.0]).tobytes()
        added = vmap.add(pts, bytes([255, 0, 0, 255, 0, 0, 0, 0, 255]))
        self.assertEqual(added, 2)
        self.assertEqual(len(vmap), 2)

    def test_delta_liefert_nur_neue_punkte(self):
        vmap = VoxelMap(voxel_size=0.5)
        vmap.add(array("f", [0, 0, 0]).tobytes(), bytes(3))
        _, _, seq = vmap.delta(0)
        self.assertEqual(seq, 1)

        vmap.add(array("f", [3, 3, 3]).tobytes(), bytes(3))
        positions, colors, seq2 = vmap.delta(seq)
        self.assertEqual(len(positions) // 12, 1)
        self.assertEqual(len(colors), 3)
        self.assertEqual(seq2, 2)

    def test_max_points_wird_eingehalten(self):
        vmap = VoxelMap(voxel_size=0.1, max_points=3)
        pts = array("f", [i * 1.0 for i in range(30)]).tobytes()
        vmap.add(pts, bytes(30))
        self.assertEqual(len(vmap), 3)
        self.assertGreater(vmap.dropped, 0)

    def test_ply_export_ist_lesbar(self):
        vmap = VoxelMap(voxel_size=1.0)
        vmap.add(array("f", [1.0, 2.0, 3.0]).tobytes(), bytes([10, 20, 30]))
        data = vmap.to_ply()
        header, body = data.split(b"end_header\n", 1)
        self.assertIn(b"element vertex 1", header)
        x, y, z, r, g, b = struct.unpack("<fffBBB", body)
        self.assertAlmostEqual(x, 1.0, places=5)
        self.assertAlmostEqual(z, 3.0, places=5)
        self.assertEqual((r, g, b), (10, 20, 30))

    def test_obj_export_enthaelt_vertices(self):
        vmap = VoxelMap(voxel_size=1.0)
        vmap.add(array("f", [1.0, 2.0, 3.0]).tobytes(), bytes([255, 255, 255]))
        self.assertIn("v 1.0000 2.0000 3.0000", vmap.to_obj().decode())


class DemoBackendTest(unittest.TestCase):
    def test_liefert_plausible_tiefenkarte(self):
        backend = create_backend("demo")
        frame = make_frame()
        result = backend.process(frame)
        depth = result.depth
        self.assertEqual(len(depth), frame.width * frame.height)
        self.assertTrue(all(0.5 <= d <= 4.1 for d in depth))


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = Session(create_backend("demo"), Settings(voxel_size=0.05))
        handler = type("BoundHandler", (Handler,), {"session": cls.session})
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as response:
            return response.read()

    def post_frame(self, frame, **params):
        query = "&".join(f"{k}={v}" for k, v in
                         {"w": frame.width, "h": frame.height, **params}.items())
        request = urllib.request.Request(
            f"{self.base}/api/frame?{query}", data=frame.rgb, method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read())

    def test_index_wird_ausgeliefert(self):
        self.assertIn(b"kamera3d", self.get("/"))

    def test_status_nennt_das_backend(self):
        status = json.loads(self.get("/api/status"))
        self.assertEqual(status["backend"]["name"], "demo")

    def test_frame_liefert_punktwolke_und_karte(self):
        frame = make_frame(32, 24)
        data = self.post_frame(frame, accumulate=1, since=0)
        self.assertTrue(data["ok"])
        self.assertGreater(data["live"]["count"], 0)
        self.assertGreater(data["map"]["total"], 0)

        positions = base64.b64decode(data["live"]["positions"])
        self.assertEqual(len(positions) // 12, data["live"]["count"])

        # Zweiter Frame: gleiche Szene -> kaum neue Voxel, Delta bleibt klein.
        follow_up = self.post_frame(frame, accumulate=1, since=data["map"]["seq"])
        self.assertEqual(follow_up["map"]["count"], follow_up["added"])

    def test_export_und_reset(self):
        self.post_frame(make_frame(32, 24), accumulate=1, since=0)
        ply = self.get("/api/export.ply")
        self.assertTrue(ply.startswith(b"ply\n"))
        self.assertIn(b"v ", self.get("/api/export.obj"))

        request = urllib.request.Request(f"{self.base}/api/reset", method="POST")
        with urllib.request.urlopen(request) as response:
            self.assertEqual(json.loads(response.read())["points"], 0)

    def test_falsche_framegroesse_wird_abgelehnt(self):
        request = urllib.request.Request(
            f"{self.base}/api/frame?w=10&h=10", data=b"zu kurz", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(request)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
