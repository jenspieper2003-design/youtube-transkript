"""LingBot-Map-Backend (Ant Group / Robbyant).

LingBot-Map ist ein Feed-Forward-3D-Foundation-Model, das aus einem laufenden
RGB-Videostream Kamerapose *und* Szenengeometrie schätzt -- also genau das,
was diese App braucht. Es läuft streamend (~20 FPS bei 518x378 auf einer
CUDA-GPU) und braucht weder LiDAR noch Kalibrierung.

Setup (siehe kamera3d/README.md):

    git clone https://github.com/Robbyant/lingbot-map && cd lingbot-map
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    pip install -e .
    huggingface-cli download robbyant/lingbot-map --local-dir ./ckpt

    python run_kamera3d.py --backend lingbot --model-path ./ckpt/lingbot-map.pt

Hinweis: Das Upstream-Projekt liefert seine Inferenz primär über `demo.py`.
Die Anbindung an die interne Python-API passiert unten gebündelt in
`_build_model` und `_run_model` -- falls sich die Upstream-Signaturen ändern,
müssen nur diese beiden Funktionen angepasst werden.
"""

from __future__ import annotations

import importlib
import os

from .base import Frame, FrameResult, ReconstructionBackend

#: Kandidaten für den Modell-Import: (Modul, Attribut).
_MODEL_CANDIDATES = [
    ("lingbot_map", "LingBotMap"),
    ("lingbot_map.models", "LingBotMap"),
    ("lingbot_map.model", "LingBotMap"),
    ("lingbot_map.models.lingbot_map", "LingBotMap"),
    ("lingbot_map", "load_model"),
    ("lingbot_map.inference", "StreamingInference"),
]

_SETUP_HINT = (
    "LingBot-Map ist nicht installiert oder die Modellklasse wurde nicht gefunden.\n"
    "  1) git clone https://github.com/Robbyant/lingbot-map && cd lingbot-map && pip install -e .\n"
    "  2) Checkpoint laden: huggingface-cli download robbyant/lingbot-map --local-dir ./ckpt\n"
    "  3) Start mit: python run_kamera3d.py --backend lingbot --model-path ./ckpt/lingbot-map.pt\n"
    "Falls sich die Upstream-API geändert hat: kamera3d/backends/lingbot.py -> _build_model anpassen.\n"
    "Alternativen ohne GPU: --backend depth-anything (KI, CPU-tauglich) oder --backend demo."
)


class LingBotBackend(ReconstructionBackend):
    name = "lingbot"
    description = "LingBot-Map: Streaming-3D-Rekonstruktion inkl. Kamerapose"
    # Upstream-Referenzauflösung.
    input_size = (518, 378)
    tracks_pose = True

    def __init__(
        self,
        model_path: str | None = None,
        device: str | None = None,
        conf_threshold: float = 1.5,
        use_sdpa: bool = True,
    ):
        self.model_path = model_path or os.environ.get("LINGBOT_MODEL_PATH")
        self.device = device or os.environ.get("LINGBOT_DEVICE")
        self.conf_threshold = conf_threshold
        self.use_sdpa = use_sdpa
        self._torch = None
        self._model = None
        self._state = None

    # -- Laden -----------------------------------------------------------
    def load(self) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - abhängig von der Umgebung
            raise RuntimeError(
                "PyTorch fehlt. Installation:\n"
                "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128\n"
                f"({exc})"
            ) from exc

        self._torch = torch
        if not self.device:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            print(
                "[kamera3d] Warnung: LingBot-Map läuft auf der CPU sehr langsam. "
                "Für Live-Betrieb wird eine CUDA-GPU empfohlen."
            )
        if not self.model_path or not os.path.exists(self.model_path):
            raise RuntimeError(
                f"Checkpoint nicht gefunden: {self.model_path!r}\n\n{_SETUP_HINT}"
            )

        self._model = _build_model(self.model_path, self.device, self.use_sdpa)

    # -- Inferenz --------------------------------------------------------
    def process(self, frame: Frame) -> FrameResult:
        torch = self._torch
        tensor = self._to_tensor(frame)

        with torch.inference_mode():
            output, self._state = _run_model(self._model, tensor, self._state)

        points = _pick(output, "points", "point_map", "pointmap", "world_points", "xyz")
        if points is None:
            depth = _pick(output, "depth", "depth_map", "disp", "depths")
            if depth is None:
                raise RuntimeError(
                    "Unerwartetes Modell-Output-Format: weder Punktwolke noch Tiefenkarte "
                    f"gefunden (Schlüssel: {_keys(output)})."
                )
            return FrameResult(
                depth=_flat(depth),
                width=frame.width,
                height=frame.height,
                pose=_flat_pose(_pick(output, "pose", "camera_pose", "extrinsic", "cam_from_world")),
                intrinsics=frame.intrinsics(),
                info={"engine": "lingbot-map", "device": self.device},
            )

        conf = _pick(output, "conf", "confidence", "conf_map")
        xyz, colors = self._filter_points(points, conf, frame)
        return FrameResult(
            points=xyz,
            colors=colors,
            width=frame.width,
            height=frame.height,
            pose=_flat_pose(_pick(output, "pose", "camera_pose", "extrinsic", "cam_from_world")),
            info={"engine": "lingbot-map", "device": self.device},
        )

    def reset(self) -> None:
        # Streaming-Zustand (KV-Cache, Trajektorienspeicher) verwerfen.
        self._state = None
        reset = getattr(self._model, "reset", None) or getattr(self._model, "reset_state", None)
        if callable(reset):
            reset()

    # -- Hilfen ----------------------------------------------------------
    def _to_tensor(self, frame: Frame):
        torch = self._torch
        buf = torch.frombuffer(bytearray(frame.rgb), dtype=torch.uint8)
        img = buf.reshape(frame.height, frame.width, 3).permute(2, 0, 1).float().div_(255.0)
        return img.unsqueeze(0).to(self.device)

    def _filter_points(self, points, conf, frame: Frame):
        """Punktkarte (H,W,3) auf Konfidenz filtern und mit Bildfarben paaren."""
        torch = self._torch
        pts = points.detach().reshape(-1, 3).float().cpu()

        rgb = torch.frombuffer(bytearray(frame.rgb), dtype=torch.uint8).reshape(-1, 3)
        if rgb.shape[0] != pts.shape[0]:
            # Modellausgabe hat eine andere Auflösung als der Eingabeframe.
            rgb = rgb[: pts.shape[0]] if rgb.shape[0] > pts.shape[0] else rgb.repeat(
                (pts.shape[0] // rgb.shape[0]) + 1, 1
            )[: pts.shape[0]]

        if conf is not None:
            mask = conf.detach().reshape(-1).float().cpu() >= self.conf_threshold
            if bool(mask.any()):
                pts = pts[mask]
                rgb = rgb[mask]

        finite = torch.isfinite(pts).all(dim=1)
        pts = pts[finite]
        rgb = rgb[finite]
        return pts.numpy().tobytes(), rgb.to(torch.uint8).numpy().tobytes()


def _build_model(model_path: str, device: str, use_sdpa: bool):
    """Modell instanziieren und Gewichte laden.

    Einziger Ort mit Upstream-spezifischem Wissen -- hier anpassen, wenn sich
    die LingBot-Map-API ändert.
    """
    import torch

    override = os.environ.get("LINGBOT_FACTORY")  # z.B. "meinmodul:build"
    candidates = list(_MODEL_CANDIDATES)
    if override:
        mod, _, attr = override.partition(":")
        candidates.insert(0, (mod, attr or "LingBotMap"))

    last_error: Exception | None = None
    for module_name, attr in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            last_error = exc
            continue
        factory = getattr(module, attr, None)
        if factory is None:
            continue

        for kwargs in ({"use_sdpa": use_sdpa}, {}):
            try:
                model = factory(**kwargs)
            except TypeError as exc:
                last_error = exc
                continue
            break
        else:
            continue

        state = torch.load(model_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict):
            state = state.get("model") or state.get("state_dict") or state
        if hasattr(model, "load_state_dict") and isinstance(state, dict):
            model.load_state_dict(state, strict=False)
        elif not hasattr(model, "load_state_dict"):
            model = state  # Checkpoint enthält bereits ein komplettes Modul.

        model = model.to(device).eval()
        print(f"[kamera3d] LingBot-Map geladen: {module_name}.{attr} auf {device}")
        return model

    raise RuntimeError(f"{_SETUP_HINT}\n\nLetzter Fehler: {last_error}")


def _run_model(model, tensor, state):
    """Einen Streaming-Schritt ausführen und (Output, neuer Zustand) liefern."""
    for method in ("step", "forward_stream", "process_frame", "__call__"):
        fn = getattr(model, method, None)
        if not callable(fn):
            continue
        for args in ((tensor, state), (tensor,)):
            try:
                out = fn(*args)
            except TypeError:
                continue
            if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], (dict, object)):
                return out[0], out[1]
            return out, state
    raise RuntimeError(
        "Kein passender Inferenz-Einstiegspunkt am Modell gefunden "
        "(erwartet: step/forward_stream/process_frame/__call__)."
    )


def _pick(output, *names):
    for name in names:
        if isinstance(output, dict) and name in output:
            return output[name]
        value = getattr(output, name, None)
        if value is not None:
            return value
    return None


def _keys(output):
    if isinstance(output, dict):
        return sorted(output)
    return sorted(a for a in dir(output) if not a.startswith("_"))


def _flat(tensor):
    return tensor.detach().reshape(-1).float().cpu().numpy().tobytes()


def _flat_pose(pose):
    if pose is None:
        return None
    values = pose.detach().reshape(-1).float().cpu().tolist()
    return values[:16] if len(values) >= 16 else None
