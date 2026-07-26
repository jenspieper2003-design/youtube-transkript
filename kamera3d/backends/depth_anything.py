"""Backend auf Basis eines monokularen Tiefenmodells (Depth Anything V2).

Braucht keine GPU und keine Kamerapose -- liefert pro Frame eine echte
KI-Tiefenschätzung und damit eine plausible Live-Punktwolke. Ideal als
Fallback, wenn LingBot-Map (GPU) nicht verfügbar ist.

    pip install torch transformers pillow
"""

from __future__ import annotations

import os

from .base import Frame, FrameResult, ReconstructionBackend

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


class DepthAnythingBackend(ReconstructionBackend):
    name = "depth-anything"
    description = "Depth Anything V2 (monokulare Tiefe, CPU-tauglich, ohne Pose)"
    input_size = (256, 192)

    def __init__(self, model_id: str | None = None, device: str | None = None,
                 near: float = 0.4, far: float = 6.0):
        self.model_id = model_id or os.environ.get("DEPTH_MODEL_ID", DEFAULT_MODEL)
        self.device = device
        self.near = near
        self.far = far
        self._pipe = None

    def load(self) -> None:
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "Für dieses Backend werden torch und transformers benötigt:\n"
                "  pip install torch transformers pillow\n"
                f"({exc})"
            ) from exc

        if not self.device:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._pipe = pipeline("depth-estimation", model=self.model_id, device=self.device)
        print(f"[kamera3d] {self.model_id} geladen auf {self.device}")

    def process(self, frame: Frame) -> FrameResult:
        from PIL import Image

        image = Image.frombytes("RGB", (frame.width, frame.height), frame.rgb)
        prediction = self._pipe(image)

        # Modelle dieser Familie geben inverse Tiefe (Disparität) aus:
        # großer Wert = nah. Auf einen metrisch plausiblen Bereich abbilden.
        tensor = prediction["predicted_depth"].detach().float().cpu()
        if tensor.dim() == 3:
            tensor = tensor[0]
        if tensor.shape != (frame.height, frame.width):
            import torch.nn.functional as functional

            tensor = functional.interpolate(
                tensor[None, None], size=(frame.height, frame.width),
                mode="bilinear", align_corners=False,
            )[0, 0]

        lo = float(tensor.min())
        hi = float(tensor.max())
        norm = (tensor - lo) / (hi - lo) if hi > lo else tensor * 0.0
        depth = self.far - (self.far - self.near) * norm

        return FrameResult(
            depth=depth.reshape(-1).numpy().tobytes(),
            width=frame.width,
            height=frame.height,
            intrinsics=frame.intrinsics(),
            info={"engine": self.model_id, "device": self.device},
        )
