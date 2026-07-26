"""Backend-Registry: KI-Modell auswählen, laden und bei Bedarf zurückfallen."""

from __future__ import annotations

from .base import Frame, FrameResult, ReconstructionBackend

BACKEND_NAMES = ["lingbot", "depth-anything", "demo"]


def create_backend(name: str = "auto", **kwargs) -> ReconstructionBackend:
    """Backend nach Name bauen und laden.

    `auto` probiert die Backends in absteigender Qualität durch und nimmt das
    erste, das sich laden lässt.
    """
    if name == "auto":
        errors = []
        for candidate in BACKEND_NAMES:
            try:
                return create_backend(candidate, **kwargs)
            except Exception as exc:  # noqa: BLE001 - bewusst breit, wir fallen zurück
                first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else exc
                print(f"[kamera3d] Backend '{candidate}' nicht verfügbar: {first_line}")
                errors.append((candidate, exc))
        raise RuntimeError(f"Kein Backend verfügbar: {errors}")

    backend = _instantiate(name, **kwargs)
    backend.load()
    return backend


def _instantiate(name: str, **kwargs) -> ReconstructionBackend:
    if name == "lingbot":
        from .lingbot import LingBotBackend

        return LingBotBackend(
            model_path=kwargs.get("model_path"),
            device=kwargs.get("device"),
            conf_threshold=kwargs.get("conf_threshold", 1.5),
        )
    if name in ("depth-anything", "depth_anything", "depth"):
        from .depth_anything import DepthAnythingBackend

        return DepthAnythingBackend(
            model_id=kwargs.get("model_id"), device=kwargs.get("device")
        )
    if name == "demo":
        from .demo import DemoBackend

        return DemoBackend()
    raise ValueError(f"Unbekanntes Backend: {name!r} (verfügbar: {', '.join(BACKEND_NAMES)}, auto)")


__all__ = [
    "BACKEND_NAMES",
    "Frame",
    "FrameResult",
    "ReconstructionBackend",
    "create_backend",
]
