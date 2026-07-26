# youtube-transkript

Zwei kleine Werkzeuge in einem Repo:

## 1. YouTube-Transkript

Lädt das Transkript zu einem YouTube-Link und speichert es optional als Datei.

```bash
pip install youtube-transcript-api
python youtube_transkript.py "https://www.youtube.com/watch?v=..."
```

## 2. kamera3d – Live-3D-Modell aus der Kamera

Browser-App, die aus dem Kamerabild live ein 3D-Modell rekonstruiert
(KI-Backend: [LingBot-Map](https://github.com/Robbyant/lingbot-map),
Export als PLY/OBJ).

```bash
python run_kamera3d.py --open
```

Details, Backends und Setup: [`kamera3d/README.md`](kamera3d/README.md)
