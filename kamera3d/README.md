# kamera3d – Live-3D-Modell aus dem Kamerabild

Greift im Browser auf die Kamera zu, schickt jeden Frame an ein KI-Modell und
baut daraus **live** ein 3D-Modell: sichtbar als Punktwolke, die mitwächst,
während du dich durch den Raum bewegst. Das Ergebnis lässt sich als **PLY**
oder **OBJ** exportieren und in Blender, MeshLab oder CloudCompare öffnen.

Als KI-Modell ist **[LingBot-Map](https://github.com/Robbyant/lingbot-map)**
(Ant Group / Robbyant) vorgesehen – ein Feed-Forward-3D-Foundation-Model, das
aus einem laufenden RGB-Stream gleichzeitig Kamerapose und Szenengeometrie
schätzt, ganz ohne LiDAR oder Kalibrierung (~20 FPS bei 518×378 auf einer
CUDA-GPU). Die Backends sind austauschbar, damit die App auch ohne GPU läuft.

```
Browser                          Server (Python)
┌──────────────┐  RGB-Frame     ┌──────────────────┐
│ getUserMedia │ ─────────────▶ │ KI-Backend       │  LingBot-Map / Depth Anything / Demo
│ three.js     │ ◀───────────── │ Rückprojektion   │
│ Punktwolke   │  Punkte+Delta  │ Voxelkarte       │ ─▶ PLY / OBJ
└──────────────┘                └──────────────────┘
```

## Schnellstart

Ohne jede Installation lauffähig (Standardbibliothek genügt):

```bash
python run_kamera3d.py --open
```

Dann `http://localhost:8000` öffnen, **Kamera starten** klicken, Zugriff
erlauben und **Aufnahme starten**. Die App wählt automatisch das beste
verfügbare Backend (`lingbot` → `depth-anything` → `demo`).

> Kamerazugriff geht im Browser nur über `http://localhost` oder `https://`.
> Für das Handy: Port weiterleiten (`ssh -R`/`ssh -L`) oder einen Tunnel
> nutzen, damit die Seite unter `https://` erreichbar ist.

## Backends

| Backend | Qualität | Voraussetzung | Kamerapose |
|---|---|---|---|
| `lingbot` | echte 3D-Rekonstruktion, streamend | CUDA-GPU + Checkpoint | ja (Tracking) |
| `depth-anything` | KI-Tiefe pro Frame | `torch`, `transformers` (CPU reicht) | nein |
| `demo` | grobe Heuristik, nur zum Ausprobieren | nichts | nein |

### LingBot-Map einrichten (empfohlen)

```bash
git clone https://github.com/Robbyant/lingbot-map && cd lingbot-map
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install flashinfer-python            # optional, sonst SDPA-Fallback
huggingface-cli download robbyant/lingbot-map --local-dir ./ckpt

cd -   # zurück ins Projekt
python run_kamera3d.py --backend lingbot --model-path ./lingbot-map/ckpt/lingbot-map.pt
```

Die Anbindung an die Upstream-Python-API steckt gebündelt in
`kamera3d/backends/lingbot.py` (`_build_model` / `_run_model`); dort probiert
der Adapter die bekannten Einstiegspunkte durch. Ändert sich Upstream etwas,
sind nur diese beiden Funktionen anzupassen – oder per Umgebungsvariable
umzubiegen:

```bash
export LINGBOT_FACTORY="mein_modul:MeineModellklasse"
```

### Depth Anything V2 (ohne GPU)

```bash
pip install -r requirements-kamera3d.txt
python run_kamera3d.py --backend depth-anything
```

## Bedienung

* **Anzeige** – Live-Wolke des aktuellen Frames, das aufgebaute Modell oder beides.
* **Punktgröße / Tiefenskala** – Darstellung bzw. Maßstab der Rekonstruktion.
* **Ziel-FPS** – wie oft Frames zum Modell geschickt werden.
* **Kamera folgen** – Ansicht folgt der geschätzten Kamerapose (nur `lingbot`).
* **Zurücksetzen** – Modell verwerfen und neu anfangen.
* **PLY / OBJ** – aktuelles Modell herunterladen.
* Maus/Finger im 3D-Fenster: drehen, zoomen, verschieben.

## Optionen

```
--backend {auto,lingbot,depth-anything,demo}   KI-Backend (Standard: auto)
--model-path PFAD        Checkpoint für LingBot-Map
--model-id ID            HuggingFace-ID für das Tiefenmodell
--device cuda|cpu|mps    Rechengerät (Standard: automatisch)
--voxel-size 0.03        Auflösung des Modells in Metern
--max-points 600000      Obergrenze für Punkte
--min-depth / --max-depth  gültiger Tiefenbereich in Metern
--host / --port          Standard: 127.0.0.1:8000
--open                   Browser automatisch öffnen
```

## Wie es funktioniert

1. Der Browser skaliert das Kamerabild auf die Eingabegröße des Backends und
   schickt es als rohe RGB-Bytes an `POST /api/frame` – so braucht der Server
   keinen JPEG-Decoder und keine Zusatzpakete.
2. Das Backend liefert entweder eine Tiefenkarte oder direkt eine Punktkarte
   (plus Kamerapose, wenn es Tracking kann).
3. `kamera3d/mapping.py` projiziert Pixel + Tiefe über die Lochkameramatrix in
   3D zurück und trägt die Punkte in eine Voxelkarte ein. Ein Voxel = ein
   Punkt, Farbe und Position werden über die Frames gemittelt (glättet Rauschen).
4. Der Server schickt pro Frame nur die *neuen* Voxel zurück (Delta über
   `since`), der Client hängt sie an einen vorbelegten Puffer an.
5. Export schreibt binäres PLY bzw. OBJ mit Vertexfarben.

### HTTP-API

| Endpunkt | Zweck |
|---|---|
| `GET /api/status` | Backend, Einstellungen, Statistik |
| `POST /api/frame?w=&h=&fov=&scale=&accumulate=&since=` | Frame (Body: RGB-Bytes) → Punktwolke + Kartendelta |
| `GET /api/map?since=` | nur das Kartendelta |
| `POST /api/reset` | Modell und Tracking-Zustand verwerfen |
| `GET /api/export.ply` / `.obj` | Modell herunterladen |

## Tests

```bash
python -m unittest discover tests
```

Deckt Rückprojektion, Voxelkarte, Export und die HTTP-Endpunkte ab – ohne
Zusatzpakete.

## Grenzen

* Ohne Pose-Tracking (`depth-anything`, `demo`) werden alle Frames aus
  derselben Kameraposition eingetragen: gut für eine Live-Ansicht, aber es
  entsteht kein begehbares Raummodell. Dafür `lingbot` verwenden.
* Das Ergebnis ist eine gefärbte Punktwolke, kein texturiertes Mesh.
  Vernetzen (z. B. Poisson) macht man am besten nachgelagert in MeshLab.
* `demo` ist bewusst kein KI-Modell, sondern nur ein Platzhalter, damit die
  App überall startet.

## Datenschutz

Alles läuft lokal: Der Server bindet standardmäßig nur an `127.0.0.1`, das
Kamerabild verlässt den Rechner nicht, und three.js liegt unter
`static/vendor/` im Projekt – es gibt keine externen Requests.

three.js (r170) ist unter der MIT-Lizenz beigelegt, siehe
`static/vendor/LICENSE-three.txt`.
