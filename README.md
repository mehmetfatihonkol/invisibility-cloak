# Invisibility Cloak 🪄

[![CI](https://github.com/mehmetfatihonkol/invisibility-cloak/actions/workflows/ci.yml/badge.svg)](https://github.com/mehmetfatihonkol/invisibility-cloak/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Harry Potter's invisibility cloak with Python, OpenCV and NumPy. Hold up a single-colour sheet of paper or cloth and it disappears, live on your webcam or in a recorded video.

<p align="center"><img src="assets/demo.gif" width="480" alt="Left: original. Right: the blue paper disappears."></p>

> 🇹🇷 Türkçe açıklama aşağıda. Bu repo, [@thefatihonkol](https://www.instagram.com/thefatihonkol/) Instagram videosundaki "Görüntü İşleme 101" bölümünün kodu.

## Quick start

```bash
git clone https://github.com/mehmetfatihonkol/invisibility-cloak.git
cd invisibility-cloak
pip install -e .

invisibility-cloak live                 # webcam, blue cloak
invisibility-cloak live --color green   # green cloak
```

The webcam mode counts down for 3 seconds: step out of the frame so the empty room can be captured, then come back and hold up your cloak.

Just want the short version from the video? `pip install -r requirements.txt` and `python examples/cloak_reel.py`.

## How it works

The classic recipe has four steps:

1. **Clean background:** merge frames of the empty room with a NumPy median. Anything that is only there for a moment (noise, flicker) disappears.
2. **HSV:** convert each frame from BGR to HSV, where a single colour is easy to isolate.
3. **Mask:** `cv2.inRange` selects the cloak colour: white where the cloak is, black everywhere else.
4. **Replace:** fill the white areas with the saved background pixels and blend the edges.

That works in a tutorial. Real footage breaks it in four ways, and this repo handles each one:

| Problem in real footage | What you see | Fix (module) |
|---|---|---|
| Glare and wrinkles turn parts of the cloak pale | stripes and holes stay visible | **Hysteresis mask:** a strict colour range seeds the mask, a looser range grows it near the seed, then the outline is filled, even where it leaves the frame (`mask.py`) |
| Dark clothes share the cloak's hue | your jacket gets holes | The strict seed needs bright, saturated pixels, and growth is limited to a few pixels around it (`mask.py`) |
| Fingers and face overlap the cloak | they get erased | **Skin protection** in YCrCb space (`mask.py`) |
| Auto exposure and a drifting camera | the hole is brighter/darker than its surroundings, ghost outlines | **Plate alignment** with SIFT features from the frame border (RANSAC, implausible transforms rejected) and **exposure matching** with per-channel quantile curves (`background.py`) |

## Usage

### Webcam

```bash
invisibility-cloak live [--color blue|green|red] [--camera 1] [--lock] [--basic] [--align]
```

`--lock` freezes auto exposure where the driver allows it, `--basic` uses the classic single-threshold mask, `--align` re-aligns the background every frame (useful if the camera is not on a tripod).

Click the video window once, then:

| Key | Action |
|---|---|
| `b` | Recapture the background (step out of the frame first) |
| `m` | Show / hide the mask |
| `t` | HSV sliders to fine-tune the colour |
| `c` | Cycle the colour: green → blue → red |
| `v` | Switch between robust and basic mask |
| `f` | Toggle hole filling |
| `h` | Show the H, S and V channels |
| `r` | Start / stop recording → `output/` |
| `s` | Screenshot → `output/` |
| `q` | Quit |

### Recorded video

Film a few seconds of the empty scene first, then hold up the cloak without moving the camera.

```bash
invisibility-cloak video take.mp4 -o result.mp4 --background-span 0 3
invisibility-cloak video take.mp4 --start 10 --end 20 --compare   # side by side
invisibility-cloak video take.mp4 --background empty_room.png      # plate from an image
```

### As a library

```python
import cv2
from invisibility_cloak import PRESETS, Cloak, CloakSettings

background = cv2.imread("empty_room.png")
cloak = Cloak(background, CloakSettings(ranges=PRESETS["blue"], align=True))
result = cloak(cv2.imread("frame.png"))
cv2.imwrite("result.png", result.image)   # result.mask holds the cloak mask
```

## Project structure

```
invisibility-cloak/
├── src/invisibility_cloak/
│   ├── mask.py          # HSV presets, basic + hysteresis mask, skin protection
│   ├── background.py    # median plate, SIFT alignment, exposure matching
│   ├── pipeline.py      # Cloak: mask → plate → feathered composite
│   ├── live.py          # webcam app with keyboard controls
│   ├── video.py         # offline processing of recorded videos
│   └── cli.py           # `invisibility-cloak live | video`
├── examples/
│   └── cloak_reel.py    # the ~45-line version shown in the video
├── tests/               # pytest, synthetic frames (no camera needed)
├── assets/demo.gif
└── pyproject.toml
```

## Choosing a cloak

- Pick a bright, matte, single-colour sheet that matches **neither your clothes nor your room**.
- Blue and green work best. **Avoid red:** it is close to skin tones.
- Matte beats glossy: reflections drop out of the mask.
- Keep the light steady. If it changes, press `b` (webcam) to recapture the background.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The tests build synthetic scenes (a textured room, a blue cloak with a glare stripe, a navy jacket, a finger) and check every step, so they run without a camera. CI runs them on Python 3.10, 3.12 and 3.13.

---

## 🇹🇷 Türkçe

Python, OpenCV ve NumPy ile görünmezlik pelerini. Tek renkli bir kâğıt ya da kumaş tut, webcam'de canlı ya da kaydettiğin bir videoda kaybolsun.

**Kurulum ve çalıştırma:** `pip install -e .` → `invisibility-cloak live`. Program 3 saniye sayar: kadrajdan çık, boş oda çekilsin, sonra geri gelip pelerini tut. Videodaki kısa sürüm için: `pip install -r requirements.txt` → `python examples/cloak_reel.py`.

**Nasıl çalışıyor?** Boş odanın kareleri NumPy medyanıyla temiz bir arka plana dönüşür → görüntü HSV'ye çevrilir → `cv2.inRange` pelerinin rengini seçer → beyaz alanlara arka planın pikselleri konur.

**Gerçek çekimde neler eklendi?** Parlama ve kırışıklar için iki kademeli (hysteresis) maske ve delik doldurma, koyu kıyafetler için katı renk eşiği, parmaklar ve yüz için ten koruması, kayan kamera için SIFT ile arka plan hizalama ve otomatik pozlama için renk eşleme.

**Renk seçimi:** Ne kıyafetine ne de odana benzeyen canlı, mat, tek renkli bir şey seç. Mavi ve yeşil en iyisi. Kırmızı ten rengine yakın olduğu için yüzün de kaybolabilir.

## License

[MIT](LICENSE)
