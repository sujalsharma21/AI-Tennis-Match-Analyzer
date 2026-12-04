<div align="center">

# 🎾 AI Tennis Match Analyzer

### Turn an ordinary tennis video into match statistics, heatmaps and an annotated replay.

**YOLO · ByteTrack · OpenCV · CNN · Streamlit · Plotly**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Video-5C3EE8?logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/Ultralytics-YOLO-00FFFF)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Charts-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

[📄 Project Documentation (PDF)](Documentation.pdf) ·
[🎥 Demo Video](#-demo-video) ·
[🚀 Quick Start](#-quick-start) ·
[🧠 How It Works](#-how-it-works--data-flow)

<br>

<img src="assets/banner.png" alt="AI Tennis Match Analyzer banner" width="90%">

</div>

---

## 📚 Table of Contents

1. [About the Project](#-about-the-project)
2. [Demo Video](#-demo-video)
3. [Screenshots](#-screenshots)
4. [Key Features](#-key-features)
5. [Tech Stack](#-tech-stack)
6. [How It Works / Data Flow](#-how-it-works--data-flow)
7. [Project Structure](#-project-structure)
8. [Quick Start](#-quick-start)
9. [Model Weights](#-model-weights)
10. [Using the App](#-using-the-app)
11. [What the Dashboard Shows](#-what-the-dashboard-shows)
12. [Measured vs Estimated Statistics](#-measured-vs-estimated-statistics)
13. [Performance Tuning](#-performance-tuning)
14. [Training the Shot Classifier](#-training-the-shot-classifier)
15. [Sharing a Demo](#-sharing-a-demo)
16. [Troubleshooting](#-troubleshooting)
17. [Limitations](#-limitations)
18. [Roadmap](#-roadmap)
19. [AI Assistance Disclosure](#-ai-assistance-disclosure)
20. [Author](#-author)

---

## 🎯 About the Project

**AI Tennis Match Analyzer** is an end-to-end computer-vision web application. You upload a tennis match video, and the app:

- 🧍 **detects and tracks** both players,
- 🎾 **detects the ball** and follows its path,
- 🔎 finds **likely hits and bounces**,
- 🧠 optionally **classifies shot types** with a CNN (when you supply trained weights),
- 🎬 renders an **annotated video** with boxes, IDs, confidence scores and trails,
- 📊 builds an **interactive dashboard** with heatmaps, charts, a written report, and CSV/JSON exports.

The whole application lives in a **single file: [`app.py`](app.py)** and is tuned to run on a normal student laptop (tested target: i5-10300H, 16 GB RAM, GTX 1650 4 GB). It also runs on CPU.

> **Design principle: honesty over hype.** Nothing is faked. If a model or dataset is missing, the feature is clearly marked *unavailable* or *experimental*, and every statistic is labelled **measured** or **estimated**.

---

## 🎥 Demo Video

### Output example

<!-- OPTION A (works everywhere): clickable thumbnail that opens the video on GitHub -->
[![Watch the annotated output](assets/output_thumbnail.png)](output/output_video.mp4)

<!-- OPTION B (plays inline): drag & drop your .mp4 into the GitHub README editor,
     GitHub will generate a link like the one below. Paste it on its own line. -->
<!-- https://github.com/user-attachments/assets/PASTE-YOUR-GENERATED-ID-HERE -->

> 👆 Click the image to play the annotated result (player boxes, track IDs, confidence, trails, ball path, hit markers).

### Sample input videos

| Input 1 | Input 2 |
|:---:|:---:|
| [![Input 1](assets/input1_thumbnail.png)](input_data/17244734_1080_1920_30fps.mp4) | [![Input 2](assets/input2_thumbnail.png)](input_data/17244768_1920_1080_30fps.mp4) |
| `input/input_video_1.mp4` | `input/input_video_2.mp4` |

---

## 🖼️ Screenshots

<table>
  <tr>
    <td align="center"><b>🏠 Home / Upload</b><br><img src="assets/home.png" width="100%"></td>
    <td align="center"><b>🎬 Live Analysis</b><br><img src="assets/analysis.png" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><b>📊 Dashboard Overview</b><br><img src="assets/dashboard.png" width="100%"></td>
    <td align="center"><b>🔥 Player Heatmaps</b><br><img src="assets/heatmap.png" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><b>🎾 Ball Trajectory</b><br><img src="assets/trajectory.png" width="100%"></td>
    <td align="center"><b>📝 Match Report</b><br><img src="assets/report.png" width="100%"></td>
  </tr>
</table>

---

## ✨ Key Features

| Area | What you get |
|---|---|
| 📤 **Upload & validation** | MP4 / AVI / MOV, corruption checks, missing-stream detection, large-file warnings, metadata (duration, FPS, resolution, frames) |
| 🧍 **Player tracking** | YOLO detection + **ByteTrack** IDs, near/far side role assignment (Player 1 / Player 2), gap interpolation |
| 🎾 **Ball tracking** | Separate YOLO ball model, outlier rejection, short-gap interpolation, trajectory plot |
| 🔎 **Event detection** | Hit and bounce *candidates* from ball direction changes near players |
| 🧠 **Shot classifier** | CNN inference interface + trainer (Forehand, Backhand, Serve, Volley, Smash) — needs your trained weights |
| 🎬 **Annotated video** | Boxes, IDs, confidence, movement trails, ball path, hit labels, H.264 encoded for browser playback |
| 📊 **Dashboard** | Heatmaps, ball trajectory, player comparison, speed-over-time, shot distribution |
| 📦 **Exports** | Annotated video, per-frame **CSV**, summary **JSON**, Markdown match report |
| ⚙️ **Speed vs quality** | Fast / Balanced / Detailed presets, frame sampling, resolution and confidence controls |
| 🌙 **UI** | Dark sports-analytics theme, cards, progress bar with ETA and live detection preview |

---

## 🧰 Tech Stack

| Layer | Technology | Used for |
|---|---|---|
| Language | ![Python](https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white) | Entire application in one file |
| Frontend | ![Streamlit](https://img.shields.io/badge/-Streamlit-FF4B4B?logo=streamlit&logoColor=white) | Upload, settings, progress, dashboard, downloads |
| Video | ![OpenCV](https://img.shields.io/badge/-OpenCV-5C3EE8?logo=opencv&logoColor=white) ![NumPy](https://img.shields.io/badge/-NumPy-013243?logo=numpy&logoColor=white) | Reading frames, resizing, drawing overlays, writing video |
| Detection | **Ultralytics YOLO** | Players, ball, (referee if the model supports it) |
| Tracking | **ByteTrack** | Persistent player IDs across frames |
| Classification | ![PyTorch](https://img.shields.io/badge/-PyTorch-EE4C2C?logo=pytorch&logoColor=white) | Small CNN for shot type |
| Data & charts | ![Pandas](https://img.shields.io/badge/-Pandas-150458?logo=pandas&logoColor=white) ![Plotly](https://img.shields.io/badge/-Plotly-3F4F75?logo=plotly&logoColor=white) | Statistics, heatmaps, trajectory, comparisons |
| Encoding | **imageio-ffmpeg** | H.264 output that plays in the browser |

---

## 🧠 How It Works / Data Flow

```mermaid
flowchart TD
    A[Upload video MP4 AVI MOV] --> B[Validation with OpenCV]
    B --> C[Frame sampling and resize]
    C --> D[YOLO + ByteTrack: people]
    C --> E[YOLO: ball]
    D --> F[Role assignment: Player 1 and Player 2]
    E --> G[Ball cleaning and interpolation]
    F --> H[Movement statistics]
    F --> I[Hit and bounce candidates]
    G --> I
    I --> J{Shot CNN weights found?}
    J -- Yes --> K[CNN shot classification]
    J -- No --> L[Hits stay Unclassified]
    H --> M[Render annotated video]
    K --> M
    L --> M
    M --> N[Dashboard, report, CSV, JSON]
```

### Step-by-step

1. **Validation** – OpenCV opens the file, checks format, decodes sample frames (start, middle, end), reads FPS/resolution/frame count.
2. **Frame sampling** – every *N*-th frame is read and resized to the chosen processing width (faster on laptops).
3. **Player detection + tracking** – YOLO finds people; **ByteTrack** links detections across frames using a Kalman filter and overlap matching, including low-confidence boxes to recover occluded players.
4. **Ball detection** – a separate YOLO model runs at a larger input size (the ball is tiny and fast).
5. **Role assignment** – people whose feet are inside the court region are candidates; the largest on the near side of the net line becomes **Player 1**, on the far side **Player 2**.
6. **Cleaning** – short detection gaps are interpolated; physically impossible ball jumps are rejected.
7. **Event detection** – sharp ball direction changes near a player = *hit candidate*; elsewhere = *bounce candidate*.
8. **Shot classification** – if `models/shot_cnn.pt` exists, player-centred crops around each hit are classified by the CNN. Otherwise nothing is guessed.
9. **Rendering** – a second pass draws boxes, IDs, confidence, trails, ball path and labels, then encodes H.264.
10. **Reporting** – statistics, charts, a written report, CSV and JSON are generated.

---

## 📁 Project Structure

```text
AI-Tennis-Match-Analyzer/
├── app.py                                         # Entire application (UI + CV + analysis)
├── README.md
├── AI_Tennis_Match_Analyzer_Documentation.pdf     # Full project documentation
├── assets/                                        # Images used in this README
│   ├── banner.png
│   ├── home.png
│   ├── analysis.png
│   ├── dashboard.png
│   ├── heatmap.png
│   ├── trajectory.png
│   └── report.png
├── input/                                         # Sample input videos
│   ├── input_video_1.mp4
│   └── input_video_2.mp4
├── output/                                        # Sample annotated result
│   └── output_video.mp4
└── models/                                        # Created automatically (weights not committed)
    ├── yolov8n.pt          # auto-downloaded on first run
    ├── tennis_ball.pt      # YOUR tennis-ball YOLO weights (optional but recommended)
    └── shot_cnn.pt         # YOUR trained shot CNN (optional)
```

---

## 🚀 Quick Start

### Requirements

- Python **3.10 or newer**
- Windows 10/11 (also works on Linux/macOS)
- Optional: NVIDIA GPU with CUDA for faster processing (CPU works too)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Create a virtual environment

**Windows (PowerShell / CMD)**
```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install streamlit opencv-python numpy pandas plotly pillow ultralytics lapx imageio-ffmpeg
```

Then install PyTorch. For an **NVIDIA GPU** (example CUDA 12.1 build):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

For **CPU only**:

```bash
pip install torch torchvision
```

> Check [pytorch.org](https://pytorch.org/get-started/locally/) for the command matching your system.

### 4. Run the app

```bash
streamlit run app.py --server.maxUploadSize 1000
```

Open **http://localhost:8501** in your browser. 🎉

---

## 📦 Model Weights

| Component | File | Status | How to get it |
|---|---|---|---|
| Players | `models/yolov8n.pt` | ✅ Pretrained (COCO) | Downloaded automatically on first run |
| Tracking | ByteTrack | ✅ Built into Ultralytics | Nothing to install |
| Ball | `models/tennis_ball.pt` | ⚠️ You provide | A YOLO model trained on tennis balls (class name must contain "ball"). Search Roboflow Universe / Hugging Face, check the licence, or train your own with `yolo detect train` |
| Ball (fallback) | COCO "sports ball" | 🧪 Experimental | Works without extra files but rarely detects a small tennis ball |
| Referee | custom class | 🧪 Experimental | Only if your custom model has a `referee` / `umpire` class |
| Shot CNN | `models/shot_cnn.pt` | ❌ Unavailable until trained | See [Training the Shot Classifier](#-training-the-shot-classifier) |

> Large weight files are **not** stored in this repo. Place them in the `models/` folder next to `app.py`.

---

## 🕹️ Using the App

1. **Open the Home page** and upload an MP4 / AVI / MOV video.
2. Check the **metadata cards** (duration, FPS, resolution, frames) and the preview.
3. In the **sidebar**, pick a preset: **⚡ Fast**, **⚖️ Balanced** or **🔬 Detailed**.
4. Adjust the **court region** sliders so only the court area counts for players (this matters for accuracy).
5. Click **🚀 Start Analysis** and watch the live progress, FPS and ETA.
6. When finished, the app jumps to the **Dashboard**.
7. Download the **annotated video**, **CSV**, **JSON** and **report**.

> 💡 For a first test, use a **30–60 second clip** and the **Fast** preset.

---

## 📊 What the Dashboard Shows

| Tab | Contents |
|---|---|
| **Players** | Coverage comparison, distance and speed charts, **movement heatmaps** for both players, speed-over-time |
| **Ball** | **Trajectory** coloured by time, hit markers (★) and bounce markers (◆), ball statistics |
| **Shots** | Shot distribution chart (if CNN loaded) or hit candidates per player |
| **Videos & downloads** | Original vs annotated video, download button |
| **Match report** | Written report (downloadable `.md`) |
| **Data** | Per-frame table, CSV and JSON downloads |

---

## 📏 Measured vs Estimated Statistics

| ✅ Measured (direct model output) | 📐 Estimated (derived, approximate) |
|---|---|
| Frames where each player was detected, coverage % | Distance covered (image space, rough metres) |
| Detection confidence | Speed and % of time moving |
| ByteTrack IDs and ID changes | Heatmap positions (foot point) |
| Raw and accepted ball detections | Ball trajectory, interpolated points, ball speed (px/s) |
| Referee detections (if class exists) | Hit / bounce candidates and Player 1 / 2 roles |

> ⚠️ No camera calibration or court homography is used. Distances are in image coordinates; "metres" are rough and depend on the baseline-width slider.

---

## ⚙️ Performance Tuning

| Preset | Frame sampling | Processing width | Best for |
|---|---|---|---|
| ⚡ Fast | every 3rd frame | 960 px | demos, CPU-only laptops |
| ⚖️ Balanced | every 2nd frame | 1280 px | default on GTX 1650 |
| 🔬 Detailed | every frame | 1280 px | best tracking, slowest |

Other controls: player/ball confidence, YOLO input sizes, "analyse first N seconds", FP16 (GPU), gap interpolation length, court region, net line, referee heuristic.

---

## 🧪 Training the Shot Classifier

The CNN takes **8 grayscale 64×64 crops** of a player (stacked as channels) and predicts one of: **Forehand, Backhand, Serve, Volley, Smash**.

**1. Prepare data** (short clips, ~1 s, cropped around a single player):

```text
dataset/
├── forehand/  *.mp4
├── backhand/  *.mp4
├── serve/     *.mp4
├── volley/    *.mp4
└── smash/     *.mp4
```

Use several hundred varied clips per class for useful accuracy.

**2. Train:**

```bash
python app.py train dataset 40
```

**3.** The best checkpoint is saved to `models/shot_cnn.pt`. Restart the app and shot classification activates automatically.

---

## 🌐 Sharing a Demo

| Method | How | Limitations |
|---|---|---|
| **Local** | `streamlit run app.py` | Only you can see it |
| **Same Wi-Fi** | `streamlit run app.py --server.address 0.0.0.0`, allow the port in Windows Firewall, share `http://<your-LAN-IP>:8501` | Laptop must stay on; guest networks may block access |
| **Public link** | Cloudflare Tunnel or ngrok to `localhost:8501` | Still runs on your laptop; temporary link |
| **Cloud hosting** | Streamlit Community Cloud / Hugging Face Spaces | Usually CPU-only, very slow for YOLO; use short or pre-processed demos. A GPU server is needed for real use |

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` not recognised | Activate the venv, or run `python -m streamlit run app.py` |
| Annotated video won't play in browser | `pip install imageio-ffmpeg` |
| `lap` / `lapx` errors | `pip install lapx` |
| CUDA out of memory | Use the **Fast** preset or lower the YOLO input size |
| Running on CPU unexpectedly | `pip list` should show `torch ... +cu121`, not `+cpu` |
| No ball detections | Use tennis-specific ball weights and a larger ball input size |
| Players not picked correctly | Adjust the **court region** and **net line** sliders |
| Upload rejected as too large | Add `--server.maxUploadSize 1000` |

---

## ⚠️ Limitations

- Ball tracking quality depends entirely on the ball weights you use; the COCO fallback is weak.
- Shot classification is **unavailable** until you train and add `shot_cnn.pt`; accuracy depends on your data.
- *Player 1 / Player 2* mean **near / far side** in the camera view; identities are not re-linked after changeovers.
- No court calibration: distances and speeds are approximate.
- Works best with a fixed, behind-baseline broadcast-style camera.
- Hit and bounce detection is heuristic and can produce false positives or misses.
- Frame sampling speeds things up but may miss very fast events.

---

## 🗺️ Roadmap

- [ ] Tennis-specific ball detector with tile-based (small-object) inference
- [ ] Court-line detection and homography for true court coordinates and real metres
- [ ] Pose estimation to improve shot classification and detect serves
- [ ] Player re-identification across changeovers
- [ ] Rally / point segmentation and serve statistics
- [ ] GPU-backed public deployment

---

## 🤖 AI Assistance Disclosure

This project was built with the help of AI assistants. **Claude (Anthropic) and ChatGPT (OpenAI)** were used for planning the architecture, generating and refining code, and writing documentation. The author is responsible for running, testing and presenting the project. The app was smoke-tested with simulated detectors; accuracy on real footage should be verified with your own videos and model weights.

---

## 📄 Documentation

Full documentation (architecture, features, setup, limitations, demo guide, glossary):
**[AI_Tennis_Match_Analyzer_Documentation.pdf](AI_Tennis_Match_Analyzer_Documentation.pdf)**

---

## 👤 Author

**YOUR NAME**
🎓 YOUR COLLEGE / COMPANY
🔗 [LinkedIn](https://www.linkedin.com/in/YOUR_PROFILE) · [GitHub](https://github.com/YOUR_USERNAME) · ✉️ your.email@example.com

---

## 📜 License

Released under the **MIT License**. See `LICENSE` for details.
Ultralytics YOLO is licensed separately (AGPL-3.0 / enterprise); review its terms before commercial use.

---

<div align="center">

⭐ **If you like this project, give it a star!** ⭐

</div>
