"""
AI Tennis Match Analyzer  --  single-file Streamlit application
=================================================================
Run:      streamlit run app.py --server.maxUploadSize 1000
Train:    python app.py train <dataset_dir> [epochs]      (optional shot-CNN trainer)

Pipeline
--------
 1. OpenCV reads the uploaded video (validated first), frames are sub-sampled and resized.
 2. YOLO (Ultralytics) + ByteTrack detect/track people  -> per-frame person boxes with track IDs.
 3. A separate YOLO model (tennis-ball weights, or COCO "sports ball" fallback) detects the ball.
 4. Post-processing: player role assignment (near/far side), gap filling, ball outlier gating,
    hit / bounce candidate detection from ball-velocity direction changes.
 5. Optional CNN shot classifier (needs YOLO-independent trained weights at models/shot_cnn.pt).
 6. Annotated video rendering (OpenCV) + Plotly dashboard + downloadable report/CSV/JSON.

Status of each component (also shown in the app):
  * Player detection ........ PRETRAINED (COCO YOLO 'person')            -> works out of the box
  * Player tracking ......... ByteTrack (built into Ultralytics)         -> works out of the box
  * Ball detection .......... needs TENNIS-SPECIFIC weights (recommended); COCO fallback = EXPERIMENTAL
  * Referee ................. only if your custom model has a referee/umpire class; else EXPERIMENTAL heuristic
  * Shot classification ..... needs YOUR trained CNN weights; otherwise UNAVAILABLE (nothing is faked)
"""
from __future__ import annotations

import atexit
import importlib.util
import inspect
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    print("Streamlit is not installed.  Run:  pip install streamlit")
    sys.exit(1)

TRAIN_MODE = len(sys.argv) > 1 and sys.argv[1] == "train"

# --------------------------------------------------------------------------------------
# Dependency check (friendly message instead of a stack trace)
# --------------------------------------------------------------------------------------
REQUIRED = {"cv2": "opencv-python", "numpy": "numpy", "pandas": "pandas", "plotly": "plotly",
            "PIL": "pillow", "ultralytics": "ultralytics", "torch": "torch", "lap": "lapx"}


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


_missing = [pkg for mod, pkg in REQUIRED.items() if not _has(mod)]
if not TRAIN_MODE:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx() is None:
        print("This is a Streamlit app. Start it with:\n    streamlit run app.py")
        sys.exit(0)
    st.set_page_config(page_title="AI Tennis Match Analyzer", page_icon="🎾", layout="wide")
    if _missing:
        st.error("Missing Python packages: " + ", ".join(_missing))
        st.code("pip install " + " ".join(_missing))
        st.stop()
elif _missing:
    print("Missing packages:", ", ".join(_missing))
    sys.exit(1)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from PIL import Image  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

ss = st.session_state

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
BALL_WEIGHTS = MODEL_DIR / "tennis_ball.pt"      # custom tennis-ball YOLO weights (you provide)
SHOT_WEIGHTS = MODEL_DIR / "shot_cnn.pt"         # trained shot CNN (produced by `python app.py train`)
SUPPORTED_EXT = {".mp4", ".avi", ".mov"}
SHOT_CLASSES = ["Forehand", "Backhand", "Serve", "Volley", "Smash"]
SEQ_LEN, CROP = 8, 64                             # CNN input: 8 grayscale 64x64 player crops
PLAYER_NAMES = {"person", "player", "tennis player", "tennis-player", "tennis_player"}
REFEREE_NAMES = {"referee", "umpire", "judge", "line judge"}
BALL_NAMES = {"sports ball", "ball", "tennis ball", "tennis-ball", "tennis_ball", "tennisball"}
COL = {1: (255, 200, 0), 2: (60, 140, 255), "ball": (0, 255, 120), "ref": (230, 230, 230)}  # BGR
HEX = {1: "#00c8ff", 2: "#ff8c3c", "ball": "#78ff00"}
PRESETS = {
    "⚡ Fast": dict(stride=3, pw=960, imgsz=640, ball_imgsz=960),
    "⚖️ Balanced": dict(stride=2, pw=1280, imgsz=800, ball_imgsz=1280),
    "🔬 Detailed": dict(stride=1, pw=1280, imgsz=960, ball_imgsz=1280),
}
BALL_OPTS = {
    "tennis": "Tennis-ball weights (models/tennis_ball.pt)",
    "coco": "COCO 'sports ball' (experimental, low recall)",
    "off": "Disabled",
}
PAGES = ["🏠 Home", "🎬 Analysis", "📊 Dashboard", "🧠 Models & Help"]

_sig = inspect.signature(st.plotly_chart).parameters
STRETCH = {"width": "stretch"} if "width" in _sig else {"use_container_width": True}


# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
CSS = """
<style>
:root{--bg:#0a0f1c;--card:#111a2e;--line:#1f2b47;--acc:#00e5a8;--acc2:#3aa0ff;--txt:#e6ecf8;--mut:#8a97b3}
.stApp{background:radial-gradient(1200px 600px at 10% -10%,#12213d 0%,var(--bg) 55%);color:var(--txt);
  font-family:Inter,"Segoe UI",system-ui,-apple-system,Roboto,sans-serif}
section[data-testid="stSidebar"]{background:#0c1426;border-right:1px solid var(--line)}
h1,h2,h3,h4{color:var(--txt);letter-spacing:-.01em}
.hero{padding:28px 32px;border-radius:18px;border:1px solid var(--line);margin-bottom:18px;
  background:linear-gradient(135deg,#102244 0%,#0d1830 60%,#0a2a2a 100%)}
.hero h1{margin:0 0 6px 0;font-size:2.2rem}
.hero .tag{color:var(--acc);font-weight:600;font-size:.8rem;letter-spacing:.12em;text-transform:uppercase}
.hero p{color:var(--mut);margin:.4rem 0 0 0;max-width:900px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;height:100%}
.kpi-l{color:var(--mut);font-size:.72rem;text-transform:uppercase;letter-spacing:.08em}
.kpi-v{font-size:1.65rem;font-weight:700;line-height:1.25}
.kpi-s{color:var(--mut);font-size:.75rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin-bottom:12px}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.68rem;font-weight:700;letter-spacing:.06em;margin-right:6px}
.b-m{background:#0f3d33;color:#2dffc0;border:1px solid #1b6b58}
.b-e{background:#3d3210;color:#ffd04d;border:1px solid #6b5a1b}
.b-x{background:#3a1c4a;color:#d9a0ff;border:1px solid #6a3a86}
.b-n{background:#3d1520;color:#ff7a90;border:1px solid #7a2a3c}
.b-p{background:#12304f;color:#7cc4ff;border:1px solid #24527f}
div[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
.stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid var(--line);font-weight:600}
.stButton>button[kind="primary"]{background:linear-gradient(90deg,#00c896,#2d8cff);border:0;color:#04101a}
</style>
"""


def badge(kind: str) -> str:
    m = {"m": ("MEASURED", "b-m"), "e": ("ESTIMATED", "b-e"), "x": ("EXPERIMENTAL", "b-x"),
         "n": ("UNAVAILABLE", "b-n"), "p": ("PRETRAINED", "b-p")}[kind]
    return f'<span class="badge {m[1]}">{m[0]}</span>'


def kpi(label: str, value, sub: str = "", color: str = "#00e5a8") -> str:
    return (f'<div class="kpi"><div class="kpi-l">{label}</div>'
            f'<div class="kpi-v" style="color:{color}">{value}</div><div class="kpi-s">{sub}</div></div>')


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------
@dataclass
class Cfg:
    stride: int
    pw: int
    imgsz: int
    ball_imgsz: int
    p_conf: float
    b_conf: float
    max_sec: int
    person_weights: str
    ball_source: str
    roi_x: tuple
    roi_y: tuple
    net_y: int
    max_gap: int
    ref_heur: bool
    half: bool
    court_frac: int
    shot_conf: float


def init_state():
    d = dict(PRESETS["⚖️ Balanced"])
    d.update(preset="⚖️ Balanced", p_conf=0.35, b_conf=0.15, max_sec=0, person_weights="yolov8n.pt",
             ball_source="tennis" if BALL_WEIGHTS.exists() else "coco", roi_x=(8, 92), roi_y=(12, 98),
             net_y=45, max_gap=6, ref_heur=False, half=False, court_frac=60, shot_conf=0.5,
             nav_radio=PAGES[0], run_requested=False, results=None, vinfo=None, verr=None, upload_key=None)
    for k, v in d.items():
        ss.setdefault(k, v)


def apply_preset():
    for k, v in PRESETS[ss.preset].items():
        ss[k] = v


def get_cfg() -> Cfg:
    return Cfg(**{f: ss[f] for f in Cfg.__dataclass_fields__})


def goto(page: str):
    ss["goto"] = page


def request_run():
    ss.run_requested = True
    ss["goto"] = PAGES[1]


# --------------------------------------------------------------------------------------
# Temp storage
# --------------------------------------------------------------------------------------
@st.cache_resource
def _workdirs() -> list:
    dirs: list = []
    atexit.register(lambda: [shutil.rmtree(d, ignore_errors=True) for d in dirs])
    return dirs


def workdir() -> Path:
    if "workdir" not in ss or not Path(ss.workdir).exists():
        ss.workdir = tempfile.mkdtemp(prefix="tennis_ai_")
        _workdirs().append(ss.workdir)
    return Path(ss.workdir)


def clear_temp():
    d = ss.get("workdir")
    if d:
        shutil.rmtree(d, ignore_errors=True)
    for k in ("workdir", "results", "vinfo", "verr", "upload_key"):
        ss[k] = None
    ss.pop("workdir", None)


# --------------------------------------------------------------------------------------
# PHASE 2 - video validation
# --------------------------------------------------------------------------------------
@dataclass
class VideoInfo:
    path: str
    name: str
    fps: float
    frames: int
    width: int
    height: int
    duration: float
    size_mb: float
    warnings: list


def validate_video(path: Path, name: str):
    """Return (VideoInfo, None) or (None, error message)."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXT:
        return None, f"Unsupported format '{ext}'. Supported: MP4, AVI, MOV."
    size_mb = path.stat().st_size / 1e6
    if size_mb < 0.01:
        return None, "The file is empty."
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None, "OpenCV cannot open this file (corrupted, or codec unsupported). Try re-encoding to H.264 MP4."
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        warns = []
        if w <= 0 or h <= 0:
            return None, "No video stream found (zero frame size)."
        ok, _ = cap.read()
        if not ok:
            return None, "The video stream could not be decoded (first frame unreadable)."
        if fps <= 0 or fps > 240 or math.isnan(fps):
            fps = 25.0
            warns.append("FPS metadata missing/invalid - assuming 25 FPS.")
        if n <= 0:                                   # some containers do not report a frame count
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            n = 0
            while cap.grab():
                n += 1
            warns.append("Frame count was missing; counted manually.")
        else:                                        # corruption probe: can we decode mid/late frames?
            for frac in (0.5, 0.95):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
                if not cap.read()[0]:
                    warns.append(f"Frame at {int(frac * 100)}% could not be decoded - file may be partially corrupted.")
                    break
        if n < 5:
            return None, "Video has fewer than 5 frames."
        dur = n / fps
        if size_mb > 500:
            warns.append(f"Large file ({size_mb:.0f} MB). Use 'Analyse only first N seconds' for quicker runs.")
        if dur > 600:
            warns.append(f"Long video ({dur / 60:.1f} min). Consider frame sampling >= 3 or a time limit.")
        if max(w, h) > 1920:
            warns.append("Resolution above 1080p - frames are downscaled before detection.")
        return VideoInfo(str(path), name, fps, n, w, h, dur, size_mb, warns), None
    finally:
        cap.release()


def handle_upload(up):
    if up is None:
        ss.vinfo, ss.verr, ss.upload_key = None, None, None
        return
    key = (up.name, up.size)
    if ss.upload_key == key:
        return
    ss.results = None
    d = workdir()
    for old in d.glob("input_*"):
        old.unlink(missing_ok=True)
    dst = d / f"input_{int(time.time())}{Path(up.name).suffix.lower()}"
    with open(dst, "wb") as f:
        f.write(up.getbuffer())
    ss.vinfo, ss.verr = validate_video(dst, up.name)
    ss.upload_key = key


# --------------------------------------------------------------------------------------
# PHASE 3 - models, detection and tracking
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLO weights (first run may download them)...")
def load_yolo(weights: str, tag: str):
    from ultralytics import YOLO
    p = Path(weights)
    if not p.is_absolute():
        p = MODEL_DIR / p.name
    if not p.exists():
        try:  # downloads official Ultralytics assets such as yolov8n.pt straight into ./models
            from ultralytics.utils.downloads import attempt_download_asset
            attempt_download_asset(str(p))
        except Exception:
            pass
    if p.exists():
        return YOLO(str(p))
    if Path(weights).is_absolute():
        raise FileNotFoundError(f"Weights not found: {weights}")
    return YOLO(Path(weights).name)  # last resort: Ultralytics auto-download to working dir


def class_ids(model, names: set) -> list:
    return [int(i) for i, n in model.names.items() if str(n).lower() in names]


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def device_label() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU: {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return "CPU"


def quick_draw(frame, persons, ball):
    """Cheap live-preview overlay (raw detections, before role assignment)."""
    img = frame.copy()
    for (t, x1, y1, x2, y2, c, role) in persons:
        col = COL["ref"] if role == "referee" else (200, 200, 200)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.putText(img, f"#{t} {c:.2f}", (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    if ball:
        cv2.circle(img, (int(ball[0]), int(ball[1])), 8, COL["ball"], 2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def detect_and_track(info: VideoInfo, cfg: Cfg, ui: dict):
    """Pass 1: run YOLO+ByteTrack (people) and YOLO (ball) on sampled frames. Returns raw records."""
    cuda = cuda_available()
    dev, half = (0 if cuda else "cpu"), bool(cfg.half and cuda)

    pm = load_yolo(cfg.person_weights, "person")
    pm.predictor = None                                  # force a fresh ByteTrack state for this video
    pids, rids = class_ids(pm, PLAYER_NAMES), class_ids(pm, REFEREE_NAMES)
    if not pids:
        raise RuntimeError(f"'{cfg.person_weights}' has no person/player class (classes: {list(pm.names.values())[:10]}...)")

    bm, bids = None, []
    if cfg.ball_source != "off":
        wts = str(BALL_WEIGHTS) if cfg.ball_source == "tennis" else "yolov8n.pt"
        bm = load_yolo(wts, "ball")
        bids = class_ids(bm, BALL_NAMES)
        if not bids:
            raise RuntimeError("Ball model has no ball class (expected a class named e.g. 'tennis ball'/'sports ball').")

    scale = min(1.0, cfg.pw / info.width)
    W, H = int(round(info.width * scale)), int(round(info.height * scale))
    last = info.frames if cfg.max_sec <= 0 else min(info.frames, int(cfg.max_sec * info.fps))
    todo = max(1, math.ceil(last / cfg.stride))

    cap = cv2.VideoCapture(info.path)
    records, first, idx, t0 = [], None, 0, time.time()
    try:
        while idx < last:
            if not cap.grab():
                break
            if idx % cfg.stride == 0:
                ok, frame = cap.retrieve()
                if ok:
                    if scale < 1:
                        frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
                    res = pm.track(frame, persist=True, tracker="bytetrack.yaml", conf=cfg.p_conf, iou=0.5,
                                   imgsz=cfg.imgsz, classes=pids + rids, device=dev, half=half, verbose=False)[0]
                    persons = []
                    if res.boxes is not None and len(res.boxes):
                        xyxy = res.boxes.xyxy.cpu().numpy()
                        cf = res.boxes.conf.cpu().numpy()
                        cl = res.boxes.cls.cpu().numpy().astype(int)
                        ids = (res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None
                               else -np.ones(len(cf), int))
                        for b, c, k, t in zip(xyxy, cf, cl, ids):
                            persons.append((int(t), float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c),
                                            "referee" if int(k) in rids else "player"))
                    ball = None
                    if bm is not None:
                        rb = bm.predict(frame, conf=cfg.b_conf, imgsz=cfg.ball_imgsz, classes=bids, device=dev,
                                        half=half, verbose=False)[0]
                        if rb.boxes is not None and len(rb.boxes):
                            j = int(rb.boxes.conf.argmax())
                            x1, y1, x2, y2 = [float(v) for v in rb.boxes.xyxy[j].tolist()]
                            ball = ((x1 + x2) / 2, (y1 + y2) / 2, float(rb.boxes.conf[j]), x2 - x1, y2 - y1)
                    records.append(dict(fi=idx, t=idx / info.fps, persons=persons, ball=ball))
                    if first is None:
                        first = frame.copy()
                    k = len(records)
                    if k % 4 == 1:
                        ui["preview"].image(quick_draw(frame, persons, ball), caption="Live detections (raw)", **STRETCH)
                    if k % 2 == 0 or k == todo:
                        el = time.time() - t0
                        eta = el / k * (todo - k)
                        ui["bar"].progress(min(0.80, 0.80 * k / todo),
                                           text=f"Detecting & tracking: frame {k}/{todo}  |  {k / el:.1f} FPS  |  ETA {eta:.0f}s")
            idx += 1
    finally:
        cap.release()
    if not records:
        raise RuntimeError("No frames could be processed.")
    return records, W, H, scale, first, time.time() - t0


# --------------------------------------------------------------------------------------
# Post-processing: roles, gap filling, ball cleaning, hit detection, statistics
# --------------------------------------------------------------------------------------
def fill_gaps(a: np.ndarray, max_gap: int):
    """Linear interpolation across NaN gaps of <= max_gap rows. Returns (filled, interpolated_mask)."""
    a = a.copy()
    interp = np.zeros(len(a), bool)
    valid = np.where(~np.isnan(a).any(axis=1))[0]
    for s, e in zip(valid[:-1], valid[1:]):
        gap = e - s - 1
        if 0 < gap <= max_gap:
            for k in range(a.shape[1]):
                a[s + 1:e, k] = np.linspace(a[s, k], a[e, k], gap + 2)[1:-1]
            interp[s + 1:e] = True
    return a, interp


def assign_roles(records, cfg: Cfg, W: int, H: int):
    """Player 1 = near-side player (lower in image), Player 2 = far-side player.
    Chosen per frame from person detections inside the court region (largest box per side)."""
    n = len(records)
    box = {r: np.full((n, 4), np.nan) for r in (1, 2)}
    conf = {r: np.full(n, np.nan) for r in (1, 2)}
    tid = {r: np.full(n, -1, int) for r in (1, 2)}
    rx0, rx1 = cfg.roi_x[0] / 100 * W, cfg.roi_x[1] / 100 * W
    ry0, ry1 = cfg.roi_y[0] / 100 * H, cfg.roi_y[1] / 100 * H
    net, min_h = cfg.net_y / 100 * H, 0.035 * H
    ref_box, ref_tid = np.full((n, 4), np.nan), np.full(n, -1, int)
    for i, rec in enumerate(records):
        best = {1: None, 2: None}
        rbest = None
        for (t, x1, y1, x2, y2, c, role) in rec["persons"]:
            if role == "referee":
                if rbest is None or c > rbest[5]:
                    rbest = (t, x1, y1, x2, y2, c)
                continue
            fx, fy = (x1 + x2) / 2, y2
            if not (rx0 <= fx <= rx1 and ry0 <= fy <= ry1) or (y2 - y1) < min_h:
                continue
            side = 1 if fy > net else 2
            area = (x2 - x1) * (y2 - y1)
            if best[side] is None or area > best[side][0]:
                best[side] = (area, t, x1, y1, x2, y2, c)
        for r in (1, 2):
            if best[r]:
                _, t, x1, y1, x2, y2, c = best[r]
                box[r][i], conf[r][i], tid[r][i] = (x1, y1, x2, y2), c, t
        if rbest:
            ref_box[i], ref_tid[i] = rbest[1:5], rbest[0]
    ref_mode = "model" if (~np.isnan(ref_box[:, 0])).any() else "none"
    if ref_mode == "none" and cfg.ref_heur:
        ref_box, ref_tid, ok = referee_heuristic(records, tid, cfg, W, H)
        ref_mode = "heuristic" if ok else "none"
    return box, conf, tid, dict(box=ref_box, tid=ref_tid, mode=ref_mode)


def referee_heuristic(records, tid, cfg: Cfg, W: int, H: int):
    """EXPERIMENTAL: a long-lived, nearly stationary person outside the player roles, near the net line."""
    n = len(records)
    tracks: dict = {}
    for i, rec in enumerate(records):
        for (t, x1, y1, x2, y2, c, role) in rec["persons"]:
            if t >= 0 and role == "player":
                tracks.setdefault(t, []).append((i, x1, y1, x2, y2))
    used = np.concatenate([tid[1], tid[2]])
    best = None
    for t, v in tracks.items():
        if len(v) < 0.25 * n or (used == t).sum() / len(v) > 0.2:
            continue
        a = np.array(v, float)
        fx, fy = (a[:, 1] + a[:, 3]) / 2, a[:, 4]
        if max(fx.std(), fy.std()) > 0.03 * W or abs(np.median(fy) - cfg.net_y / 100 * H) > 0.2 * H:
            continue
        if best is None or len(v) > len(tracks[best]):
            best = t
    rb, rt = np.full((n, 4), np.nan), np.full(n, -1, int)
    if best is None:
        return rb, rt, False
    for (i, x1, y1, x2, y2) in tracks[best]:
        rb[i], rt[i] = (x1, y1, x2, y2), best
    return rb, rt, True


def clean_ball(records, cfg: Cfg, W: int, dt: float):
    """Pick the best ball candidate per frame and reject physically implausible jumps."""
    n = len(records)
    xy, cf = np.full((n, 2), np.nan), np.full(n, np.nan)
    raw, last, last_i, rej = 0, None, -1, 0
    max_speed = 2.0 * W                                   # px/s gate (2 frame-widths per second)
    for i, rec in enumerate(records):
        b = rec["ball"]
        if b is None:
            continue
        raw += 1
        x, y, c = b[0], b[1], b[2]
        if last is not None and math.hypot(x - last[0], y - last[1]) > max_speed * dt * (i - last_i) and rej < 5:
            rej += 1
            continue
        rej, last, last_i = 0, (x, y), i
        xy[i], cf[i] = (x, y), c
    return xy, cf, raw


def detect_events(bxy, boxes, dt: float, W: int):
    """ESTIMATED hit/bounce candidates from sharp changes in ball direction.
    A direction change close to a player's box = hit; elsewhere = bounce candidate."""
    n, k = len(bxy), 2
    ok = ~np.isnan(bxy).any(1)
    min_gap = max(2, int(0.35 / dt))
    min_move = 0.004 * W
    cand = []
    for i in range(k, n - k):
        if not (ok[i - k] and ok[i] and ok[i + k]):
            continue
        v1, v2 = bxy[i] - bxy[i - k], bxy[i + k] - bxy[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < min_move or n2 < min_move:
            continue
        cosang = float(v1 @ v2 / (n1 * n2))
        if cosang < 0.2:                                  # direction change > ~78 degrees
            cand.append((i, cosang))
    clusters: list = []
    for c in cand:
        if clusters and c[0] - clusters[-1][-1][0] <= min_gap:
            clusters[-1].append(c)
        else:
            clusters.append([c])
    hits, bounces = [], []
    for cl in clusters:
        i, _ = min(cl, key=lambda c: c[1])
        bx, by = bxy[i]
        best = None
        for r in (1, 2):
            b = boxes[r][i]
            if np.isnan(b[0]):
                continue
            dx, dy = max(b[0] - bx, 0, bx - b[2]), max(b[1] - by, 0, by - b[3])
            d = math.hypot(dx, dy)
            if d <= 0.45 * (b[3] - b[1]) and (best is None or d < best[1]):
                best = (r, d)
        item = dict(idx=int(i), ball_x=float(bx), ball_y=float(by))
        if best:
            item.update(player=best[0], shot="Unclassified", shot_conf=None)
            hits.append(item)
        else:
            bounces.append(item)
    return hits, bounces


def movement_stats(foot, t, W: int, cfg: Cfg):
    """Distance / speed from smoothed foot-point path (pixels, then normalised to frame widths)."""
    f = pd.DataFrame(foot).rolling(5, center=True, min_periods=1).mean().to_numpy(copy=True)
    f[np.isnan(foot[:, 0])] = np.nan
    n = len(f)
    speed = np.full(n, np.nan)
    dist = 0.0
    dts = np.diff(t)
    for i in range(n - 1):
        if np.isnan(f[i, 0]) or np.isnan(f[i + 1, 0]) or dts[i] <= 0:
            continue
        step = float(np.hypot(*(f[i + 1] - f[i])))
        if step > 0.25 * W:                              # tracking glitch / identity swap
            continue
        dist += step
        speed[i + 1] = step / dts[i]
    v = speed[~np.isnan(speed)]
    m_per_px = 10.97 / (cfg.court_frac / 100 * W)
    out = dict(distance_px=round(dist, 1), distance_frame_widths=round(dist / W, 3),
               distance_m_rough=round(dist * m_per_px, 1),
               mean_speed_px_s=round(float(v.mean()), 1) if len(v) else 0.0,
               p95_speed_px_s=round(float(np.percentile(v, 95)), 1) if len(v) else 0.0,
               mean_speed_widths_s=round(float(v.mean()) / W, 4) if len(v) else 0.0,
               pct_time_moving=round(float((v > 0.015 * W).mean() * 100), 1) if len(v) else 0.0)
    return out, speed


def analyze(records, info: VideoInfo, cfg: Cfg, W: int, H: int) -> dict:
    n = len(records)
    fi = np.array([r["fi"] for r in records])
    t = fi / info.fps
    dt = cfg.stride / info.fps
    box, conf, tid, ref = assign_roles(records, cfg, W, H)

    fbox, foot, status, mstats, speed, idinfo = {}, {}, {}, {}, {}, {}
    for r in (1, 2):
        fb, interp = fill_gaps(box[r], cfg.max_gap)
        fbox[r] = fb
        foot[r] = np.c_[(fb[:, 0] + fb[:, 2]) / 2, fb[:, 3]]
        det = ~np.isnan(box[r][:, 0])
        status[r] = np.where(det, "detected", np.where(interp, "interpolated", "missing"))
        mstats[r], speed[r] = movement_stats(foot[r], t, W, cfg)
        ids = tid[r][det]
        counts = {int(k): int(v) for k, v in zip(*np.unique(ids, return_counts=True))}
        switches = int((np.diff(ids) != 0).sum()) if len(ids) > 1 else 0
        idinfo[r] = dict(detected_frames=int(det.sum()), interpolated_frames=int(interp.sum()),
                         coverage_pct=round(100 * det.mean(), 1), track_ids=counts, id_switches=switches,
                         mean_conf=round(float(np.nanmean(conf[r])), 3) if det.any() else None)

    bxy_raw, bconf, braw = clean_ball(records, cfg, W, dt)
    bxy, binterp = fill_gaps(bxy_raw, 4)
    bdet = ~np.isnan(bxy_raw[:, 0])
    bstat = np.where(bdet, "detected", np.where(binterp, "interpolated", "missing"))
    hits, bounces = detect_events(bxy, fbox, dt, W) if cfg.ball_source != "off" else ([], [])
    for e in hits + bounces:
        e["time_s"] = float(t[e["idx"]])
        e["frame"] = int(fi[e["idx"]])

    steps = np.hypot(*np.diff(bxy, axis=0).T) if n > 1 else np.array([])
    steps = steps[~np.isnan(steps)]
    ball = dict(raw_detections=braw, accepted_after_gating=int(bdet.sum()),
                rejected_outliers=int(braw - bdet.sum()), interpolated_frames=int(binterp.sum()),
                detection_rate_pct=round(100 * bdet.mean(), 1),
                mean_conf=round(float(np.nanmean(bconf)), 3) if bdet.any() else None,
                trajectory_len_px=round(float(steps.sum()), 1),
                mean_speed_px_s=round(float(steps.mean() / dt), 1) if len(steps) else 0.0)

    ref_det = ~np.isnan(ref["box"][:, 0])
    df = pd.DataFrame(dict(frame=fi, time_s=np.round(t, 3)))
    for r in (1, 2):
        df[f"p{r}_x"], df[f"p{r}_y"] = np.round(foot[r][:, 0], 1), np.round(foot[r][:, 1], 1)
        df[f"p{r}_track_id"], df[f"p{r}_conf"] = tid[r], np.round(conf[r], 3)
        df[f"p{r}_status"] = status[r]
        df[f"p{r}_speed_px_s"] = np.round(speed[r], 1)
    df["ball_x"], df["ball_y"] = np.round(bxy[:, 0], 1), np.round(bxy[:, 1], 1)
    df["ball_conf"], df["ball_status"] = np.round(bconf, 3), bstat
    df["referee_detected"] = ref_det

    return dict(n=n, fi=fi, t=t, dt=dt, W=W, H=H, box=fbox, foot=foot, status=status, speed=speed, tid=tid, conf=conf,
                ref=ref, bxy=bxy, bstat=bstat, hits=hits, bounces=bounces, idinfo=idinfo, mstats=mstats, ball=ball, df=df)


# --------------------------------------------------------------------------------------
# PHASE 4 - CNN shot classifier (integration interface + trainer)
# --------------------------------------------------------------------------------------
def build_cnn(num_classes: int, seq: int = SEQ_LEN):
    """Small 2-D CNN. Input = `seq` grayscale 64x64 crops of the player stacked as channels."""
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))
    return nn.Sequential(blk(seq, 32), blk(32, 64), blk(64, 128), blk(128, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))


@st.cache_resource(show_spinner=False)
def load_shot_cnn(path: str, mtime: float):
    import torch
    ck = torch.load(path, map_location="cpu")
    net = build_cnn(len(ck["classes"]), int(ck.get("seq", SEQ_LEN)))
    net.load_state_dict(ck["state_dict"])
    return net.eval(), list(ck["classes"]), int(ck.get("seq", SEQ_LEN))


def shot_model_status():
    if not SHOT_WEIGHTS.exists():
        return None, "unavailable: models/shot_cnn.pt not found"
    try:
        return load_shot_cnn(str(SHOT_WEIGHTS), SHOT_WEIGHTS.stat().st_mtime), "available (custom-trained)"
    except Exception as e:  # corrupt / incompatible checkpoint
        return None, f"unavailable: could not load checkpoint ({e})"


def extract_clips(path: str, events, boxes, rec_f, scale: float, seq: int):
    """One sequential pass over the video to cut `seq` player-centred 64x64 grayscale crops per event."""
    need: dict = {}
    n = len(rec_f)
    for ei, ev in enumerate(events):
        for slot, j in enumerate(np.clip(np.arange(ev["idx"] - seq // 2 + 1, ev["idx"] + seq // 2 + 1), 0, n - 1)):
            need.setdefault(int(rec_f[j]), []).append((ei, slot, ev["player"], int(j)))
    clips = np.zeros((len(events), seq, CROP, CROP), np.uint8)
    cap, idx = cv2.VideoCapture(path), 0
    try:
        last = max(need) if need else -1
        while idx <= last and cap.grab():
            if idx in need:
                ok, fr = cap.retrieve()
                if ok:
                    for ei, slot, role, j in need[idx]:
                        b = boxes[role][j]
                        if np.isnan(b[0]):
                            continue
                        b = b / scale
                        cx, cy, s = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.625 * max(b[2] - b[0], b[3] - b[1])
                        x1, y1, x2, y2 = [int(max(0, v)) for v in (cx - s, cy - s, cx + s, cy + s)]
                        crop = fr[y1:y2, x1:x2]
                        if crop.size:
                            clips[ei, slot] = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (CROP, CROP))
            idx += 1
    finally:
        cap.release()
    return clips


def classify_events(info: VideoInfo, A: dict, scale: float, cfg: Cfg):
    """Fill shot labels on A['hits'] when a trained CNN is available. Never invents labels."""
    model, msg = shot_model_status()
    A["shot_status"] = msg
    if model is None or not A["hits"]:
        return
    import torch
    net, classes, seq = model
    clips = extract_clips(info.path, A["hits"], A["box"], A["fi"], scale, seq)
    with torch.no_grad():
        probs = torch.softmax(net(torch.from_numpy(clips).float() / 255.0), dim=1).numpy()
    for ev, p in zip(A["hits"], probs):
        k = int(p.argmax())
        ev["shot_conf"] = round(float(p[k]), 3)
        ev["shot"] = classes[k] if p[k] >= cfg.shot_conf else "Uncertain"


def train_cli(argv):
    """python app.py train <dataset_dir> [epochs]
    dataset_dir/<forehand|backhand|serve|volley|smash>/*.mp4  -- short clips CROPPED AROUND ONE PLAYER."""
    import random
    import torch
    import torch.nn as nn
    ds, epochs = Path(argv[2]), (int(argv[3]) if len(argv) > 3 else 30)
    dirs = {p.name.lower(): p for p in ds.iterdir() if p.is_dir()}
    classes = [c for c in SHOT_CLASSES if c.lower() in dirs]
    if len(classes) < 2:
        sys.exit(f"Need >=2 class folders named like {[c.lower() for c in SHOT_CLASSES]} inside {ds}")
    X, y = [], []
    for ci, c in enumerate(classes):
        for f in sorted(dirs[c.lower()].iterdir()):
            if f.suffix.lower() not in SUPPORTED_EXT:
                continue
            cap, frames = cv2.VideoCapture(str(f)), []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (CROP, CROP)))
            cap.release()
            if len(frames) >= 2:
                X.append(np.stack([frames[i] for i in np.linspace(0, len(frames) - 1, SEQ_LEN).astype(int)]))
                y.append(ci)
    print(f"Loaded {len(X)} clips, classes={classes}")
    if len(X) < 20:
        sys.exit("Too few clips to train (need hundreds per class for useful accuracy).")
    order = list(range(len(X)))
    random.seed(0)
    random.shuffle(order)
    cut = int(0.8 * len(order))
    Xt = torch.from_numpy(np.stack(X)).float() / 255.0
    yt = torch.tensor(y)
    tr, va = order[:cut], order[cut:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_cnn(len(classes)).to(dev)
    cnt = torch.bincount(yt, minlength=len(classes)).float().clamp(min=1)
    loss_fn = nn.CrossEntropyLoss(weight=(cnt.sum() / cnt / len(classes)).to(dev))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    best = 0.0
    for ep in range(epochs):
        net.train()
        random.shuffle(tr)
        for b in range(0, len(tr), 32):
            ix = tr[b:b + 32]
            xb = (Xt[ix] * (0.8 + 0.4 * torch.rand(len(ix), 1, 1, 1))).clamp(0, 1).to(dev)  # brightness jitter
            opt.zero_grad()
            loss_fn(net(xb), yt[ix].to(dev)).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = (net(Xt[va].to(dev)).argmax(1).cpu() == yt[va]).float().mean().item() if va else 0.0
        print(f"epoch {ep + 1}/{epochs}  val_acc={acc:.3f}")
        if acc >= best:
            best = acc
            torch.save(dict(state_dict={k: v.cpu() for k, v in net.state_dict().items()}, classes=classes, seq=SEQ_LEN),
                       SHOT_WEIGHTS)
    print(f"Saved best model (val_acc={best:.3f}) to {SHOT_WEIGHTS}")


# --------------------------------------------------------------------------------------
# Annotated video rendering (pass 2)
# --------------------------------------------------------------------------------------
def to_h264(src: str, dst: str) -> bool:
    """Browsers cannot play OpenCV's mp4v; transcode to H.264 via the ffmpeg bundled in imageio-ffmpeg."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "-y", "-i", src, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", dst], capture_output=True)
        return r.returncode == 0 and Path(dst).exists()
    except Exception:
        return False


def _label(img, text, org, col):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x, y = int(org[0]), int(max(h + 4, org[1]))
    cv2.rectangle(img, (x, y - h - 4), (x + w + 6, y + 2), col, -1)
    cv2.putText(img, text, (x + 3, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (10, 10, 10), 1, cv2.LINE_AA)


def render_video(info: VideoInfo, A: dict, cfg: Cfg, scale: float, out_dir: Path, ui: dict):
    W, H, n = A["W"], A["H"], A["n"]
    fps_out = max(1.0, info.fps / cfg.stride)
    raw_path, final_path = str(out_dir / "annotated_raw.mp4"), str(out_dir / "annotated.mp4")
    vw = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (W, H))
    if not vw.isOpened():
        raise RuntimeError("OpenCV VideoWriter could not be opened (mp4v codec unavailable).")
    fmap = {int(f): i for i, f in enumerate(A["fi"])}
    hit_by_idx = {}
    for e in A["hits"]:
        for k in range(e["idx"], min(n, e["idx"] + 8)):
            hit_by_idx.setdefault(k, []).append(e)
    cap, idx, last = cv2.VideoCapture(info.path), 0, int(A["fi"][-1])
    try:
        while idx <= last and cap.grab():
            i = fmap.get(idx)
            if i is not None:
                ok, fr = cap.retrieve()
                if ok:
                    if scale < 1:
                        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
                    for r in (1, 2):                                     # trails + boxes
                        pts = A["foot"][r][max(0, i - 25):i + 1]
                        pts = pts[~np.isnan(pts).any(1)].astype(int)
                        if len(pts) > 1:
                            cv2.polylines(fr, [pts.reshape(-1, 1, 2)], False, COL[r], 2, cv2.LINE_AA)
                        b = A["box"][r][i]
                        if not np.isnan(b[0]):
                            det = A["status"][r][i] == "detected"
                            cv2.rectangle(fr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL[r], 2 if det else 1)
                            txt = f"P{r} #{A['tid'][r][i]} {A['conf'][r][i]:.2f}" if det else f"P{r} (interp.)"
                            _label(fr, txt, (b[0], b[1] - 4), COL[r])
                    rb = A["ref"]["box"][i]
                    if not np.isnan(rb[0]):
                        cv2.rectangle(fr, (int(rb[0]), int(rb[1])), (int(rb[2]), int(rb[3])), COL["ref"], 1)
                        _label(fr, "Referee" + ("*" if A["ref"]["mode"] == "heuristic" else ""), (rb[0], rb[1] - 4), COL["ref"])
                    bp = A["bxy"][max(0, i - 12):i + 1]
                    bp = bp[~np.isnan(bp).any(1)].astype(int)
                    if len(bp) > 1:
                        cv2.polylines(fr, [bp.reshape(-1, 1, 2)], False, COL["ball"], 2, cv2.LINE_AA)
                    if not np.isnan(A["bxy"][i, 0]):
                        c = (int(A["bxy"][i, 0]), int(A["bxy"][i, 1]))
                        cv2.circle(fr, c, 7, COL["ball"], 2 if A["bstat"][i] == "detected" else 1, cv2.LINE_AA)
                    for e in hit_by_idx.get(i, []):
                        shot = e["shot"] if e["shot"] != "Unclassified" else "hit"
                        _label(fr, f"{shot.upper()} P{e['player']}", (e["ball_x"] + 10, e["ball_y"] - 12), (0, 220, 255))
                    cv2.rectangle(fr, (0, 0), (W, 26), (20, 14, 10), -1)
                    cv2.putText(fr, f"AI Tennis Match Analyzer | t={A['t'][i]:.2f}s | frame {idx}", (8, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
                    vw.write(fr)
                    if i % 10 == 0:
                        ui["bar"].progress(0.80 + 0.19 * i / n, text=f"Rendering annotated video: {i}/{n}")
            idx += 1
    finally:
        cap.release()
        vw.release()
    ui["bar"].progress(0.99, text="Encoding H.264 for browser playback...")
    if to_h264(raw_path, final_path):
        Path(raw_path).unlink(missing_ok=True)
        return final_path, True
    return raw_path, False


# --------------------------------------------------------------------------------------
# Report / summary
# --------------------------------------------------------------------------------------
def build_summary(info: VideoInfo, cfg: Cfg, A: dict, proc_s: float, model_status: dict) -> dict:
    shots: dict = {}
    for e in A["hits"]:
        shots.setdefault(f"P{e['player']}", {}).setdefault(e["shot"], 0)
        shots[f"P{e['player']}"][e["shot"]] += 1
    return dict(
        video=dict(name=info.name, duration_s=round(info.duration, 2), fps=round(info.fps, 2), frames=info.frames,
                   resolution=f"{info.width}x{info.height}", size_mb=round(info.size_mb, 1)),
        settings=asdict(cfg),
        processing=dict(device=device_label(), seconds=round(proc_s, 1), processed_frames=A["n"],
                        processing_resolution=f"{A['W']}x{A['H']}", effective_fps=round(A["n"] / max(proc_s, 1e-6), 2)),
        measured=dict(players={f"P{r}": A["idinfo"][r] for r in (1, 2)},
                      ball={k: A["ball"][k] for k in ("raw_detections", "accepted_after_gating", "rejected_outliers",
                                                      "detection_rate_pct", "mean_conf")},
                      referee_mode=A["ref"]["mode"]),
        estimated=dict(players={f"P{r}": A["mstats"][r] for r in (1, 2)},
                       ball={k: A["ball"][k] for k in ("interpolated_frames", "trajectory_len_px", "mean_speed_px_s")},
                       hit_candidates=len(A["hits"]), bounce_candidates=len(A["bounces"]),
                       calibration_note=f"Metres assume the doubles baseline (10.97 m) spans {cfg.court_frac}% of frame "
                                        "width; perspective is ignored, so metres are rough."),
        shots=dict(classifier_status=A.get("shot_status", "unavailable"), counts=shots),
        model_status=model_status,
    )


def build_report(S: dict) -> str:
    m, e, p = S["measured"], S["estimated"], S["processing"]
    L = ["# AI Tennis Match Analyzer - Match Report", "",
         f"**Video:** {S['video']['name']}  |  {S['video']['resolution']}  |  {S['video']['duration_s']} s  |  {S['video']['fps']} FPS", "",
         f"**Processing:** {p['processed_frames']} sampled frames (every {S['settings']['stride']}th) at "
         f"{p['processing_resolution']} on {p['device']} in {p['seconds']} s.", "",
         "## 1. Measured (direct model outputs)", ""]
    for k, v in m["players"].items():
        L.append(f"- **{k}** ({'near' if k == 'P1' else 'far'} side): detected in {v['detected_frames']} frames "
                 f"({v['coverage_pct']}% of sampled frames), mean confidence {v['mean_conf']}, "
                 f"track IDs {v['track_ids']}, ID changes {v['id_switches']}.")
    b = m["ball"]
    L += [f"- **Ball:** {b['raw_detections']} raw detections, {b['accepted_after_gating']} kept after plausibility gating "
          f"({b['detection_rate_pct']}% of sampled frames).", f"- **Referee:** {m['referee_mode']}", "",
          "## 2. Estimated (derived; treat as approximate)", ""]
    for k, v in e["players"].items():
        L.append(f"- **{k}:** path length {v['distance_frame_widths']} frame-widths (~{v['distance_m_rough']} m rough), "
                 f"mean speed {v['mean_speed_widths_s']} frame-widths/s, moving {v['pct_time_moving']}% of the time.")
    L += [f"- **Ball:** trajectory length {e['ball']['trajectory_len_px']} px, interpolated frames "
          f"{e['ball']['interpolated_frames']}.", f"- **Hit candidates:** {e['hit_candidates']}; "
          f"**bounce candidates:** {e['bounce_candidates']} (heuristic, from ball direction changes).",
          f"- {e['calibration_note']}", "", "## 3. Shot classification", "",
          f"Status: **{S['shots']['classifier_status']}**."]
    if S["shots"]["counts"]:
        L.append(f"Counts: {S['shots']['counts']}")
    L += ["", "## 4. Limitations", "",
          "- Player 1/2 mean near/far side of the court in the camera view; identities are not re-linked after changeovers.",
          "- Ball detection quality depends entirely on the ball weights used; COCO 'sports ball' is experimental.",
          "- Distances are in image space. No camera calibration is applied.", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------
def _dark(fig, h=420):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,26,46,0.6)",
                      margin=dict(l=10, r=10, t=45, b=10), font=dict(family="Inter, Segoe UI, sans-serif"))
    return fig


def _bg(fig, bg, W, H):
    fig.add_layout_image(dict(source=bg, xref="x", yref="y", x=0, y=0, sizex=W, sizey=H, sizing="stretch",
                              layer="below", opacity=0.9))
    fig.update_xaxes(range=[0, W], showgrid=False, zeroline=False)
    fig.update_yaxes(range=[H, 0], scaleanchor="x", constrain="domain", showgrid=False, zeroline=False)


def heat_fig(foot, W, H, bg, title, scale):
    pts = foot[~np.isnan(foot).any(1)]
    fig = go.Figure()
    if len(pts):
        bx, by = 48, max(8, int(48 * H / W))
        z, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=[bx, by], range=[[0, W], [0, H]])
        z = cv2.GaussianBlur(z.T.astype(np.float32), (0, 0), 1.2)
        z = z / z.max() if z.max() > 0 else z
        z[z < 0.03] = np.nan
        fig.add_trace(go.Heatmap(x=(xe[:-1] + xe[1:]) / 2, y=(ye[:-1] + ye[1:]) / 2, z=z, colorscale=scale, opacity=0.75,
                                 colorbar=dict(title="Density"), hoverongaps=False))
    _bg(fig, bg, W, H)
    fig.update_layout(title=title)
    return _dark(fig, 440)


def trajectory_fig(A, bg):
    W, H = A["W"], A["H"]
    fig = go.Figure()
    ok = ~np.isnan(A["bxy"][:, 0])
    if ok.any():
        fig.add_trace(go.Scatter(x=A["bxy"][:, 0], y=A["bxy"][:, 1], mode="lines+markers", name="Ball path",
                                 marker=dict(size=5, color=A["t"], colorscale="Viridis", showscale=True,
                                             colorbar=dict(title="time (s)")), line=dict(color="rgba(120,255,0,0.35)", width=1),
                                 customdata=A["t"], hovertemplate="t=%{customdata:.2f}s<br>x=%{x:.0f} y=%{y:.0f}<extra></extra>"))
    for r in (1, 2):
        hs = [e for e in A["hits"] if e["player"] == r]
        if hs:
            fig.add_trace(go.Scatter(x=[e["ball_x"] for e in hs], y=[e["ball_y"] for e in hs], mode="markers",
                                     name=f"P{r} hit candidates", marker=dict(symbol="star", size=14, color=HEX[r],
                                                                              line=dict(color="white", width=1))))
    if A["bounces"]:
        fig.add_trace(go.Scatter(x=[e["ball_x"] for e in A["bounces"]], y=[e["ball_y"] for e in A["bounces"]],
                                 mode="markers", name="Bounce candidates", marker=dict(symbol="diamond", size=9, color="#ffd04d")))
    _bg(fig, bg, W, H)
    fig.update_layout(title="Ball trajectory (estimated, image space)", legend=dict(orientation="h", y=-0.05))
    return _dark(fig, 500)


def comparison_fig(A):
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Tracking coverage % (measured)", "Path length, frame-widths (est.)",
                                                        "Mean speed, frame-widths/s (est.)"))
    for r in (1, 2):
        vals = [A["idinfo"][r]["coverage_pct"], A["mstats"][r]["distance_frame_widths"], A["mstats"][r]["mean_speed_widths_s"]]
        for c, v in enumerate(vals, 1):
            fig.add_trace(go.Bar(x=[f"Player {r}"], y=[v], marker_color=HEX[r], showlegend=False,
                                 text=[f"{v:g}"], textposition="outside"), row=1, col=c)
    return _dark(fig, 360)


def speed_fig(A):
    fig = go.Figure()
    for r in (1, 2):
        s = pd.Series(A["speed"][r] / A["W"]).rolling(5, center=True, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=A["t"], y=s, mode="lines", name=f"Player {r}", line=dict(color=HEX[r], width=2)))
    fig.update_layout(title="Movement speed over time (estimated, frame-widths/s)", xaxis_title="time (s)", yaxis_title="speed")
    return _dark(fig, 340)


def shots_fig(A, classified: bool):
    fig = go.Figure()
    if classified:
        for r in (1, 2):
            cnt: dict = {}
            for e in A["hits"]:
                if e["player"] == r:
                    cnt[e["shot"]] = cnt.get(e["shot"], 0) + 1
            fig.add_trace(go.Bar(x=list(cnt), y=list(cnt.values()), name=f"Player {r}", marker_color=HEX[r]))
        fig.update_layout(title="Shot distribution (CNN predictions)", barmode="group")
    else:
        fig.add_trace(go.Bar(x=["Player 1", "Player 2"], y=[sum(e["player"] == r for e in A["hits"]) for r in (1, 2)],
                             marker_color=[HEX[1], HEX[2]]))
        fig.update_layout(title="Hit candidates per player (unclassified)")
    return _dark(fig, 340)


# --------------------------------------------------------------------------------------
# UI - sidebar
# --------------------------------------------------------------------------------------
def sidebar():
    with st.sidebar:
        st.markdown("## 🎾 Tennis AI")
        st.caption(f"Compute: **{device_label()}**")
        st.markdown("### ⚙️ Analysis settings")
        st.selectbox("Speed / quality preset", list(PRESETS), key="preset", on_change=apply_preset)
        st.slider("Frame sampling (analyse every Nth frame)", 1, 10, key="stride")
        st.select_slider("Processing width (px)", [480, 640, 800, 960, 1280, 1600], key="pw")
        st.select_slider("YOLO input size - people", [320, 480, 640, 800, 960, 1280], key="imgsz")
        st.select_slider("YOLO input size - ball", [320, 480, 640, 800, 960, 1280, 1600], key="ball_imgsz")
        st.slider("Player confidence", 0.05, 0.9, step=0.05, key="p_conf")
        st.slider("Ball confidence", 0.02, 0.9, step=0.01, key="b_conf")
        st.slider("Analyse only first N seconds (0 = all)", 0, 600, step=10, key="max_sec")
        with st.expander("Models"):
            opts = ["yolov8n.pt", "yolov8s.pt", "yolo11n.pt"] + sorted(
                p.name for p in MODEL_DIR.glob("*.pt") if p.name not in {BALL_WEIGHTS.name, SHOT_WEIGHTS.name})
            st.selectbox("People/player model", list(dict.fromkeys(opts)), key="person_weights")
            st.selectbox("Ball source", list(BALL_OPTS), format_func=BALL_OPTS.get, key="ball_source")
            if ss.ball_source == "tennis" and not BALL_WEIGHTS.exists():
                st.warning("models/tennis_ball.pt not found - choose COCO fallback or add the file.")
            st.checkbox("FP16 on GPU (try if your GPU supports it)", key="half")
        with st.expander("Court region & tracking"):
            st.caption("Only people whose feet are inside this box are considered players.")
            st.slider("Horizontal range (%)", 0, 100, key="roi_x")
            st.slider("Vertical range (%)", 0, 100, key="roi_y")
            st.slider("Net / split line (% of height)", 10, 90, key="net_y")
            st.slider("Max gap to interpolate (frames)", 0, 15, key="max_gap")
            st.checkbox("Referee heuristic (experimental)", key="ref_heur")
            st.slider("Doubles baseline spans (% of frame width)", 20, 100, key="court_frac",
                      help="Only used for rough metre estimates.")
        with st.expander("Shot classifier"):
            st.slider("Min CNN confidence", 0.2, 0.95, step=0.05, key="shot_conf")
        st.divider()
        st.button("🧹 Clear temporary files", on_click=clear_temp)


# --------------------------------------------------------------------------------------
# UI - pages
# --------------------------------------------------------------------------------------
def page_home():
    st.markdown("""<div class="hero"><div class="tag">Computer-vision sports analytics</div>
    <h1>AI Tennis Match Analyzer</h1>
    <p>Upload a match video. The system detects and tracks both players and the ball with YOLO + ByteTrack,
    finds likely hits and bounces, optionally classifies shots with a CNN, and turns everything into an annotated video,
    heatmaps, charts and a downloadable report. Every number is labelled <b>measured</b> or <b>estimated</b>.</p></div>""",
                unsafe_allow_html=True)
    c = st.columns(4)
    for col, (h, t) in zip(c, [("1 · Upload", "MP4 / AVI / MOV"), ("2 · Detect & track", "YOLO + ByteTrack"),
                               ("3 · Analyse", "Hits, movement, heatmaps"), ("4 · Report", "Video, CSV, JSON, charts")]):
        col.markdown(kpi(h, "", t), unsafe_allow_html=True)
    st.write("")
    up = st.file_uploader("Upload a tennis video", type=["mp4", "avi", "mov"],
                          help="Supported: MP4, AVI, MOV (as far as your OpenCV build can decode them).")
    handle_upload(up)
    if ss.verr:
        st.error(f"❌ {ss.verr}")
    vi: VideoInfo | None = ss.vinfo
    if vi:
        for w in vi.warnings:
            st.warning(w)
        cols = st.columns(5)
        for col, (l, v, s) in zip(cols, [("Duration", f"{vi.duration:.1f}s", f"{vi.duration / 60:.2f} min"),
                                         ("FPS", f"{vi.fps:.1f}", ""), ("Resolution", f"{vi.width}×{vi.height}", ""),
                                         ("Total frames", f"{vi.frames:,}", ""), ("File size", f"{vi.size_mb:.1f} MB", "")]):
            col.markdown(kpi(l, v, s, "#3aa0ff"), unsafe_allow_html=True)
        st.write("")
        a, b = st.columns([3, 2])
        with a:
            st.markdown("##### Video preview")
            if vi.size_mb <= 300:
                with open(vi.path, "rb") as f:
                    st.video(f.read())
            else:
                st.info("Preview skipped for very large files (browser memory).")
        with b:
            st.markdown("##### Ready to analyse")
            est = vi.frames / max(1, ss.stride) / (8 if cuda_available() else 2.5)
            st.markdown(f"<div class='card'>Sampling every <b>{ss.stride}</b> frame(s) → "
                        f"<b>{vi.frames // ss.stride:,}</b> frames to process.<br>Rough time on this machine: "
                        f"<b>{est / 60:.1f} min</b> (very approximate).<br><span style='color:#8a97b3'>"
                        f"Use the sidebar to trade speed for detail.</span></div>", unsafe_allow_html=True)
            st.button("🚀 Start Analysis", type="primary", on_click=request_run, **STRETCH)
    else:
        st.button("🚀 Start Analysis", type="primary", disabled=True, **STRETCH)
        st.caption("Upload a valid video to enable analysis.")


def page_analysis():
    st.markdown("## 🎬 Analysis")
    vi: VideoInfo | None = ss.vinfo
    if ss.run_requested and vi:
        cfg = get_cfg()
        if cfg.ball_source == "tennis" and not BALL_WEIGHTS.exists():
            ss.run_requested = False
            st.error("Ball source is 'Tennis-ball weights' but models/tennis_ball.pt does not exist. "
                     "Pick the COCO fallback / Disabled in the sidebar, or add the weights.")
            return
        ui = dict(bar=st.progress(0.0, text="Starting..."), preview=st.empty())
        try:
            run_pipeline(vi, cfg, ui)
            ss.run_requested = False
            goto(PAGES[2])
            st.rerun()
        except Exception as e:
            ss.run_requested = False
            st.error(f"Analysis failed: {e}")
            with st.expander("Technical details"):
                st.code(traceback.format_exc())
        return
    R = ss.results
    if not R:
        st.info("No analysis yet. Upload a video on the Home page and press **Start Analysis**.")
        return
    A, S = R["A"], R["summary"]
    st.success(f"Finished in {S['processing']['seconds']} s on {S['processing']['device']} "
               f"({S['processing']['effective_fps']} sampled frames/s).")
    st.markdown("##### Detection & tracking summary " + badge("m"), unsafe_allow_html=True)
    rows = []
    for r in (1, 2):
        i = A["idinfo"][r]
        rows.append({"Role": f"Player {r} ({'near' if r == 1 else 'far'} side)", "Detected frames": i["detected_frames"],
                     "Coverage %": i["coverage_pct"], "Mean conf.": i["mean_conf"], "Interpolated": i["interpolated_frames"],
                     "Track IDs (frames)": str(i["track_ids"]), "ID changes": i["id_switches"]})
    rows.append({"Role": "Ball", "Detected frames": A["ball"]["accepted_after_gating"], "Coverage %": A["ball"]["detection_rate_pct"],
                 "Mean conf.": A["ball"]["mean_conf"], "Interpolated": A["ball"]["interpolated_frames"],
                 "Track IDs (frames)": "-", "ID changes": "-"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
    st.markdown("##### Annotated video")
    show_video(R)


def show_video(R):
    p = Path(R["video_path"])
    if not p.exists():
        st.warning("Annotated video file no longer exists (temp files were cleared).")
        return
    if not R["h264"]:
        st.warning("ffmpeg/H.264 encoding unavailable (`pip install imageio-ffmpeg`). The file is downloadable but "
                   "may not play in the browser.")
    if p.stat().st_size < 400e6:
        st.video(p.read_bytes())


def run_pipeline(info: VideoInfo, cfg: Cfg, ui: dict):
    ss.results = None
    t0 = time.time()
    records, W, H, scale, first, _ = detect_and_track(info, cfg, ui)
    ui["bar"].progress(0.82, text="Post-processing tracks, ball path and events...")
    A = analyze(records, info, cfg, W, H)
    ui["bar"].progress(0.84, text="Shot classification...")
    classify_events(info, A, scale, cfg)
    out_dir = workdir()
    for old in out_dir.glob("annotated*"):
        old.unlink(missing_ok=True)
    vpath, h264 = render_video(info, A, cfg, scale, out_dir, ui)
    proc = time.time() - t0
    shot_ok = shot_model_status()[0] is not None
    mstat = dict(players="pretrained COCO YOLO + ByteTrack" if cfg.person_weights.startswith(("yolov8", "yolo11")) else f"custom: {cfg.person_weights}",
                 ball=BALL_OPTS[cfg.ball_source], referee=A["ref"]["mode"], shot_classifier=A.get("shot_status"))
    S = build_summary(info, cfg, A, proc, mstat)
    ss.results = dict(A=A, summary=S, report=build_report(S), video_path=vpath, h264=h264, shot_ok=shot_ok,
                      bg=Image.fromarray(cv2.cvtColor(first, cv2.COLOR_BGR2RGB)), original=info.path, name=info.name)
    ui["bar"].progress(1.0, text="Done.")


def page_dashboard():
    st.markdown("## 📊 Match Analysis Dashboard")
    R = ss.results
    if not R:
        st.info("Run an analysis first (Home → Start Analysis).")
        return
    A, S, bg = R["A"], R["summary"], R["bg"]
    W, H = A["W"], A["H"]
    k = st.columns(5)
    k[0].markdown(kpi("Frames analysed", f"{A['n']:,}", f"every {S['settings']['stride']}th frame"), unsafe_allow_html=True)
    k[1].markdown(kpi("P1 coverage", f"{A['idinfo'][1]['coverage_pct']}%", "measured", HEX[1]), unsafe_allow_html=True)
    k[2].markdown(kpi("P2 coverage", f"{A['idinfo'][2]['coverage_pct']}%", "measured", HEX[2]), unsafe_allow_html=True)
    k[3].markdown(kpi("Ball detections", A["ball"]["accepted_after_gating"], f"{A['ball']['detection_rate_pct']}% of frames", HEX["ball"]),
                  unsafe_allow_html=True)
    k[4].markdown(kpi("Hit candidates", len(A["hits"]), "estimated", "#ffd04d"), unsafe_allow_html=True)
    st.write("")
    t = st.tabs(["Players", "Ball", "Shots", "Videos & downloads", "Match report", "Data"])

    with t[0]:
        st.markdown(badge("m") + "coverage, IDs &nbsp; " + badge("e") + "distance, speed, activity", unsafe_allow_html=True)
        st.plotly_chart(comparison_fig(A), **STRETCH)
        c1, c2 = st.columns(2)
        c1.plotly_chart(heat_fig(A["foot"][1], W, H, bg, "Player 1 movement heatmap (foot position)", "Turbo"), **STRETCH)
        c2.plotly_chart(heat_fig(A["foot"][2], W, H, bg, "Player 2 movement heatmap (foot position)", "Turbo"), **STRETCH)
        st.plotly_chart(speed_fig(A), **STRETCH)
        st.dataframe(pd.DataFrame({f"Player {r}": {**{k_: v for k_, v in A["mstats"][r].items()},
                                                    "distance_in_m (rough)": A["mstats"][r]["distance_m_rough"]} for r in (1, 2)}),
                     **STRETCH)
        st.caption("Pixel-based movement; no camera calibration. Metres assume the baseline width set in the sidebar.")

    with t[1]:
        st.markdown(badge("m") + "detections &nbsp; " + badge("e") + "trajectory, interpolation, bounces", unsafe_allow_html=True)
        if S["settings"]["ball_source"] == "off":
            st.info("Ball detection was disabled for this run.")
        elif A["ball"]["accepted_after_gating"] == 0:
            st.warning("No ball detections. COCO 'sports ball' rarely detects a small tennis ball; use tennis-specific weights "
                       "(see Models & Help).")
        else:
            st.plotly_chart(trajectory_fig(A, bg), **STRETCH)
        b = A["ball"]
        st.dataframe(pd.DataFrame([b]).T.rename(columns={0: "value"}), **STRETCH)

    with t[2]:
        if R["shot_ok"]:
            st.markdown(badge("p") + "custom-trained CNN (accuracy depends on YOUR training data)", unsafe_allow_html=True)
        else:
            st.markdown(badge("n") + f"Shot-type classification: {A.get('shot_status')}", unsafe_allow_html=True)
            st.info("No trained CNN is loaded, so shots are **not** classified and nothing is guessed. Hit candidates below "
                    "come from ball-direction changes near a player (estimated). See *Models & Help* for how to train/load the CNN.")
        st.plotly_chart(shots_fig(A, R["shot_ok"]), **STRETCH)
        if A["hits"]:
            st.dataframe(pd.DataFrame(A["hits"]).drop(columns=["idx"]), hide_index=True, **STRETCH)

    with t[3]:
        a, b = st.columns(2)
        with a:
            st.markdown("##### Original")
            if Path(R["original"]).exists() and Path(R["original"]).stat().st_size < 300e6:
                st.video(Path(R["original"]).read_bytes())
        with b:
            st.markdown("##### Annotated (YOLO + ByteTrack)")
            show_video(R)
        p = Path(R["video_path"])
        if p.exists():
            with open(p, "rb") as f:
                st.download_button("⬇️ Download annotated video", f, file_name="tennis_annotated.mp4", mime="video/mp4")

    with t[4]:
        st.markdown(R["report"])
        st.download_button("⬇️ Download report (.md)", R["report"], file_name="match_report.md", mime="text/markdown")

    with t[5]:
        st.dataframe(A["df"], **STRETCH)
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Per-frame data (CSV)", A["df"].to_csv(index=False), file_name="tennis_frames.csv", mime="text/csv")
        payload = dict(summary=S, hit_candidates=A["hits"], bounce_candidates=A["bounces"])
        c2.download_button("⬇️ Summary + events (JSON)", json.dumps(payload, indent=2, default=str),
                           file_name="tennis_analysis.json", mime="application/json")


def page_help():
    st.markdown("## 🧠 Models & Help")
    _, shot_msg = shot_model_status()
    rows = [
        ("Player detection", "COCO YOLO ('person'), auto-downloaded", "PRETRAINED", "Works out of the box"),
        ("Player tracking", "ByteTrack (Ultralytics)", "PRETRAINED", "Works; IDs can switch under heavy occlusion"),
        ("Player 1 / 2 roles", "Near/far side + court region", "ESTIMATED", "Heuristic; tune court region in sidebar"),
        ("Ball detection", f"models/tennis_ball.pt ({'found' if BALL_WEIGHTS.exists() else 'MISSING'})",
         "CUSTOM WEIGHTS" if BALL_WEIGHTS.exists() else "NEEDS WEIGHTS", "COCO 'sports ball' fallback is EXPERIMENTAL"),
        ("Referee", "Model class 'referee/umpire' or heuristic", "EXPERIMENTAL", "No COCO class exists for referees"),
        ("Hit / bounce candidates", "Ball direction change + proximity", "ESTIMATED", "Needs a decent ball track"),
        ("Shot classification (CNN)", f"models/shot_cnn.pt - {shot_msg}",
         "AVAILABLE" if SHOT_WEIGHTS.exists() and shot_model_status()[0] else "UNAVAILABLE", "Needs your trained weights"),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Component", "Model / source", "Status", "Notes"]), hide_index=True, **STRETCH)
    st.markdown(f"""

- `yolov8n.pt` etc. - downloaded automatically on first run.
- `tennis_ball.pt` - a YOLO model you trained/downloaded whose class name contains *ball* (e.g. `tennis ball`).
- `shot_cnn.pt` - produced by `python app.py train <dataset>`.

**Training the shot CNN.** Folder layout: `dataset/forehand/*.mp4`, `dataset/backhand/*.mp4`, `serve`, `volley`, `smash`.
Each clip should be ~0.5-1.5 s long and **cropped around one player** (same crop style the app uses).
Aim for several hundred clips per class from varied courts, then run `python app.py train dataset 40`.
Checkpoint format: `{{state_dict, classes, seq}}` for the network built by `build_cnn()`.
""")


# --------------------------------------------------------------------------------------
def main():
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    if "goto" in ss:                       # programmatic navigation (must happen before the radio is created)
        ss["nav_radio"] = ss.pop("goto")
    page = st.sidebar.radio("Navigate", PAGES, key="nav_radio")
    sidebar()
    {PAGES[0]: page_home, PAGES[1]: page_analysis, PAGES[2]: page_dashboard, PAGES[3]: page_help}[page]()


if TRAIN_MODE:
    train_cli(sys.argv)
else:
    main()
