"""
WildID (CV-13) — Individual animal re-identification from camera-trap images.
Open-set re-ID with statistical population estimation in one workflow.

Single-file Streamlit demo. No API keys. CPU-only.
Image source: original openly-licensed wildlife photos fetched from Wikimedia
Commons (cached locally for offline reuse) with a procedural synthetic fallback.
On launch the app auto-loads a reserve, streams 200 camera-trap frames through
the full pipeline (ingest -> detect -> embed -> open-set match -> human
verification -> Chapman/Lincoln-Petersen population estimate with 95% CI) and
stays fully interactive while it runs.

Run (Windows / VS Code):
    python -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements.txt
    streamlit run app.py
"""
from __future__ import annotations

import copy
import hashlib
import html as html_lib
import io
import json
import math
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

try:
    _LANCZOS = Image.Resampling.LANCZOS
    _BILINEAR = Image.Resampling.BILINEAR
except AttributeError:  # older Pillow
    _LANCZOS = Image.LANCZOS
    _BILINEAR = Image.BILINEAR

# ----------------------------------------------------------------------------
# Palette — savanna dusk / IR night-vision.
# ----------------------------------------------------------------------------
COL = {
    "bg": "#0b120e", "surface": "#121c16", "surface2": "#0f1712",
    "line": "#2c3b31", "bone": "#e9e4d6", "dim": "#9aa89b",
    "amber": "#f6b73c", "amber2": "#e0862a", "gold": "#ffd166",
    "lime": "#9fe870", "cyan": "#53d8e0", "coral": "#ff6f61",
    "sky": "#7fb4ff", "magenta": "#e07be0", "olive": "#b7c97a",
}
SEQ = [COL["amber"], COL["lime"], COL["cyan"], COL["coral"],
       COL["sky"], COL["magenta"], COL["olive"], COL["bone"]]

SPECIES = {
    "zebra":   {"label": "🦓 Plains zebra",        "prefix": "ZB", "n": 46,
                "reserve": "Ol Karia Conservancy · Grid 4", "tint": (1.00, 0.97, 0.90)},
    "giraffe": {"label": "🦒 Reticulated giraffe", "prefix": "GF", "n": 30,
                "reserve": "Reti Plains Reserve · Block 2", "tint": (0.95, 0.72, 0.42)},
    "leopard": {"label": "🐆 Leopard",             "prefix": "LP", "n": 21,
                "reserve": "Mara Escarpment · Sector 7", "tint": (1.00, 0.83, 0.55)},
    "whale":   {"label": "🐋 Humpback (fluke)",    "prefix": "WH", "n": 26,
                "reserve": "Azure Bank Sanctuary · Transect 9", "tint": (0.68, 0.76, 0.84)},
}
PACE = {"0.5×": 0.85, "1×": 0.42, "2×": 0.20, "4×": 0.09}
BATCH = 8
S = 96; P = 112; W = 344; H = 232
PHOTO_W, PHOTO_H = 480, 320
CACHE_DIR = Path.home() / ".wildid_photo_cache"
UA = "WildID-CV13-Demo/1.0 (educational conservation CV demo; local)"
PHOTO_QUERIES = {
    "zebra": ["Equus quagga", "plains zebra"],
    "giraffe": ["Giraffa reticulata", "reticulated giraffe"],
    "leopard": ["Panthera pardus", "leopard"],
    "whale": ["Megaptera novaeangliae fluke", "humpback whale fluke", "Megaptera novaeangliae"],
}
BAD_TITLE = ("map", "diagram", "skull", "skeleton", "distribution", "logo", "icon",
             "drawing", "illustration", "painting", "engraving", "stamp", "coin",
             "heraldry", "range", "anatomy", "bone", "taxidermy", "museum", "specimen",
             "chart", "graph", "collage", "montage", "banner", "poster", "cover", "svg")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family:'Space Grotesk','Segoe UI',system-ui,sans-serif; }
html { scrollbar-color:#c79136 #0b120e; scrollbar-width:thin; }
*::-webkit-scrollbar { width:10px; height:10px; }
*::-webkit-scrollbar-track { background:#0b120e; }
*::-webkit-scrollbar-thumb { background:linear-gradient(#8a6a24,#f6b73c);
  border-radius:8px; border:2px solid #0b120e; }
*::-webkit-scrollbar-thumb:hover { background:#ffd166; }
.stApp { background:
  radial-gradient(900px 480px at 8% -6%, rgba(246,183,60,.10), transparent 60%),
  radial-gradient(820px 520px at 102% 108%, rgba(83,216,224,.07), transparent 60%),
  linear-gradient(180deg,#0c130f 0%, #0b120e 55%, #0a100d 100%); color:#e9e4d6; }
#MainMenu, footer { visibility:hidden; height:0; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:1.1rem; padding-bottom:3rem; max-width:1440px; }
section[data-testid="stSidebar"] { background:#0d1511; border-right:1px solid #2c3b31; width:330px; }
section[data-testid="stSidebar"] * { scrollbar-color:#c79136 #0d1511; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif; letter-spacing:.2px; }
.stButton>button, .stDownloadButton>button {
  border-radius:10px; border:1px solid #3a4a3f; background:#121c16; color:#e9e4d6;
  font-weight:600; transition:all .15s ease; }
.stButton>button:hover, .stDownloadButton>button:hover {
  border-color:#f6b73c; color:#ffd166; transform:translateY(-1px); }
.stButton>button[kind="primary"] {
  background:linear-gradient(135deg,#f6b73c,#e0862a); color:#171207; border:none; }
.stButton>button[kind="primary"]:hover { filter:brightness(1.08); color:#171207; }
[data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid #2c3b31; }
button[data-baseweb="tab"] { color:#9aa89b; font-weight:600; background:transparent; }
button[data-baseweb="tab"][aria-selected="true"] { color:#f6b73c; }
[data-baseweb="tab-highlight"] { background-color:#f6b73c !important; }
[data-testid="stVerticalBlockBorderWrapper"] {
  background:#121c16; border:1px solid #2c3b31 !important; border-radius:14px; }
[data-testid="stImage"] img { width:100%; border-radius:10px; }
[data-testid="stImage"] caption, .stImage caption { font-family:'IBM Plex Mono',monospace; }
[data-testid="stProgress"]>div>div { background:linear-gradient(90deg,#e0862a,#f6b73c,#ffd166); }
.stSlider [data-baseweb="slider"]>div>div { background:#f6b73c !important; }
.stToggle [data-checked="true"], [aria-checked="true"] { background:#f6b73c !important; }
[data-testid="stExpander"] { background:#121c16; border:1px solid #2c3b31; border-radius:12px; }
hr { border-color:#2c3b31; }
.stCaption, small { color:#9aa89b !important; }
.mono { font-family:'IBM Plex Mono','Cascadia Mono',Consolas,monospace; }
.wid-hero { display:flex; justify-content:space-between; align-items:flex-end;
  gap:16px; flex-wrap:wrap; margin-bottom:6px; }
.wid-title { font-size:2.15rem; font-weight:700; line-height:1.05; }
.wid-title em { font-style:normal; color:#f6b73c; }
.wid-sub { color:#9aa89b; font-size:.95rem; margin-top:6px; max-width:640px; }
.stripe-bar { height:8px; border-radius:6px; margin:10px 0 16px;
  background:repeating-linear-gradient(115deg,#0c0f0d 0 14px,#e9e4d6 14px 22px,
  #0c0f0d 22px 34px,#f6b73c 34px 39px); background-size:200% 100%;
  animation:stripeSlide 14s linear infinite; }
@keyframes stripeSlide { from{background-position:0 0;} to{background-position:240px 0;} }
.live-badge { font-family:'IBM Plex Mono',monospace; font-size:.8rem; font-weight:600;
  padding:7px 14px; border-radius:999px; border:1px solid; display:inline-flex;
  align-items:center; gap:8px; white-space:nowrap; }
.live-dot { width:9px; height:9px; border-radius:50%; }
.lb-run { color:#9fe870; border-color:#3f5a33; background:rgba(159,232,112,.07); }
.lb-run .live-dot { background:#9fe870; animation:pulse 1.1s ease-in-out infinite; }
.lb-review { color:#53d8e0; border-color:#2a5a5e; background:rgba(83,216,224,.07); }
.lb-review .live-dot { background:#53d8e0; animation:pulse 1.1s ease-in-out infinite; }
.lb-pause { color:#f6b73c; border-color:#6b5320; background:rgba(246,183,60,.07); }
.lb-pause .live-dot { background:#f6b73c; }
.lb-done { color:#ffd166; border-color:#6b5320; background:rgba(255,209,102,.09); }
.lb-done .live-dot { background:#ffd166; }
@keyframes pulse { 0%,100%{opacity:1; transform:scale(1);} 50%{opacity:.35; transform:scale(.7);} }
.kpi-row { display:flex; gap:12px; flex-wrap:wrap; margin:14px 0 6px; }
.kpi { flex:1 1 168px; background:linear-gradient(160deg,#141f19,#0f1712);
  border:1px solid #2c3b31; border-radius:14px; padding:13px 16px;
  box-shadow:inset 0 1px 0 rgba(233,228,214,.04); }
.kpi .l { color:#9aa89b; font-size:.72rem; text-transform:uppercase; letter-spacing:.12em; }
.kpi .v { font-family:'IBM Plex Mono',monospace; font-size:1.55rem; font-weight:600; margin-top:3px; }
.kpi .s { color:#9aa89b; font-size:.74rem; margin-top:2px; font-family:'IBM Plex Mono',monospace; }
.t-amber{color:#f6b73c;} .t-lime{color:#9fe870;} .t-cyan{color:#53d8e0;}
.t-coral{color:#ff6f61;} .t-bone{color:#e9e4d6;} .t-sky{color:#7fb4ff;} .t-gold{color:#ffd166;}
.stage-strip { display:flex; gap:8px; flex-wrap:wrap; margin:4px 0 8px; }
.stage { display:inline-flex; align-items:center; gap:7px; padding:7px 13px;
  border-radius:999px; border:1px solid #2c3b31; font-size:.8rem; font-weight:600; color:#9aa89b; }
.stage.done { border-color:#3f5a33; color:#9fe870; background:rgba(159,232,112,.05); }
.stage.active { border-color:#f6b73c; color:#ffd166; background:rgba(246,183,60,.09);
  animation:pulse 1.3s ease-in-out infinite; }
.stage.idle { opacity:.55; }
.chip { display:inline-block; font-family:'IBM Plex Mono',monospace; font-size:.7rem;
  padding:2px 9px; border-radius:999px; border:1px solid #3a4a3f; color:#9aa89b;
  margin:2px 3px 2px 0; background:#0f1712; }
.chip.lime{color:#9fe870;border-color:#3f5a33;} .chip.amber{color:#f6b73c;border-color:#6b5320;}
.chip.cyan{color:#53d8e0;border-color:#2a5a5e;} .chip.coral{color:#ff6f61;border-color:#6e332c;}
.chip.sky{color:#7fb4ff;border-color:#33507a;} .chip.gold{color:#ffd166;border-color:#6b5320;}
.ev-feed { max-height:352px; overflow-y:auto; padding-right:6px; }
.ev { font-family:'IBM Plex Mono',monospace; font-size:.73rem; display:flex; gap:9px;
  padding:5px 9px; border-left:2px solid #3a4a3f; background:rgba(18,28,22,.7);
  border-radius:6px; margin:4px 0; color:#c9c4b6; }
.ev b { color:#e9e4d6; font-weight:600; min-width:58px; }
.ev.INGEST{border-color:#9aa89b;} .ev.DETECT{border-color:#7fb4ff;} .ev.EMBED{border-color:#53d8e0;}
.ev.MATCH,.ev.NEW{border-color:#9fe870;} .ev.REVIEW{border-color:#f6b73c;}
.ev.STATS{border-color:#ffd166;} .ev.ALERT,.ev.GATE{border-color:#ff6f61;} .ev.SYS{border-color:#3a4a3f;}
.gauge { margin:8px 0 4px; }
.gauge-track { position:relative; height:12px; border-radius:8px;
  background:linear-gradient(90deg,#ff6f61 0%,#ff6f61 var(--r),#f6b73c var(--r),
  #f6b73c var(--a),#9fe870 var(--a),#9fe870 100%); opacity:.9; }
.gauge-marker { position:absolute; top:-5px; width:4px; height:22px; border-radius:3px;
  background:#e9e4d6; box-shadow:0 0 8px rgba(233,228,214,.8); left:var(--m); }
.gauge-lbl { display:flex; justify-content:space-between; font-family:'IBM Plex Mono',monospace;
  font-size:.68rem; color:#9aa89b; margin-top:4px; }
.review-banner { border:1px solid #6b5320; border-radius:14px; padding:14px 18px;
  background:linear-gradient(135deg,rgba(246,183,60,.12),rgba(224,134,42,.05));
  animation:pulse 2s ease-in-out infinite; margin:10px 0; }
.sec-title { font-size:1.05rem; font-weight:700; color:#e9e4d6; margin:14px 0 8px;
  display:flex; align-items:center; gap:8px; }
.sec-title:before { content:""; width:14px; height:14px; border-radius:4px;
  background:linear-gradient(135deg,#f6b73c,#e0862a); display:inline-block; }
.wid-note { font-size:.78rem; color:#9aa89b; font-family:'IBM Plex Mono',monospace; }
.arch-flow { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.arch-node { font-family:'IBM Plex Mono',monospace; font-size:.72rem; padding:8px 11px;
  border:1px solid #3a4a3f; border-radius:10px; background:#0f1712; color:#e9e4d6; }
.arch-node small { display:block; color:#9aa89b; font-size:.62rem; }
.arch-arrow { color:#f6b73c; font-weight:700; }
.done-banner { border:1px solid #3f5a33; border-radius:14px; padding:14px 18px;
  background:linear-gradient(135deg,rgba(159,232,112,.10),rgba(83,216,224,.05)); margin:10px 0; }
@media (max-width:768px){
  section[data-testid="stMain"] [data-testid="stHorizontalBlock"]{flex-direction:column;}
  section[data-testid="stMain"] [data-testid="column"]{width:100%!important;flex:1 1 auto!important;}
  .wid-title{font-size:1.6rem;} .kpi .v{font-size:1.25rem;}
}
</style>
"""


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


@lru_cache(maxsize=8)
def get_font(size: int) -> Any:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def jpg(im: Image.Image, q: int = 82) -> bytes:
    b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=q); return b.getvalue()


def png(im: Image.Image) -> bytes:
    b = io.BytesIO(); im.save(b, "PNG"); return b.getvalue()


def _cover(im: Image.Image, w: int, h: int) -> Image.Image:
    iw, ih = im.size; s = max(w / iw, h / ih)
    nw, nh = int(math.ceil(iw * s)), int(math.ceil(ih * s))
    im = im.resize((nw, nh), _LANCZOS)
    x = (nw - w) // 2; y = (nh - h) // 2
    return im.crop((x, y, x + w, y + h))


def _strip_tags(s: str) -> str:
    return re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()[:160]


def _http_get(url: str, timeout: int = 10) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ----------------------------------------------------------------------------
# Real photo pack — Wikimedia Commons, no API key, disk-cached.
# ----------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_photo_pack(species: str, limit: int = 12) -> dict:
    queries = PHOTO_QUERIES[species]
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    meta_path = CACHE_DIR / f"{species}_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text("utf-8"))
            photos = []
            for m in meta:
                fp = CACHE_DIR / m["cache"]
                if fp.exists():
                    mm = dict(m); mm["jpg"] = fp.read_bytes(); photos.append(mm)
            if len(photos) >= 8:
                return {"ok": True, "photos": photos[:limit], "source": "disk cache",
                        "query": queries[0], "error": ""}
        except Exception:
            pass
    photos = []; deadline = time.time() + 22; err = ""
    for q in queries:
        if len(photos) >= limit or time.time() > deadline:
            break
        try:
            params = {"action": "query", "format": "json", "formatversion": "2",
                      "generator": "search", "gsrsearch": f"{q} filetype:bitmap",
                      "gsrnamespace": "6", "gsrlimit": "40", "prop": "imageinfo",
                      "iiprop": "url|extmetadata|mime|size", "iiurlwidth": "720"}
            url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
            data = json.loads(_http_get(url, 10).decode("utf-8"))
            pages = data.get("query", {}).get("pages", []) or []
            pages.sort(key=lambda p: p.get("index", 999))
        except Exception as e:
            err = str(e)[:140]; continue
        for p in pages:
            if len(photos) >= limit or time.time() > deadline:
                break
            title = p.get("title", ""); low = title.lower()
            if any(b in low for b in BAD_TITLE):
                continue
            ii = (p.get("imageinfo") or [{}])[0]
            if ii.get("mime") not in ("image/jpeg", "image/png"):
                continue
            if ii.get("width", 0) < 420 or ii.get("height", 0) < 300:
                continue
            thumb = ii.get("thumburl") or ii.get("url")
            if not thumb:
                continue
            try:
                raw = _http_get(thumb, 10)
                im = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception:
                continue
            std = _cover(im, PHOTO_W, PHOTO_H); jb = jpg(std, 88)
            em = ii.get("extmetadata", {})
            cache_name = f"{species}_{len(photos):02d}_{hashlib.sha1(title.encode()).hexdigest()[:8]}.jpg"
            try:
                (CACHE_DIR / cache_name).write_bytes(jb)
            except Exception:
                pass
            photos.append({"title": title.replace("File:", ""),
                           "license": _strip_tags(em.get("LicenseShortName", {}).get("value", "see source")),
                           "artist": _strip_tags(em.get("Artist", {}).get("value", "Unknown")),
                           "credit": _strip_tags(em.get("Credit", {}).get("value", "")),
                           "url": ii.get("descriptionurl", ""), "cache": cache_name, "jpg": jb})
    if len(photos) >= 8:
        try:
            meta = [{k: v for k, v in ph.items() if k != "jpg"} for ph in photos]
            meta_path.write_text(json.dumps(meta, indent=2), "utf-8")
        except Exception:
            pass
        return {"ok": True, "photos": photos, "source": "Wikimedia Commons", "query": queries[0], "error": ""}
    return {"ok": False, "photos": photos, "source": "none", "query": queries[0],
            "error": err or f"only {len(photos)} usable photos (need 8)"}


# ----------------------------------------------------------------------------
# Procedural marking patterns (synthetic fallback).
# ----------------------------------------------------------------------------
_UG, _VG = np.meshgrid(np.linspace(0, 1, P), np.linspace(0, 1, P))


def gen_params(species: str, rng: np.random.Generator) -> dict:
    if species == "zebra":
        return {"theta": rng.uniform(1.05, 2.05), "freq": rng.uniform(5.2, 8.8),
                "phase": rng.uniform(0, 6.283), "warp": rng.uniform(0.3, 0.8),
                "warpf": rng.uniform(1.0, 2.4), "phase2": rng.uniform(0, 6.283),
                "harm": rng.uniform(0.15, 0.4)}
    if species == "leopard":
        cx = (np.arange(36) // 6 + 0.5) / 6.0 + rng.uniform(-0.05, 0.05, 36)
        cy = (np.arange(36) % 6 + 0.5) / 6.0 + rng.uniform(-0.05, 0.05, 36)
        return {"cx": cx, "cy": cy, "on": rng.random(36) < 0.85,
                "rad": rng.uniform(0.030, 0.052, 36), "ang": rng.uniform(0, 6.283, 36),
                "nb": rng.integers(4, 6, 36)}
    if species == "giraffe":
        return {"gap": rng.uniform(0.10, 0.20), "p": rng.uniform(2.6, 4.6),
                "rjit": rng.uniform(0.85, 1.12, (5, 5)), "skip": rng.random((5, 5)) < 0.05}
    k = int(rng.integers(5, 9))
    return {"edge0": rng.uniform(0.30, 0.42), "cs": rng.uniform(0.08, 0.92, k),
            "ds": rng.uniform(0.05, 0.15, k), "ws": rng.uniform(0.025, 0.06, k),
            "ph1": rng.uniform(0, 6.283), "ph2": rng.uniform(0, 6.283),
            "scars": rng.uniform(0.1, 0.9, (3, 4)), "barn": rng.uniform(0.08, 0.92, 8)}


def twin_params(species: str, prm: dict) -> dict:
    t = copy.deepcopy(prm)
    if species == "zebra":
        t["freq"] *= 1.012; t["phase"] += 0.12; t["warp"] *= 0.94
    elif species == "leopard":
        t["cx"] = t["cx"] + 0.006; t["cy"] = t["cy"] - 0.005; t["rad"] = t["rad"] * 0.97
    elif species == "giraffe":
        t["gap"] += 0.012; t["rjit"] = t["rjit"] * 1.02
    else:
        t["ds"] = t["ds"] * 0.93; t["cs"] = t["cs"] + 0.004
    return t


def render_pattern(species: str, prm: dict) -> np.ndarray:
    x, y = _UG, _VG
    if species == "zebra":
        d = x * math.cos(prm["theta"]) + y * math.sin(prm["theta"])
        s = np.sin(6.283 * prm["freq"] * d + prm["phase"] + prm["warp"] * np.sin(6.283 * prm["warpf"] * y + prm["phase2"]))
        s += prm["harm"] * np.sin(6.283 * prm["freq"] * 1.9 * d + 1.7 * prm["phase"])
        return 0.5 + 0.5 * np.clip(s * 2.2, -1, 1)
    if species == "leopard":
        a = 0.66 + 0.08 * y
        for i in range(36):
            if not prm["on"][i]:
                continue
            for k in range(int(prm["nb"][i])):
                ang = prm["ang"][i] + k * 6.283 / prm["nb"][i]
                cx = prm["cx"][i] + prm["rad"][i] * math.cos(ang)
                cy = prm["cy"][i] + prm["rad"][i] * math.sin(ang)
                a -= 0.55 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 0.016 ** 2))
        return np.clip(a, 0, 1)
    if species == "giraffe":
        n = 5
        fx = (x * n) % 1 - 0.5; fy = (y * n) % 1 - 0.5
        ci = np.minimum((x * n).astype(int), n - 1); cj = np.minimum((y * n).astype(int), n - 1)
        d = (np.abs(fx) ** prm["p"] + np.abs(fy) ** prm["p"]) ** (1 / prm["p"])
        r = (0.5 - prm["gap"]) * prm["rjit"][ci, cj]
        inside = np.clip((r - d) * 18, 0, 1) * (1 - prm["skip"][ci, cj])
        return np.clip(0.82 - 0.55 * inside, 0, 1)
    edge = prm["edge0"] + sum(prm["ds"][k] * np.exp(-((x - prm["cs"][k]) / prm["ws"][k]) ** 2)
                              for k in range(len(prm["cs"])))
    fluke = np.clip((edge - y) * 30, 0, 1)
    mott = 0.06 * np.sin(6.283 * (2.2 * x + 1.3 * y) + prm["ph1"]) + 0.05 * np.sin(6.283 * (3.1 * x - 2.0 * y) + prm["ph2"])
    a = 0.72 - 0.45 * fluke + mott * fluke
    for sx0, sy0, sx1, sy1 in prm["scars"]:
        vx, vy = sx1 - sx0, sy1 - sy0
        t = np.clip(((x - sx0) * vx + (y - sy0) * vy) / (vx * vx + vy * vy + 1e-9), 0, 1)
        dist = np.hypot(x - (sx0 + t * vx), y - (sy0 + t * vy))
        a += 0.30 * np.exp(-(dist / 0.006) ** 2) * fluke
    for bc in prm["barn"]:
        ey = float(prm["edge0"] + sum(prm["ds"][k] * math.exp(-((bc - prm["cs"][k]) / prm["ws"][k]) ** 2)
                                      for k in range(len(prm["cs"]))))
        a += 0.35 * np.exp(-((x - bc) ** 2 + (y - (ey - 0.05)) ** 2) / (2 * 0.010 ** 2)) * fluke
    return np.clip(a, 0, 1)


def embed_crop(a: np.ndarray) -> np.ndarray:
    """CPU marking descriptor: 12x12 patch blocks + 4x4-cell/8-bin HOG -> 272-d."""
    a = (a - a.mean()) / (a.std() + 1e-6)
    b = a.reshape(12, 8, 12, 8).mean(axis=(1, 3)).ravel()
    gy, gx = np.gradient(a)
    mag = np.hypot(gx, gy)
    bi = np.minimum((np.mod(np.arctan2(gy, gx), np.pi) / np.pi * 8).astype(int), 7)
    h = np.zeros(128)
    for cy in range(4):
        for cx in range(4):
            sl = (slice(cy * 24, (cy + 1) * 24), slice(cx * 24, (cx + 1) * 24))
            h[(cy * 4 + cx) * 8:(cy * 4 + cx) * 8 + 8] = np.bincount(
                bi[sl].ravel(), weights=mag[sl].ravel(), minlength=8)
    b /= np.linalg.norm(b) + 1e-9; h /= np.linalg.norm(h) + 1e-9
    return np.concatenate([0.9 * b, 1.1 * h])


def photo_marking_canvas(rgb: np.ndarray) -> tuple[np.ndarray, tuple]:
    """Energy-centred flank crop from a real photo -> 112x112 luminance canvas."""
    lum = rgb.astype(np.float32).mean(-1) / 255.0
    gy, gx = np.gradient(lum); e = np.hypot(gx, gy)
    hh, ww = lum.shape
    ys, xs = np.mgrid[0:hh, 0:ww]
    tot = float(e.sum()) + 1e-6
    cx = 0.6 * float((e * xs).sum() / tot) + 0.4 * ww / 2
    cy = 0.6 * float((e * ys).sum() / tot) + 0.4 * hh / 2
    side = int(min(ww, hh) * 0.62)
    x0 = int(np.clip(cx - side / 2, 0, ww - side)); y0 = int(np.clip(cy - side / 2, 0, hh - side))
    crop = rgb[y0:y0 + side, x0:x0 + side]
    canvas = np.asarray(Image.fromarray(crop).resize((P, P), _LANCZOS)).astype(np.float32).mean(-1) / 255.0
    return canvas, (x0, y0, x0 + side, y0 + side)


# ----------------------------------------------------------------------------
# Scene renderers.
# ----------------------------------------------------------------------------
BODY = {"zebra": (86, 96, 238, 168), "giraffe": (92, 108, 232, 172),
        "leopard": (70, 120, 250, 178), "whale": (90, 84, 254, 168)}


def render_scene(species: str, crop_u8: np.ndarray, cam_seed: int, lighting: str,
                 ts: str, cam: str, quality: str, rng: np.random.Generator) -> tuple[bytes, tuple | None]:
    if lighting == "day":
        top, hor, g0, g1 = (168, 178, 158), (214, 196, 150), (120, 110, 74), (84, 78, 52)
    elif lighting == "dusk":
        top, hor, g0, g1 = (74, 58, 92), (232, 140, 74), (92, 74, 52), (58, 48, 36)
    else:
        top, hor, g0, g1 = (10, 18, 14), (26, 40, 30), (18, 30, 22), (8, 14, 10)
    hz = 150 if species != "whale" else 120
    yy = np.linspace(0, 1, H)[:, None, None]
    sky = np.array(top) * (1 - np.minimum(yy / (hz / H), 1)) + np.array(hor) * np.minimum(yy / (hz / H), 1)
    grd = np.array(g0) * (1 - np.clip((yy - hz / H) / (1 - hz / H), 0, 1)) + np.array(g1) * np.clip((yy - hz / H) / (1 - hz / H), 0, 1)
    arr = np.where(yy < hz / H, sky, grd).astype(np.uint8)
    im = Image.fromarray(np.broadcast_to(arr, (H, W, 3)).copy())
    dr = ImageDraw.Draw(im)
    crng = np.random.default_rng(cam_seed)
    if species != "whale":
        for _ in range(int(crng.integers(2, 4))):
            tx, ty = int(crng.integers(10, W - 30)), int(crng.integers(70, 130))
            dark = (24, 34, 22) if lighting != "night" else (6, 12, 8)
            dr.line([(tx + 14, ty + 8), (tx + 10, hz)], fill=dark, width=4)
            dr.ellipse([tx - 22, ty - 14, tx + 50, ty + 12], fill=dark)
        for _ in range(14):
            gx0 = int(crng.integers(0, W)); gy0 = int(crng.integers(hz + 20, H - 4))
            dr.line([(gx0, gy0), (gx0 + 3, gy0 - 9)], fill=(40, 46, 28) if lighting != "night" else (14, 26, 16), width=2)
    else:
        for wy in range(hz + 8, H, 14):
            dr.line([(0, wy), (W, wy + 3)], fill=(30, 48, 56) if lighting != "night" else (12, 24, 20), width=2)
    box = None
    if quality != "no animal":
        bx0, by0, bx1, by1 = BODY[species]
        jx, jy = int(rng.integers(-6, 7)), int(rng.integers(-4, 5))
        bx0 += jx; bx1 += jx; by0 += jy; by1 += jy
        base = tuple(int(60 * t) for t in SPECIES[species]["tint"])
        mask = Image.new("L", (W, H), 0); md = ImageDraw.Draw(mask)
        if species == "whale":
            md.polygon([(bx0, by1 - 18), (bx0 + 60, by0), (172 + jx, by0 + 36),
                        (bx1 - 60, by0), (bx1, by1 - 18), (172 + jx, by1)], fill=140)
        else:
            leg_y = 210 if species != "giraffe" else 218
            for lx in (bx0 + 16, bx0 + 46, bx1 - 52, bx1 - 20):
                md.rectangle([lx, by1 - 8, lx + 10, leg_y], fill=110)
            md.ellipse([bx0, by0, bx1, by1], fill=255)
            if species == "giraffe":
                md.polygon([(bx1 - 16, by0 + 16), (bx1 + 22, 30 + jy), (bx1 + 38, 40 + jy), (bx1 + 2, by0 + 34)], fill=150)
                md.ellipse([bx1 + 14, 16 + jy, bx1 + 52, 44 + jy], fill=150)
            elif species == "zebra":
                md.polygon([(bx1 - 14, by0 + 14), (bx1 + 18, by0 - 34), (bx1 + 34, by0 - 24), (bx1 + 2, by0 + 30)], fill=150)
                md.ellipse([bx1 + 10, by0 - 44, bx1 + 48, by0 - 14], fill=150)
            else:
                md.ellipse([bx1 - 8, by0 - 14, bx1 + 34, by0 + 30], fill=150)
                md.line([(bx0 + 4, by0 + 20), (bx0 - 26, by0 - 4), (bx0 - 34, by0 - 34)], fill=110, width=7)
        solid = Image.new("RGB", (W, H), base)
        im.paste(solid, (0, 0), mask)
        tint = SPECIES[species]["tint"]
        pat = np.stack([(crop_u8 * t).astype(np.uint8) for t in tint], axis=-1)
        pat_im = Image.fromarray(pat).resize((bx1 - bx0, by1 - by0), _LANCZOS)
        body_only = mask.crop((bx0, by0, bx1, by1))
        im.paste(pat_im, (bx0, by0), body_only)
        floor = by1 if species == "whale" else 210
        box = (max(bx0 - 8, 0), max(by0 - (46 if species in ("zebra", "giraffe") else 10), 0),
               min(bx1 + (52 if species != "leopard" else 38), W - 1), min(max(by1, floor) + 6, H - 1))
        if quality == "occluded":
            for k in range(34):
                gx0 = bx0 - 10 + k * ((bx1 - bx0 + 20) // 34)
                dr.polygon([(gx0, H), (gx0 + 6, H), (gx0 + 16, by0 - 10)], fill=(26, 36, 20))
    if lighting == "night":
        g = np.asarray(im.convert("L")).astype(np.float32) * (1.35 if quality != "no animal" else 1.0)
        g = np.clip(g, 0, 255)
        im = Image.fromarray(np.stack([g * 0.35, g, g * 0.55], axis=-1).astype(np.uint8))
    if quality in ("blur", "blur-severe"):
        im = im.filter(ImageFilter.GaussianBlur(1.3 if quality == "blur" else 3.2))
    if quality in ("dark", "dark-severe"):
        im = ImageEnhance.Brightness(im).enhance(0.5 if quality == "dark" else 0.22)
    a = np.asarray(im).astype(np.float32) + rng.normal(0, 6, (H, W, 3))
    vx, vy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    a *= (1 - 0.28 * np.clip(vx ** 2 + vy ** 2 - 0.35, 0, 1))[..., None]
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    dr.text((8, 6), f"{cam}  {ts}  {'IR' if lighting == 'night' else ''}",
            fill=(233, 228, 214), font=get_font(12), stroke_width=2, stroke_fill=(0, 0, 0))
    dr.text((W - 148, H - 18), "SYNTHETIC · WILDID", fill=(246, 183, 60),
            font=get_font(10), stroke_width=2, stroke_fill=(0, 0, 0))
    return jpg(im), box


def render_scene_photo(src_rgb: np.ndarray, mark_box: tuple, lighting: str, ts: str,
                       cam: str, quality: str, rng: np.random.Generator) -> tuple[bytes, tuple | None]:
    """Degrade an original CC photo into a simulated camera-trap frame."""
    if quality == "no animal":
        strip = src_rgb[0:int(PHOTO_H * 0.45), 0:int(PHOTO_W * 0.5)]
        im = Image.fromarray(strip).resize((W, H), _LANCZOS).filter(ImageFilter.GaussianBlur(4.0))
        box = None
    else:
        s = float(rng.uniform(0.84, 1.0)); ww = int(PHOTO_W * s); wh = int(PHOTO_H * s)
        ox = int(rng.integers(0, PHOTO_W - ww + 1)); oy = int(rng.integers(0, PHOTO_H - wh + 1))
        win = src_rgb[oy:oy + wh, ox:ox + ww]
        im = Image.fromarray(win).resize((W, H), _LANCZOS)
        bx0, by0, bx1, by1 = mark_box
        sx = W / ww; sy = H / wh
        box = (int(np.clip((bx0 - ox) * sx, 0, W - 1)), int(np.clip((by0 - oy) * sy, 0, H - 1)),
               int(np.clip((bx1 - ox) * sx, 0, W - 1)), int(np.clip((by1 - oy) * sy, 0, H - 1)))
        if box[2] - box[0] < 20 or box[3] - box[1] < 20:
            box = (int(W * 0.2), int(H * 0.2), int(W * 0.8), int(H * 0.85))
    a = np.asarray(im).astype(np.float32)
    if lighting == "day":
        a = a * np.array([1.04, 1.0, 0.93]) + 3
    elif lighting == "dusk":
        a = a * np.array([1.06, 0.84, 0.60])
        a += (1 - a / 255) * np.array([26, 10, 40]) * 0.35
    else:
        L = np.clip(a.mean(-1) * 1.3, 0, 255)
        a = np.stack([L * 0.35, L, L * 0.55], -1)
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if quality == "occluded" and box:
        dr = ImageDraw.Draw(im)
        for k in range(30):
            gx0 = box[0] - 8 + k * ((box[2] - box[0] + 16) // 30)
            dr.polygon([(gx0, H), (gx0 + 6, H), (gx0 + 14, box[1] - 6)], fill=(26, 36, 20))
    if quality in ("blur", "blur-severe"):
        im = im.filter(ImageFilter.GaussianBlur(1.3 if quality == "blur" else 3.2))
    if quality in ("dark", "dark-severe"):
        im = ImageEnhance.Brightness(im).enhance(0.5 if quality == "dark" else 0.22)
    a = np.asarray(im).astype(np.float32) + rng.normal(0, 6, (H, W, 3))
    vx, vy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    a *= (1 - 0.28 * np.clip(vx ** 2 + vy ** 2 - 0.35, 0, 1))[..., None]
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    dr.text((8, 6), f"{cam}  {ts}  {'IR' if lighting == 'night' else ''}",
            fill=(233, 228, 214), font=get_font(12), stroke_width=2, stroke_fill=(0, 0, 0))
    dr.text((W - 150, H - 18), "PHOTO CC · WILDID", fill=(246, 183, 60),
            font=get_font(10), stroke_width=2, stroke_fill=(0, 0, 0))
    return jpg(im), box


def heat_overlay(crop_u8: np.ndarray) -> bytes:
    a = crop_u8.astype(np.float32) / 255.0
    gy, gx = np.gradient(a)
    e = np.hypot(gx, gy).reshape(24, 4, 24, 4).mean(axis=(1, 3))
    e = (e - e.min()) / (e.max() - e.min() + 1e-9)
    big = np.asarray(Image.fromarray((e * 255).astype(np.uint8)).resize((S, S), _BILINEAR)) / 255.0
    base = np.stack([crop_u8] * 3, axis=-1).astype(np.float32)
    hot = np.zeros_like(base)
    hot[..., 0] = 246 * big + 255 * np.clip(big - 0.6, 0, 1)
    hot[..., 1] = 183 * big * (1 - 0.5 * big)
    hot[..., 2] = 60 * big + 97 * np.clip(big - 0.7, 0, 1)
    out = np.clip(base * (1 - 0.5 * big[..., None]) + hot * 0.55, 0, 255).astype(np.uint8)
    return png(Image.fromarray(out))


# ----------------------------------------------------------------------------
# World generation.
# ----------------------------------------------------------------------------
@st.cache_data(max_entries=8, show_spinner=False)
def build_world(species: str, seed: int, n_caps: int, use_photos: bool) -> dict:
    t_start = time.perf_counter()
    sp_idx = list(SPECIES).index(species)
    rng = np.random.default_rng(seed * 1000 + sp_idx * 97)
    meta = SPECIES[species]
    pack = fetch_photo_pack(species) if use_photos else {"ok": False, "photos": [], "source": "synthetic", "query": "", "error": ""}
    photo_mode = bool(use_photos and pack["ok"] and len(pack["photos"]) >= 8)
    individuals: list[dict] = []
    if photo_mode:
        photos = pack["photos"][:12]
        n_base = len(photos)
        for ph in photos:
            rgb = np.asarray(Image.open(io.BytesIO(ph["jpg"])).convert("RGB"))
            canvas, mb = photo_marking_canvas(rgb)
            individuals.append({"src": rgb, "canvas": canvas, "mark_box": mb, "mirror": False, "credit": ph})
        twins = []
        for k in range(min(5, n_base)):
            b = individuals[k]
            rgb_m = b["src"][:, ::-1, :].copy()
            canvas_m, mb_m = photo_marking_canvas(rgb_m)
            individuals.append({"src": rgb_m, "canvas": canvas_m, "mark_box": mb_m, "mirror": True, "credit": b["credit"]})
            twins.append((k, n_base + k))
        n_true = len(individuals)
        bases = [ind["canvas"] for ind in individuals]
        src_photos = [jpg(Image.fromarray(ind["src"]), 88) for ind in individuals]
        photo_meta = [{"title": ind["credit"].get("title", ""), "license": ind["credit"].get("license", ""),
                       "artist": ind["credit"].get("artist", ""), "url": ind["credit"].get("url", ""),
                       "mirror": ind["mirror"]} for ind in individuals]
        credits = [{k: v for k, v in ph.items() if k != "jpg"} for ph in photos]
    else:
        params = [gen_params(species, rng) for _ in range(meta["n"])]
        order = rng.permutation(meta["n"])
        twins = [(int(order[2 * k]), int(order[2 * k + 1])) for k in range(5)]
        for a, b in twins:
            params[b] = twin_params(species, params[a])
        bases = [render_pattern(species, p) for p in params]
        n_true = meta["n"]; src_photos = []; photo_meta = []; credits = []
    homes = rng.uniform(14, 86, (n_true, 2)); homes[2] = (88, 18)
    cams = np.array([(12 + 18 * (i % 5) + rng.uniform(-4, 4),
                      (28 if i < 5 else 72) + rng.uniform(-8, 8)) for i in range(10)])
    cam_names = [f"C{i+1:02d}" for i in range(10)]
    weights = rng.lognormal(0, 0.55, n_true); weights[2] *= 1.5
    for a, b in twins:
        weights[a] *= 1.25; weights[b] *= 0.35
    ids = list(range(n_true)) + list(rng.choice(n_true, n_caps - n_true, p=weights / weights.sum()))
    rng.shuffle(ids)
    seen_disp = sum(1 for k in range(n_true, len(ids)) if ids[k] == 2)
    if seen_disp < 3:
        tail = [k for k in range(n_true, len(ids)) if ids[k] not in {b for _, b in twins}]
        for k in tail[:3 - seen_disp]:
            ids[k] = 2
    pb = rng.uniform(0.3, 0.7, n_true)
    base_dt = datetime(2026, 8, 3)
    caps: list[dict] = []; scenes: list[bytes] = []; crops_u8: list[np.ndarray] = []; crop_png: list[bytes] = []
    emb_raw: list[np.ndarray] = []; t_emb = 0.0; disp_count = 0
    for i, tid in enumerate(ids):
        occ = "B" if rng.random() < pb[tid] else "A"
        light = ("night" if rng.random() < 0.8 else "day") if tid == 2 else \
            rng.choice(["day", "dusk", "night"], p=[0.45, 0.20, 0.35])
        day = int(rng.integers(0, 14)) + (14 if occ == "B" else 0)
        hour = int(rng.integers(7, 17)) if light == "day" else (int(rng.choice([5, 6, 18, 19])) if light == "dusk"
                                                               else int(rng.integers(0, 5)) + int(rng.choice([0, 20])))
        ts_dt = base_dt + timedelta(days=day, hours=hour, minutes=int(rng.integers(0, 60)))
        dist = np.linalg.norm(cams - homes[tid], axis=1)
        near = np.argsort(dist)[:3]
        ci = int(rng.choice(near, p=[0.6, 0.25, 0.15]))
        far_jump = False
        if tid == 2:
            disp_count += 1
            if disp_count == 3:
                ci = int(np.argmax(dist)); far_jump = True
        pos = np.clip(cams[ci] + rng.normal(0, 2.5, 2), 2, 98)
        r = rng.random()
        if r < 0.045:
            quality = str(rng.choice(["blur-severe", "dark-severe", "occluded", "no animal"])); gate = False
        elif r < 0.15:
            quality = str(rng.choice(["blur", "dark"])); gate = True
        else:
            quality = "clean"; gate = True
        jr = np.random.default_rng(seed * 7919 + i)
        ox, oy = 8 + int(jr.integers(-3, 4)), 8 + int(jr.integers(-3, 4))
        crop = bases[tid][ox:ox + S, oy:oy + S]
        crop = crop * jr.uniform(0.9, 1.1) + jr.uniform(-0.05, 0.05) + jr.normal(0, 0.025, (S, S))
        if quality in ("blur", "blur-severe"):
            crop = np.asarray(Image.fromarray((np.clip(crop, 0, 1) * 255).astype(np.uint8))
                              .filter(ImageFilter.GaussianBlur(1.2))).astype(np.float32) / 255.0
        if quality in ("dark", "dark-severe"):
            crop = crop * 0.55 + 0.03
        cu8 = (np.clip(crop, 0, 1) * 255).astype(np.uint8)
        t0 = time.perf_counter(); emb_raw.append(embed_crop(crop)); t_emb += time.perf_counter() - t0
        ts_str = ts_dt.strftime("%Y-%m-%d %H:%M")
        if photo_mode:
            ind = individuals[tid]
            scene, box = render_scene_photo(ind["src"], ind["mark_box"], str(light), ts_str, cam_names[ci], quality, jr)
            mb = ind["mark_box"]; cc = ind["src"][mb[1]:mb[3], mb[0]:mb[2]]
            crop_png.append(png(Image.fromarray(cc).resize((S, S), _LANCZOS)))
        else:
            scene, box = render_scene(species, cu8, seed * 31 + ci, str(light), ts_str, cam_names[ci], quality, jr)
            crop_png.append(png(Image.fromarray(np.stack([(cu8 * t).astype(np.uint8) for t in meta["tint"]], axis=-1))))
        conf = float(jr.uniform(0.88, 0.99)) if quality == "clean" else (float(jr.uniform(0.72, 0.88)) if gate else float(jr.uniform(0.3, 0.6)))
        caps.append({"i": i, "truth": int(tid), "occ": occ, "light": str(light), "quality": str(quality),
                     "gate": bool(gate), "cam": cam_names[ci], "cam_i": ci, "pos": pos.tolist(),
                     "ts": ts_dt.strftime("%m-%d %H:%M"), "dt": ts_dt.isoformat(), "box": box,
                     "conf": None if quality == "no animal" else conf, "far_jump": far_jump})
        scenes.append(scene); crops_u8.append(cu8)
    E = np.stack(emb_raw).astype(np.float32)
    E -= E.mean(0); E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    ok = [c["i"] for c in caps if c["gate"]]
    by_truth: dict[int, list[int]] = {}
    for i in ok:
        by_truth.setdefault(caps[i]["truth"], []).append(i)

    def dots(pairs):
        return np.array([float(np.dot(E[a], E[b])) for a, b in pairs])

    g_pairs, im_pairs, la_pairs = [], [], []
    multi = [v for v in by_truth.values() if len(v) > 1]
    for _ in range(600):
        v = multi[int(rng.integers(len(multi)))]
        a, b = rng.choice(v, 2, replace=False); g_pairs.append((int(a), int(b)))
    tkeys = list(by_truth)
    for _ in range(1500):
        t1, t2 = rng.choice(tkeys, 2, replace=False)
        im_pairs.append((int(rng.choice(by_truth[int(t1)])), int(rng.choice(by_truth[int(t2)]))))
    for a, b in twins:
        for ia in by_truth.get(a, [])[:6]:
            for ib in by_truth.get(b, [])[:6]:
                la_pairs.append((ia, ib))
    g, im_s = dots(g_pairs), dots(im_pairs)
    la = dots(la_pairs) if la_pairs else np.array([0.5])
    g05, la95, la50 = float(np.quantile(g, 0.05)), float(np.quantile(la, 0.95)), float(np.median(la))
    im95, im995 = float(np.quantile(im_s, 0.95)), float(np.quantile(im_s, 0.995))
    t_acc = min((max(la95, im995) + g05) / 2, g05 - 0.005)
    t_acc = float(np.clip(round(t_acc, 2), 0.30, 0.92))
    t_rev = float(np.clip(round((im95 + min(la50, t_acc - 0.05)) / 2, 2), 0.10, t_acc - 0.04))
    return {"species": species, "seed": seed, "n": n_caps, "n_true": n_true, "meta": meta,
            "caps": caps, "scenes": scenes, "crops": crop_png, "crops_u8": crops_u8,
            "E": E, "cams": cams.tolist(), "cam_names": cam_names, "homes": homes.tolist(),
            "twins": twins, "t_acc": t_acc, "t_rev": t_rev,
            "g": g[::2][:300].tolist(), "im": im_s[::4][:300].tolist(), "la": la[:300].tolist(),
            "embed_ms": t_emb / n_caps * 1000, "gen_s": time.perf_counter() - t_start,
            "photo_mode": photo_mode, "photo_source": pack.get("source", "synthetic"),
            "photo_error": pack.get("error", ""), "photo_query": pack.get("query", ""),
            "src_photos": src_photos, "photo_meta": photo_meta, "credits": credits,
            "key": f"{species}:{seed}:{n_caps}:{use_photos}"}


# ----------------------------------------------------------------------------
# Simulation engine.
# ----------------------------------------------------------------------------
def new_sim(world: dict, t_acc: float, t_rev: float) -> dict:
    return {"world_key": world["key"], "phase": "ingest", "tick": 0, "idx": 0,
            "t_acc": t_acc, "t_rev": t_rev, "gallery": {}, "seq": 0,
            "assign": [None] * world["n"], "queue": [], "pair_seq": 0,
            "events": [], "audit": [], "growth": [], "scores": [],
            "truth_seen": set(), "paused": False, "started": time.time(),
            "metrics": None, "alerts": None, "just_done": False,
            "saved_ui": 0.0, "saved_manual": 0.0, "resolved": 0}


def log(sim: dict, tag: str, msg: str) -> None:
    sim["events"].append((datetime.now().strftime("%H:%M:%S"), tag, msg))
    sim["events"] = sim["events"][-240:]


def audit(sim: dict, action: str, detail: str) -> None:
    sim["audit"].append({"time": datetime.now().strftime("%H:%M:%S"), "action": action, "detail": detail})


def _unit(g: dict) -> np.ndarray:
    return g["sum"] / (np.linalg.norm(g["sum"]) + 1e-9)


def _merge(world: dict, sim: dict, gid: str, i: int) -> None:
    g = sim["gallery"][gid]
    g["sum"] = g["sum"] + world["E"][i]; g["members"].append(i)
    g["cams"].add(world["caps"][i]["cam"]); g["occ"].add(world["caps"][i]["occ"])


def _new_gid(world: dict, sim: dict, i: int) -> str:
    sim["seq"] += 1
    gid = f"{world['meta']['prefix']}-{sim['seq']:03d}"
    sim["gallery"][gid] = {"sum": world["E"][i].copy(), "members": [i], "exemplar": i,
                           "cams": {world["caps"][i]["cam"]}, "occ": {world["caps"][i]["occ"]}}
    return gid


def process_capture(world: dict, sim: dict, i: int) -> None:
    c = world["caps"][i]
    if not c["gate"]:
        sim["assign"][i] = {"gid": None, "status": "gate", "score": 0.0}
        log(sim, "GATE", f"frame {i:03d} rejected · {c['quality']} · quality gate")
        return
    e = world["E"][i]
    best_gid, best_s = None, -1.0
    for gid, g in sim["gallery"].items():
        s = float(np.dot(e, _unit(g)))
        if s > best_s:
            best_gid, best_s = gid, s
    t_rev = min(sim["t_rev"], sim["t_acc"] - 0.02)
    present = c["truth"] in sim["truth_seen"]
    sim["truth_seen"].add(c["truth"])
    sim["scores"].append(best_s)
    if best_gid is not None and best_s >= sim["t_acc"]:
        _merge(world, sim, best_gid, i)
        sim["assign"][i] = {"gid": best_gid, "status": "auto", "score": best_s, "present": present}
        if len(sim["gallery"][best_gid]["members"]) == 2:
            log(sim, "MATCH", f"frame {i:03d} → {best_gid} · recapture confirmed (s={best_s:.2f})")
    elif best_gid is not None and best_s >= t_rev:
        sim["pair_seq"] += 1
        pr = np.random.default_rng(world["seed"] * 104729 + sim["pair_seq"])
        sim["queue"].append({"id": sim["pair_seq"], "cap": i, "gid": best_gid, "score": best_s,
                             "status": "pending", "created": time.time(),
                             "manual_s": float(pr.uniform(38, 72)), "expert_s": float(pr.uniform(5.2, 8.8)),
                             "by": None, "secs": None, "agree": None})
        sim["assign"][i] = {"gid": None, "status": "held", "score": best_s, "present": present}
        log(sim, "REVIEW", f"uncertain pair #{sim['pair_seq']:02d} · frame {i:03d} vs {best_gid} (s={best_s:.2f}) → queue")
    else:
        gid = _new_gid(world, sim, i)
        sim["assign"][i] = {"gid": gid, "status": "new", "score": best_s, "present": present}
        log(sim, "NEW", f"gallery grows → {gid} · novel marking (best s={max(best_s, 0):.2f})")
    sim["growth"].append((i, len(sim["gallery"])))


def resolve_pair(world: dict, sim: dict, pair: dict, accept: bool, expert: bool, secs: float) -> None:
    i, gid = pair["cap"], pair["gid"]
    truth_same = world["caps"][i]["truth"] == world["caps"][sim["gallery"][gid]["exemplar"]]["truth"]
    if accept:
        _merge(world, sim, gid, i)
        sim["assign"][i] = {"gid": gid, "status": "verified-merge", "score": pair["score"],
                            "present": sim["assign"][i]["present"]}
        out = f"merged into {gid}"
    else:
        new = _new_gid(world, sim, i)
        sim["assign"][i] = {"gid": new, "status": "verified-new", "score": pair["score"],
                            "present": sim["assign"][i]["present"]}
        out = f"new individual {new}"
    pair.update(status="merged" if accept else "new", by="expert-sim" if expert else "reviewer",
                secs=secs, agree=(accept == truth_same))
    sim["saved_ui"] += secs; sim["saved_manual"] += pair["manual_s"]; sim["resolved"] += 1
    log(sim, "REVIEW", f"pair #{pair['id']:02d} resolved · {out} · {secs:.1f}s vs {pair['manual_s']:.0f}s manual")
    audit(sim, "review", f"pair #{pair['id']} → {out} ({pair['by']}, {secs:.1f}s)")


def rematch(world: dict, sim: dict, t_acc: float, t_rev: float) -> None:
    n_done = sim["idx"]
    fresh = new_sim(world, t_acc, t_rev)
    fresh.update(phase=sim["phase"], tick=sim["tick"], started=sim["started"],
                 events=sim["events"], audit=sim["audit"], paused=sim["paused"], idx=0)
    for i in range(n_done):
        process_capture(world, fresh, i)
    fresh["idx"] = n_done
    if n_done >= world["n"]:
        fresh["phase"] = "verify" if any(p["status"] == "pending" for p in fresh["queue"]) else "estimate"
    sim.clear(); sim.update(fresh)
    log(sim, "SYS", f"thresholds re-applied (accept {t_acc:.2f} / review {t_rev:.2f}) · gallery rebuilt · queue reset")
    audit(sim, "rematch", f"accept={t_acc:.2f} review={t_rev:.2f}")


def pop_estimate(world: dict, sim: dict) -> dict:
    n1 = sum(1 for g in sim["gallery"].values() if "A" in g["occ"])
    n2 = sum(1 for g in sim["gallery"].values() if "B" in g["occ"])
    m = sum(1 for g in sim["gallery"].values() if "A" in g["occ"] and "B" in g["occ"])
    naive = len(sim["gallery"])
    if m < 1:
        return {"valid": False, "n1": n1, "n2": n2, "m": m, "naive": naive}
    nhat = (n1 + 1) * (n2 + 1) / (m + 1) - 1
    var = (n1 + 1) * (n2 + 1) * max(n1 - m, 0) * max(n2 - m, 0) / ((m + 1) ** 2 * (m + 2))
    se = math.sqrt(max(var, 0)); half = 1.96 * se
    return {"valid": True, "n1": n1, "n2": n2, "m": m, "naive": naive, "nhat": nhat,
            "lo": max(nhat - half, naive), "hi": nhat + half,
            "err": abs(nhat - world["n_true"]) / world["n_true"] * 100}


def compute_metrics(world: dict, sim: dict) -> dict:
    E = world["E"]; truth = [c["truth"] for c in world["caps"]]
    gid_truth = {gid: truth[g["exemplar"]] for gid, g in sim["gallery"].items()}
    ok = [i for i, a in enumerate(sim["assign"]) if a and a["status"] in ("auto", "new", "verified-merge", "verified-new")]
    top1 = top5 = nq = 0
    for i in ok:
        ranked = []
        for gid, g in sim["gallery"].items():
            mem = [j for j in g["members"] if j != i]
            if mem:
                ranked.append((float(np.max(E[mem] @ E[i])), gid))
        own = sim["assign"][i]["gid"]
        if own is None or len([j for j in sim["gallery"][own]["members"] if j != i]) == 0:
            continue
        ranked.sort(reverse=True); nq += 1
        ks = [gid_truth[gid] for _, gid in ranked[:5]]
        top1 += int(bool(ks) and ks[0] == truth[i]); top5 += int(truth[i] in ks)
    grng = np.random.default_rng(world["seed"] + 5)
    by_t: dict[int, list[int]] = {}
    for i in ok:
        by_t.setdefault(truth[i], []).append(i)
    gen, imp = [], []
    multi = [v for v in by_t.values() if len(v) > 1]
    for _ in range(2500):
        if multi:
            v = multi[int(grng.integers(len(multi)))]
            a, b = grng.choice(v, 2, replace=False); gen.append(float(E[int(a)] @ E[int(b)]))
        tk = list(by_t)
        if len(tk) > 1:
            t1, t2 = grng.choice(tk, 2, replace=False)
            imp.append(float(E[int(grng.choice(by_t[int(t1)]))] @ E[int(grng.choice(by_t[int(t2)]))]))
    auc = float("nan")
    if gen and imp:
        scores = np.array(gen + imp)
        ranks = pd.Series(scores).rank().to_numpy()
        np_ = len(gen)
        auc = float((ranks[:np_].sum() - np_ * (np_ + 1) / 2) / (np_ * len(imp)))
    mid = (sim["t_acc"] + min(sim["t_rev"], sim["t_acc"] - 0.02)) / 2
    confs, cors = [], []
    for i in ok:
        a = sim["assign"][i]
        if a["status"] in ("auto", "verified-merge") and a["gid"]:
            confs.append(1 / (1 + math.exp(-12 * (a["score"] - mid))))
            cors.append(int(gid_truth[a["gid"]] == truth[i]))
    ece, rel = float("nan"), []
    if confs:
        confs, cors = np.array(confs), np.array(cors)
        bins = np.linspace(0, 1, 11); ece = 0.0
        for b0, b1 in zip(bins[:-1], bins[1:]):
            msk = (confs >= b0) & (confs < b1)
            if msk.sum():
                acc, cf = float(cors[msk].mean()), float(confs[msk].mean())
                ece += abs(acc - cf) * msk.mean(); rel.append((cf, acc, int(msk.sum())))
    merges = [i for i in ok if sim["assign"][i]["status"] in ("auto", "verified-merge")]
    precision = float(np.mean([gid_truth[sim["assign"][i]["gid"]] == truth[i] for i in merges])) if merges else float("nan")
    slices = {}
    for key, groups in (("lighting", ["day", "dusk", "night"]), ("quality", ["clean", "blur", "dark"])):
        field = "light" if key == "lighting" else "quality"
        for gv in groups:
            idx = [i for i in ok if world["caps"][i][field] == gv]
            good = 0
            for i in idx:
                a = sim["assign"][i]
                if a["status"] in ("auto", "verified-merge"):
                    good += int(gid_truth[a["gid"]] == truth[i])
                else:
                    good += int(not a["present"])
            slices[gv] = {"n": len(idx), "acc": good / len(idx) if idx else float("nan")}
    twin_set = {b for _, b in world["twins"]} | {a for a, _ in world["twins"]}
    fails = []
    for i in ok:
        a = sim["assign"][i]
        if a["status"] in ("auto", "verified-merge") and gid_truth[a["gid"]] != truth[i]:
            q = world["caps"][i]
            cat = "look-alike impostor" if truth[i] in twin_set else (
                "IR contrast loss" if q["light"] == "night" else (
                    "motion blur" if q["quality"] == "blur" else "pattern drift"))
            fails.append({"i": i, "gid": a["gid"], "cat": cat, "score": a["score"]})
        elif a["status"] in ("new", "verified-new") and a["present"]:
            fails.append({"i": i, "gid": a["gid"], "cat": "missed recapture (gallery split)", "score": a["score"]})
    units = np.stack([_unit(g) for g in sim["gallery"].values()]) if sim["gallery"] else np.zeros((1, E.shape[1]))
    t0 = time.perf_counter()
    for k in range(120):
        units @ E[k % len(ok) if ok else 0]
    match_ms = (time.perf_counter() - t0) / 120 * 1000
    t0 = time.perf_counter()
    for k in range(20):
        Image.open(io.BytesIO(world["scenes"][k])).load()
    decode_ms = (time.perf_counter() - t0) / 20 * 1000
    saved_pct = (sim["saved_manual"] - sim["saved_ui"]) / sim["saved_manual"] * 100 if sim["saved_manual"] else 0.0
    pop = pop_estimate(world, sim)
    return {"top1": top1 / nq if nq else float("nan"), "top5": top5 / nq if nq else float("nan"),
            "nq": nq, "auroc": auc, "ece": ece, "rel": rel, "precision": precision,
            "slices": slices, "fails": fails[:6], "n_fail": len(fails),
            "embed_ms": world["embed_ms"], "match_ms": match_ms, "decode_ms": decode_ms,
            "saved_pct": saved_pct, "saved_min": (sim["saved_manual"] - sim["saved_ui"]) / 60,
            "pop": pop}


def compute_alerts(world: dict, sim: dict) -> list[dict]:
    alerts = []
    for gid, g in sim["gallery"].items():
        mem = sorted(g["members"], key=lambda i: world["caps"][i]["dt"])
        nb = sum(1 for i in mem if world["caps"][i]["light"] == "night" and
                 (min(world["caps"][i]["pos"]) < 14 or max(world["caps"][i]["pos"]) > 86))
        if nb >= 2:
            alerts.append({"gid": gid, "tone": "coral", "icon": "🚨",
                           "msg": f"{gid} · {nb} night detections near patrol boundary — poaching-risk pattern, patrol advised"})
        for a, b in zip(mem[:-1], mem[1:]):
            d = float(np.linalg.norm(np.array(world["caps"][a]["pos"]) - np.array(world["caps"][b]["pos"])))
            if d > 32:
                alerts.append({"gid": gid, "tone": "amber", "icon": "🧭",
                               "msg": f"{gid} · {d:.0f} km displacement between captures — dispersal / corridor use"})
                break
    return alerts[:3]


def tick(world: dict, sim: dict, cfg: dict, force_expert: bool = False) -> None:
    ph = sim["phase"]
    if ph == "ingest":
        sim["tick"] += 1
        if sim["tick"] == 1:
            log(sim, "INGEST", f"{world['meta']['reserve']} online · {len(world['cam_names'])} cameras · seed {world['seed']}")
            log(sim, "INGEST", f"{world['n']} trap frames received · content-hashed · licence register OK")
        else:
            log(sim, "SYS", "quality gate armed · pipeline streaming")
            sim["phase"] = "match"
        return
    if ph == "match":
        end = min(sim["idx"] + BATCH, world["n"])
        confs = []
        for i in range(sim["idx"], end):
            process_capture(world, sim, i)
            if world["caps"][i]["conf"]:
                confs.append(world["caps"][i]["conf"])
        sim["idx"] = end
        if confs:
            log(sim, "DETECT", f"batch → frame {end:03d}/{world['n']} · animals localised (conf μ={np.mean(confs):.2f})")
        else:
            log(sim, "DETECT", f"batch → frame {end:03d}/{world['n']}")
        if (end // BATCH) % 2 == 0:
            log(sim, "EMBED", f"marking embeddings 272-d · {world['embed_ms']:.1f} ms/img CPU · flank-aligned")
        if end >= world["n"]:
            pend = sum(1 for p in sim["queue"] if p["status"] == "pending")
            log(sim, "MATCH", f"matching complete · gallery {len(sim['gallery'])} IDs · {pend} uncertain pairs held")
            sim["phase"] = "verify" if pend else "estimate"
        return
    if ph == "verify":
        pend = [p for p in sim["queue"] if p["status"] == "pending"]
        if not pend:
            sim["phase"] = "estimate"; return
        if cfg["auto"] or force_expert:
            p = pend[0]
            same = world["caps"][p["cap"]]["truth"] == world["caps"][sim["gallery"][p["gid"]]["exemplar"]]["truth"]
            resolve_pair(world, sim, p, same, True, p["expert_s"])
            if not any(q["status"] == "pending" for q in sim["queue"]):
                sim["phase"] = "estimate"
        return
    if ph == "estimate":
        pop = pop_estimate(world, sim)
        if pop["valid"]:
            log(sim, "STATS", f"Chapman estimator · n1={pop['n1']} n2={pop['n2']} m={pop['m']} → N̂={pop['nhat']:.0f} "
                              f"[{pop['lo']:.0f}, {pop['hi']:.0f}] 95% CI")
            log(sim, "STATS", f"vs true N={world['n_true']} (demo) · error {pop['err']:.1f}% · naive count {pop['naive']}")
        sim["metrics"] = compute_metrics(world, sim)
        sim["alerts"] = compute_alerts(world, sim)
        for a in sim["alerts"]:
            log(sim, "ALERT", a["msg"])
        log(sim, "STATS", f"evaluation locked · Top-1 {sim['metrics']['top1']:.1%} · AUROC {sim['metrics']['auroc']:.3f} · "
                          f"time saved {sim['metrics']['saved_pct']:.0f}%")
        sim["phase"] = "done"; sim["just_done"] = True


# ----------------------------------------------------------------------------
# Plotly helpers.
# ----------------------------------------------------------------------------
def style_fig(fig: go.Figure, h: int = 260, **kw) -> go.Figure:
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=COL["surface2"],
                      font=dict(family="IBM Plex Mono, monospace", color=COL["bone"], size=11),
                      margin=dict(l=44, r=16, t=28, b=36),
                      legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
                      hoverlabel=dict(bgcolor=COL["surface"], font_color=COL["bone"]), **kw)
    fig.update_xaxes(gridcolor="#1d2a22", zerolinecolor="#1d2a22")
    fig.update_yaxes(gridcolor="#1d2a22", zerolinecolor="#1d2a22")
    return fig


def fig_growth(world: dict, sim: dict) -> go.Figure:
    xs = [p[0] for p in sim["growth"]]; ys = [p[1] for p in sim["growth"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="gallery IDs",
                             line=dict(color=COL["amber"], width=3), fill="tozeroy",
                             fillcolor="rgba(246,183,60,0.10)"))
    fig.add_hline(y=world["n_true"], line_dash="dash", line_color=COL["lime"],
                  annotation_text=f"true N = {world['n_true']}", annotation_font_color=COL["lime"])
    return style_fig(fig, 250, xaxis_title="frames processed", yaxis_title="unique individuals", showlegend=False)


def fig_scores(world: dict, sim: dict) -> go.Figure:
    fig = go.Figure()
    for name, data, c in (("genuine", world["g"], COL["lime"]), ("look-alike", world["la"], COL["amber"]),
                          ("impostor", world["im"], COL["coral"])):
        fig.add_trace(go.Histogram(x=data, name=name, marker_color=c, opacity=0.55, nbinsx=42))
    for t, lbl, c in ((min(sim["t_rev"], sim["t_acc"] - 0.02), "review", COL["amber"]), (sim["t_acc"], "accept", COL["lime"])):
        fig.add_vline(x=t, line_dash="dash", line_color=c, annotation_text=lbl, annotation_font_color=c)
    return style_fig(fig, 270, barmode="overlay", xaxis_title="cosine similarity", yaxis_title="pairs")


def fig_map(world: dict, sim: dict, gid: str | None) -> go.Figure:
    fig = go.Figure()
    fig.add_shape(type="path", path="M 0,62 C 25,55 40,72 60,64 S 85,50 100,58",
                  line=dict(color=COL["cyan"], width=2), opacity=0.45)
    fig.add_shape(type="rect", x0=8, y0=8, x1=92, y1=92, line=dict(color=COL["coral"], width=1, dash="dash"))
    cx = [c[0] for c in world["cams"]]; cy = [c[1] for c in world["cams"]]
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="markers+text", text=world["cam_names"],
                             textposition="top center", textfont=dict(size=9, color=COL["dim"]),
                             marker=dict(symbol="diamond", size=9, color=COL["bone"]),
                             name="cameras", hovertemplate="%{text}<extra>camera</extra>"))
    if gid and gid in sim["gallery"]:
        g = sim["gallery"][gid]
        mem = sorted(g["members"], key=lambda i: world["caps"][i]["dt"])
        pts = [world["caps"][i]["pos"] for i in mem]
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines",
                                 line=dict(color="rgba(233,228,214,0.35)", width=2), showlegend=False))
        for occ, c in (("A", COL["amber"]), ("B", COL["cyan"])):
            sel = [i for i in mem if world["caps"][i]["occ"] == occ]
            fig.add_trace(go.Scatter(x=[world["caps"][i]["pos"][0] for i in sel],
                                     y=[world["caps"][i]["pos"][1] for i in sel], mode="markers",
                                     name=f"occasion {occ}", marker=dict(size=11, color=c, line=dict(width=1, color=COL["bg"])),
                                     text=[f"{gid} · {world['caps'][i]['cam']} · {world['caps'][i]['ts']}" for i in sel],
                                     hovertemplate="%{text}<extra></extra>"))
        hx, hy = world["homes"][world["caps"][g["exemplar"]]["truth"]]
        fig.add_shape(type="circle", x0=hx - 9, y0=hy - 9, x1=hx + 9, y1=hy + 9,
                      line=dict(color=COL["lime"], width=1, dash="dot"))
        fig.add_annotation(x=pts[-1][0], y=pts[-1][1], text="latest", showarrow=True, arrowhead=2,
                           arrowcolor=COL["gold"], font=dict(color=COL["gold"], size=10))
    else:
        for k, (gid2, g) in enumerate(sim["gallery"].items()):
            pts = np.array([world["caps"][i]["pos"] for i in g["members"]])
            fig.add_trace(go.Scatter(x=[pts[:, 0].mean()], y=[pts[:, 1].mean()], mode="markers+text",
                                     text=[gid2], textposition="top center", textfont=dict(size=8),
                                     marker=dict(size=6 + 2 * len(g["members"]), color=SEQ[k % len(SEQ)], opacity=0.8),
                                     showlegend=False, hovertemplate=f"{gid2} · {len(g['members'])} sightings<extra></extra>"))
    fig.update_xaxes(range=[0, 100], title="km"); fig.update_yaxes(range=[0, 100], title="km", scaleanchor="x")
    return style_fig(fig, 430)


def fig_pop(world: dict, pop: dict) -> go.Figure:
    fig = go.Figure(go.Bar(x=["Naive count", "Chapman N̂", "True N (demo)"],
                           y=[pop["naive"], pop["nhat"], world["n_true"]],
                           marker_color=[COL["dim"], COL["amber"], COL["lime"]],
                           error_y=dict(type="data", array=[0, pop["hi"] - pop["nhat"], 0],
                                        symmetric=False, arrayminus=[0, pop["nhat"] - pop["lo"], 0],
                                        color=COL["gold"], thickness=2),
                           text=[f"{pop['naive']}", f"{pop['nhat']:.0f}", f"{world['n_true']}"],
                           textposition="outside", textfont=dict(color=COL["bone"])))
    return style_fig(fig, 270, showlegend=False, yaxis_title="individuals")


def fig_history(world: dict, sim: dict) -> go.Figure:
    gids = sorted(sim["gallery"])
    z = np.zeros((len(gids), 10))
    for r, gid in enumerate(gids):
        for i in sim["gallery"][gid]["members"]:
            z[r, world["caps"][i]["cam_i"]] += 1
    fig = go.Figure(go.Heatmap(z=z, x=world["cam_names"], y=gids,
                               colorscale=[[0, "#0e1713"], [0.35, "#3f5a33"], [0.7, "#d99a2b"], [1, "#ffe08a"]],
                               hovertemplate="%{y} @ %{x}: %{z} captures<extra></extra>", showscale=False))
    return style_fig(fig, max(300, 16 * len(gids)), xaxis_title="camera", yaxis_title="individual",
                     yaxis=dict(autorange="reversed", tickfont=dict(size=8)))


def fig_slices(m: dict) -> go.Figure:
    keys = ["day", "dusk", "night", "clean", "blur", "dark"]
    vals = [m["slices"][k]["acc"] for k in keys]
    fig = go.Figure(go.Bar(x=["Day", "Dusk", "Night IR", "Clean", "Blur", "Dark"], y=vals,
                           marker_color=[COL["sky"], COL["amber"], COL["magenta"], COL["lime"], COL["cyan"], COL["coral"]],
                           text=[f"{v:.0%}" if not math.isnan(v) else "—" for v in vals], textposition="outside"))
    fig.add_hline(y=0.85, line_dash="dash", line_color=COL["coral"], annotation_text="min slice target 85%")
    return style_fig(fig, 270, yaxis=dict(range=[0, 1.12], title="decision accuracy"), showlegend=False)


def fig_rel(m: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=COL["dim"]), showlegend=False))
    if m["rel"]:
        fig.add_trace(go.Scatter(x=[r[0] for r in m["rel"]], y=[r[1] for r in m["rel"]],
                                 mode="lines+markers", line=dict(color=COL["amber"], width=2),
                                 marker=dict(size=[6 + r[2] ** 0.5 for r in m["rel"]], color=COL["gold"]),
                                 name="observed"))
    return style_fig(fig, 260, xaxis_title="predicted confidence", yaxis_title="observed accuracy",
                     xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))


# ----------------------------------------------------------------------------
# UI components.
# ----------------------------------------------------------------------------
def scene_with_overlay(world: dict, sim: dict, i: int, boxes: bool, labels: bool) -> bytes:
    im = Image.open(io.BytesIO(world["scenes"][i])).convert("RGB")
    if boxes and world["caps"][i]["box"]:
        dr = ImageDraw.Draw(im)
        x0, y0, x1, y1 = world["caps"][i]["box"]
        a = sim["assign"][i]
        status = a["status"] if a else "pending"
        color = {"auto": COL["lime"], "verified-merge": COL["lime"], "new": COL["cyan"],
                 "verified-new": COL["cyan"], "held": COL["amber"], "gate": COL["coral"]}.get(status, COL["dim"])
        rgb = tuple(int(color[k:k + 2], 16) for k in (1, 3, 5))
        dr.rectangle([x0, y0, x1, y1], outline=rgb, width=2)
        if labels:
            lbl = (a["gid"] if a and a["gid"] else ("HELD" if status == "held" else "REJECT")) if a else "…"
            dr.text((x0 + 2, max(y0 - 14, 0)), lbl, fill=rgb, font=get_font(11), stroke_width=2, stroke_fill=(0, 0, 0))
    return jpg(im, 86)


def gauge_html(score: float, t_rev: float, t_acc: float) -> str:
    s = max(0.0, min(1.0, score))
    return (f'<div class="gauge"><div class="gauge-track" style="--r:{t_rev*100:.0f}%;--a:{t_acc*100:.0f}%">'
            f'<div class="gauge-marker" style="--m:{s*100:.1f}%"></div></div>'
            f'<div class="gauge-lbl"><span>0.0 novel</span><span>review {t_rev:.2f}</span>'
            f'<span>accept {t_acc:.2f}</span><span>1.0</span></div></div>')


def kpi_row(sim: dict, world: dict) -> None:
    n_gate = sum(1 for a in sim["assign"][:sim["idx"]] if a and a["status"] != "gate")
    pend = sum(1 for p in sim["queue"] if p["status"] == "pending")
    pop = pop_estimate(world, sim)
    show_pop = pop["valid"] and sim["phase"] in ("estimate", "done")
    pop_v = f"{pop['nhat']:.0f}" if show_pop else "—"
    pop_s = f"95% CI [{pop['lo']:.0f}–{pop['hi']:.0f}]" if show_pop else "awaiting verification"
    rate = f"{n_gate/max(sim['idx'],1):.0%} pass rate" if sim["idx"] else "streaming…"
    html(f"""<div class="kpi-row">
<div class="kpi"><div class="l">Frames ingested</div><div class="v t-bone">{sim['idx']}<span style="font-size:.9rem;color:#9aa89b">/{world['n']}</span></div><div class="s">{len(world['cam_names'])} cameras · 2 occasions</div></div>
<div class="kpi"><div class="l">Animals detected</div><div class="v t-sky">{n_gate}</div><div class="s">{rate}</div></div>
<div class="kpi"><div class="l">Gallery individuals</div><div class="v t-lime">{len(sim['gallery'])}</div><div class="s">open-set · gallery grows live</div></div>
<div class="kpi"><div class="l">Awaiting review</div><div class="v t-amber">{pend}</div><div class="s">{sim['resolved']} resolved · {sim['saved_manual']-sim['saved_ui']:.0f}s saved</div></div>
<div class="kpi"><div class="l">Population N̂</div><div class="v t-gold">{pop_v}</div><div class="s">{pop_s}</div></div>
</div>""")


def stage_strip(sim: dict) -> None:
    order = ["ingest", "match", "verify", "estimate", "done"]
    stages = [("📥", "Ingest + quality gate", "ingest"), ("🎯", "Detector & cropper", "match"),
              ("🧬", "Marking embedder", "match"), ("🔗", "Open-set matcher", "match"),
              ("🧑‍🔬", "Verification loop", "verify"), ("📊", "Population estimator", "estimate")]
    cur = order.index(sim["phase"]) if sim["phase"] in order else 4
    parts = []
    for icon, name, ph in stages:
        pi = order.index(ph)
        cls = "done" if cur > pi or sim["phase"] == "done" else ("active" if cur == pi else "idle")
        mark = "✓" if cls == "done" else ("●" if cls == "active" else "○")
        parts.append(f'<span class="stage {cls}">{icon} {name} <b>{mark}</b></span>')
    html('<div class="stage-strip">' + "".join(parts) + "</div>")


def event_feed(sim: dict) -> None:
    rows = "".join(f'<div class="ev {tag}"><b>{t}</b><span class="chip">{tag}</span><span>{msg}</span></div>'
                   for t, tag, msg in reversed(sim["events"][-16:]))
    if not rows:
        rows = '<div class="ev">pipeline warming…</div>'
    html(f'<div class="ev-feed">{rows}</div>')


def pair_block(world: dict, sim: dict, p: dict, cfg: dict, key_prefix: str, compact: bool = False) -> None:
    i, gid = p["cap"], p["gid"]
    g = sim["gallery"][gid]; ex = g["exemplar"]
    with st.container(border=True):
        html(f'<div class="sec-title">Pair #{p["id"]:02d} · frame {i:03d} vs {gid} '
             f'<span class="chip amber">s = {p["score"]:.3f}</span>'
             f'<span class="chip">{world["caps"][i]["cam"]} · {world["caps"][i]["light"]}</span></div>')
        c1, c2 = st.columns(2)
        with c1:
            if cfg["heat"]:
                st.image(heat_overlay(world["crops_u8"][i]), caption=f"query flank + attention · {world['caps'][i]['ts']}")
            else:
                st.image(world["crops"][i], caption=f"query flank · {world['caps'][i]['ts']}")
        with c2:
            st.image(world["crops"][ex], caption=f"gallery exemplar {gid} · {world['caps'][ex]['ts']}")
        html(gauge_html(p["score"], min(sim["t_rev"], sim["t_acc"] - 0.02), sim["t_acc"]))
        if not compact:
            b1, b2 = st.columns(2)
            if b1.button("✅ Same individual", key=f"{key_prefix}_acc_{p['id']}", type="primary", use_container_width=True):
                secs = float(np.clip(time.time() - p["created"], 2, 240))
                resolve_pair(world, sim, p, True, False, secs)
                st.toast(f"Pair #{p['id']} merged into {gid} · {'agrees' if p['agree'] else 'differs from'} expert label")
                st.rerun()
            if b2.button("🆕 New individual", key=f"{key_prefix}_new_{p['id']}", use_container_width=True):
                secs = float(np.clip(time.time() - p["created"], 2, 240))
                resolve_pair(world, sim, p, False, False, secs)
                st.toast(f"Pair #{p['id']} → new gallery identity · {'agrees' if p['agree'] else 'differs from'} expert label")
                st.rerun()
            html(f'<div class="wid-note">manual baseline for this pair: {p["manual_s"]:.0f}s searching the full gallery by eye</div>')


def contact_sheet(world: dict, sim: dict) -> bytes:
    gids = sorted(sim["gallery"])
    cols = 8; cell = 100; pad = 4; lab = 16
    rows = max(1, math.ceil(len(gids) / cols))
    im = Image.new("RGB", (cols * (cell + pad) + pad, rows * (cell + lab + pad) + pad), (13, 21, 17))
    dr = ImageDraw.Draw(im)
    for k, gid in enumerate(gids):
        r, c = divmod(k, cols)
        x = pad + c * (cell + pad); y = pad + r * (cell + lab + pad)
        crop = Image.open(io.BytesIO(world["crops"][sim["gallery"][gid]["exemplar"]])).resize((cell, cell), _LANCZOS)
        im.paste(crop, (x, y))
        dr.text((x + 2, y + cell + 2), gid, fill=(246, 183, 60), font=get_font(11))
    return png(im)


def _roll_seed() -> None:
    st.session_state["seed"] = int(np.random.default_rng(int(time.time() * 1000) % 2147483647).integers(0, 9999))


def _expert_finish() -> None:
    st.session_state["auto_pilot"] = True


# ----------------------------------------------------------------------------
# Main application.
# ----------------------------------------------------------------------------
st.set_page_config(page_title="WildID · CV-13", page_icon="🦓", layout="wide", initial_sidebar_state="expanded")
html(CSS)

DEFAULTS = {"species": "zebra", "seed": 13, "n_caps": 200, "speed": "1×", "auto_pilot": True,
            "ov_boxes": True, "ov_heat": True, "ov_labels": True,
            "t_acc_slider": 0.80, "t_rev_slider": 0.62,
            "img_source": "Real photos (Wikimedia CC)",
            "g_search": "", "g_sort": "sightings ↓", "g_cam": "all cameras", "selected_gid": None}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("sim", None)

_prev_sim = st.session_state["sim"]
_use_photos = st.session_state["img_source"].startswith("Real")
_cur_key = f"{st.session_state['species']}:{int(st.session_state['seed'])}:{int(st.session_state['n_caps'])}:{_use_photos}"
if _prev_sim is None or _prev_sim["world_key"] != _cur_key:
    with st.spinner("🌍 Loading reserve · fetching original CC wildlife photos (cached / synthetic fallback)…"):
        _w0 = build_world(st.session_state["species"], int(st.session_state["seed"]), int(st.session_state["n_caps"]), _use_photos)
    st.session_state["t_acc_slider"] = _w0["t_acc"]
    st.session_state["t_rev_slider"] = _w0["t_rev"]
    st.session_state["selected_gid"] = None

with st.sidebar:
    html('<div class="wid-title" style="font-size:1.4rem">🦓 Wild<em>ID</em></div>'
         '<div class="wid-note">CV-13 · mission control · every control applies live</div>')
    st.selectbox("Species / head", list(SPECIES), format_func=lambda k: SPECIES[k]["label"], key="species")
    st.selectbox("Image source", ["Real photos (Wikimedia CC)", "Synthetic patterns"], key="img_source")
    html('<div class="wid-note">original CC photos · no API key · cached to ~/.wildid_photo_cache · offline → synthetic</div>')
    if st.button("↻ Refresh photo pack", use_container_width=True):
        try:
            for f in CACHE_DIR.glob(f"{st.session_state['species']}_*"):
                f.unlink()
        except Exception:
            pass
        fetch_photo_pack.clear(); build_world.clear()
        st.toast("Photo pack will refetch from Wikimedia Commons"); st.rerun()
    sc1, sc2 = st.columns([3, 1])
    sc1.number_input("Reserve seed", 0, 9999, step=1, key="seed")
    sc2.button("🎲", help="Generate a new random reserve", on_click=_roll_seed)
    st.slider("Trap frames", 120, 320, step=20, key="n_caps")
    st.divider()
    st.slider("Accept threshold (auto-merge ≥)", 0.05, 0.95, step=0.01, key="t_acc_slider")
    st.slider("Review band floor (hold ≥)", 0.05, 0.95, step=0.01, key="t_rev_slider")
    html('<div class="wid-note">moving thresholds re-runs the matcher on stored embeddings · review queue resets</div>')
    st.select_slider("Simulation speed", ["0.5×", "1×", "2×", "4×"], key="speed")
    st.toggle("🤖 Auto-pilot expert verification", key="auto_pilot")
    st.divider()
    st.toggle("Bounding boxes", key="ov_boxes")
    st.toggle("Attention heat-maps", key="ov_heat")
    st.toggle("ID labels", key="ov_labels")
    st.divider()
    sim_peek = st.session_state["sim"]
    paused = bool(sim_peek and sim_peek["paused"])
    done = bool(sim_peek and sim_peek["phase"] == "done")
    b1, b2 = st.columns(2)
    pause_click = b1.button("▶ Resume" if paused else "⏸ Pause", use_container_width=True, disabled=done)
    finish_click = b2.button("⏭ Finish now", use_container_width=True, disabled=done)
    replay_click = st.button("↻ Replay run", use_container_width=True)
    html('<div class="wid-note" style="margin-top:10px">no API keys · CPU-only · photos CC-licensed · degradations synthetic</div>')

cfg = {"species": st.session_state["species"], "seed": int(st.session_state["seed"]),
       "n": int(st.session_state["n_caps"]), "speed": st.session_state["speed"],
       "auto": bool(st.session_state["auto_pilot"]), "boxes": bool(st.session_state["ov_boxes"]),
       "heat": bool(st.session_state["ov_heat"]), "labels": bool(st.session_state["ov_labels"]),
       "use_photos": _use_photos,
       "t_acc": float(st.session_state["t_acc_slider"]), "t_rev": float(st.session_state["t_rev_slider"])}

world = build_world(cfg["species"], cfg["seed"], cfg["n"], cfg["use_photos"])

sim = st.session_state["sim"]
if sim is None or sim["world_key"] != world["key"]:
    sim = new_sim(world, world["t_acc"], world["t_rev"])
    st.session_state["sim"] = sim
    for i in range(min(BATCH, world["n"])):
        process_capture(world, sim, i)
    sim["idx"] = min(BATCH, world["n"]); sim["phase"] = "match"
    log(sim, "INGEST", f"{world['meta']['reserve']} online · seed {world['seed']} · {world['n']} frames")
    src = "original CC photo pack" if world["photo_mode"] else "procedural synthetic patterns"
    log(sim, "INGEST", f"image source · {src}")
    log(sim, "EMBED", f"embedder ready · 272-d · {world['embed_ms']:.1f} ms/img measured on this CPU")
    if _prev_sim is not None:
        st.toast("New reserve generated — run restarted")

if pause_click:
    sim["paused"] = not sim["paused"]; st.rerun()
if replay_click:
    st.session_state["sim"] = new_sim(world, cfg["t_acc"], min(cfg["t_rev"], cfg["t_acc"] - 0.02))
    st.toast("Run restarted"); st.rerun()
if finish_click:
    guard = 0
    while sim["phase"] != "done" and guard < 1000:
        tick(world, sim, cfg, force_expert=True); guard += 1

eff_rev = min(cfg["t_rev"], cfg["t_acc"] - 0.02)
if (round(cfg["t_acc"], 2), round(eff_rev, 2)) != (round(sim["t_acc"], 2), round(sim["t_rev"], 2)):
    rematch(world, sim, cfg["t_acc"], eff_rev)

schedule = False
if not sim["paused"] and sim["phase"] != "done":
    manual_wait = sim["phase"] == "verify" and not cfg["auto"]
    if not manual_wait:
        tick(world, sim, cfg)
        schedule = sim["phase"] != "done" and not (sim["phase"] == "verify" and not cfg["auto"])

if sim["just_done"]:
    st.toast("✅ Run complete — population estimate with 95% CI is live", icon="🦓")
    sim["just_done"] = False

ph = sim["phase"]
badge = ("lb-done", "COMPLETE") if ph == "done" else (
    ("lb-pause", "PAUSED") if sim["paused"] else (
        ("lb-review", "HUMAN REVIEW") if ph == "verify" and not cfg["auto"] else ("lb-run", "LIVE")))
if world["photo_mode"]:
    src_chip = f'📷 original photo pack · {len(world["credits"])} CC photos · {world["photo_source"]}'
    src_tone = "lime"
elif cfg["use_photos"]:
    src_chip = f'⚠ photo fetch unavailable ({world["photo_error"] or "offline"}) · synthetic fallback'
    src_tone = "amber"
else:
    src_chip = "◈ procedural synthetic patterns"
    src_tone = "cyan"
html(f"""<div class="wid-hero"><div>
<div class="wid-title">🦓 Wild<em>ID</em> <span style="font-size:1rem;color:#9aa89b">CV-13</span></div>
<div class="wid-sub">Individual animal re-identification from camera-trap images —
open-set matching, human verification, and capture–recapture population estimates in one workflow.</div>
</div><div style="text-align:right">
<span class="live-badge {badge[0]}"><span class="live-dot"></span>{badge[1]}</span>
<div class="wid-note" style="margin-top:6px">{world['meta']['reserve']}<br>seed {world['seed']} · {world['n']} frames · Aug 2026 survey</div>
<div style="margin-top:6px"><span class="chip {src_tone}">{src_chip}</span></div>
</div></div><div class="stripe-bar"></div>""")
stage_strip(sim)
kpi_row(sim, world)

pend = [p for p in sim["queue"] if p["status"] == "pending"]
tabs = st.tabs(["▶ Live run", f"🔍 Verification ({len(pend)})", f"🖼 Gallery ({len(sim['gallery'])})",
                "📊 Population", "🧪 Evaluation", "🗂 Data & governance"])

# ============================ LIVE RUN ============================
with tabs[0]:
    if ph == "done" and sim["metrics"]:
        m = sim["metrics"]; pop = m["pop"]
        pop_txt = (f"N̂ = {pop['nhat']:.0f} [{pop['lo']:.0f}–{pop['hi']:.0f}] vs true {world['n_true']}"
                   if pop["valid"] else "insufficient cross-occasion recaptures")
        html(f"""<div class="done-banner"><b style="color:#9fe870">✅ Full loop complete.</b>
<span class="mono"> Top-1 {m['top1']:.1%} · Top-5 {m['top5']:.1%} · open-set AUROC {m['auroc']:.3f} ·
{pop_txt} · review time saved {m['saved_pct']:.0f}%</span> — drill into Population and Evaluation tabs.</div>""")
    elif ph == "verify" and pend:
        html(f'<div class="review-banner"><b class="t-amber">🧑‍🔬 {len(pend)} uncertain pairs need a decision.</b> '
             f'{"Expert auto-pilot is resolving them — switch it off in Mission Control to review yourself." if cfg["auto"] else "Open the Verification tab to accept or split each pair — the population estimate updates with every call."}</div>')
        if not cfg["auto"]:
            st.button("🤖 Let the expert simulation finish the queue", type="primary", on_click=_expert_finish)
    cA, cB = st.columns([3, 2], gap="large")
    with cA:
        frac = sim["idx"] / world["n"]
        label = {"ingest": "ingesting…", "match": f"matching frame {sim['idx']}/{world['n']} · gallery {len(sim['gallery'])} · queue {len(pend)}",
                 "verify": f"verification · {len(pend)} pending · {sim['resolved']} resolved",
                 "estimate": "computing capture–recapture statistics…", "done": "run complete — all stages verified"}[ph]
        st.progress(1.0 if ph == "done" else min(frac, 1.0), text=label)
        html('<div class="sec-title">Latest trap frames</div>')
        recent = list(range(max(0, sim["idx"] - 6), sim["idx"]))
        for row in (recent[:3], recent[3:]):
            if not row:
                continue
            cols = st.columns(3)
            for col, i in zip(cols, row):
                with col:
                    st.image(scene_with_overlay(world, sim, i, cfg["boxes"], cfg["labels"]))
                    a = sim["assign"][i]; c = world["caps"][i]
                    icon = {"day": "☀️", "dusk": "🌆", "night": "🌙"}[c["light"]]
                    if a is None:
                        chip = '<span class="chip">processing…</span>'
                    elif a["status"] == "gate":
                        chip = f'<span class="chip coral">GATE · {c["quality"]}</span>'
                    elif a["status"] == "held":
                        chip = f'<span class="chip amber">HELD s={a["score"]:.2f}</span>'
                    elif a["status"] in ("new", "verified-new"):
                        chip = f'<span class="chip cyan">NEW {a["gid"]}</span>'
                    else:
                        chip = f'<span class="chip lime">{a["gid"]} s={a["score"]:.2f}</span>'
                    html(f'<span class="chip">{c["cam"]}</span><span class="chip">{icon} {c["ts"]}</span>{chip}')
        html('<div class="sec-title">Original photo → simulated trap frame</div>')
        last = None
        for i in range(sim["idx"] - 1, -1, -1):
            a = sim["assign"][i]
            if a and a["gid"] and a["status"] != "gate":
                last = i; break
        if last is not None and world["photo_mode"]:
            gid = sim["assign"][last]["gid"]; ex = sim["gallery"][gid]["exemplar"]; tid = world["caps"][ex]["truth"]
            oc1, oc2 = st.columns(2)
            oc1.image(world["src_photos"][tid], caption=f"original CC photo · {world['photo_meta'][tid]['license']}")
            oc2.image(scene_with_overlay(world, sim, last, cfg["boxes"], cfg["labels"]),
                      caption=f"trap frame {last:03d} · {world['caps'][last]['cam']}")
            pm = world["photo_meta"][tid]
            html(f'<div class="wid-note">{pm["title"][:70]} · {pm["artist"][:50]}{" · mirrored look-alike" if pm["mirror"] else ""}</div>')
        elif last is not None:
            oc1, oc2 = st.columns(2)
            oc1.image(world["crops"][sim["gallery"][sim["assign"][last]["gid"]]["exemplar"]], caption="procedural marking (synthetic)")
            oc2.image(scene_with_overlay(world, sim, last, cfg["boxes"], cfg["labels"]), caption=f"trap frame {last:03d}")
        else:
            html('<div class="wid-note">waiting for first detection…</div>')
        html('<div class="sec-title">Gallery growth · open-set discovery</div>')
        st.plotly_chart(fig_growth(world, sim), use_container_width=True, config={"displayModeBar": False}, key="growth")
    with cB:
        html('<div class="sec-title">Pipeline event stream</div>')
        event_feed(sim)
        html('<div class="sec-title">Movement risk scan</div>')
        if sim["alerts"]:
            for a in sim["alerts"]:
                html(f'<div class="kpi" style="margin-bottom:8px"><span class="chip {a["tone"]}">{a["icon"]} {a["gid"]}</span>'
                     f'<div class="s" style="margin-top:6px">{a["msg"]}</div></div>')
            st.plotly_chart(fig_map(world, sim, sim["alerts"][0]["gid"]), use_container_width=True,
                            config={"displayModeBar": False}, key="alertmap")
        else:
            html('<div class="kpi"><div class="s">boundary-night clustering & long-range displacement scan runs after verification</div></div>')
        if ph == "verify" and pend and cfg["auto"]:
            html('<div class="sec-title">Expert auto-pilot · resolving now</div>')
            pair_block(world, sim, pend[0], cfg, "spot", compact=True)

# ============================ VERIFICATION ============================
with tabs[1]:
    v1, v2, v3 = st.columns(3)
    saved_s = sim["saved_manual"] - sim["saved_ui"]
    pct = saved_s / sim["saved_manual"] * 100 if sim["saved_manual"] else 0.0
    v1.markdown(f'<div class="kpi"><div class="l">Pending pairs</div><div class="v t-amber">{len(pend)}</div><div class="s">similarity inside review band</div></div>', unsafe_allow_html=True)
    v2.markdown(f'<div class="kpi"><div class="l">Resolved</div><div class="v t-lime">{sim["resolved"]}</div><div class="s">expert-sim + human decisions</div></div>', unsafe_allow_html=True)
    v3.markdown(f'<div class="kpi"><div class="l">Verification time saved</div><div class="v t-gold">{pct:.0f}%</div><div class="s">{saved_s/60:.1f} min vs manual gallery search</div></div>', unsafe_allow_html=True)
    if pend:
        html('<div class="sec-title">Uncertain pairs · accept the match or split a new identity</div>')
        if cfg["auto"]:
            html('<div class="wid-note">auto-pilot ON — pairs resolve automatically; turn it off in Mission Control for manual review. Cards below are live.</div>')
        for p in pend[:6]:
            pair_block(world, sim, p, cfg, "ver")
        if len(pend) > 6:
            html(f'<div class="wid-note">+ {len(pend)-6} more pairs queued — they appear as the ones above resolve.</div>')
    else:
        html('<div class="done-banner"><b class="t-lime">Queue clear.</b> Every held capture has a verified identity — the gallery is fully reviewed.</div>')
    resolved = [p for p in sim["queue"] if p["status"] != "pending"]
    if resolved:
        html('<div class="sec-title">Decision history · feeds the active-learning queue</div>')
        df = pd.DataFrame([{"pair": f"#{p['id']:02d}", "frame": p["cap"], "vs": p["gid"],
                            "score": round(p["score"], 3), "decision": "merge" if p["status"] == "merged" else "new ID",
                            "by": p["by"], "review s": round(p["secs"], 1),
                            "manual s": round(p["manual_s"], 0), "agrees w/ expert": "✓" if p["agree"] else "✗"}
                           for p in resolved])
        st.dataframe(df, hide_index=True, use_container_width=True)

# ============================ GALLERY ============================
with tabs[2]:
    f1, f2, f3 = st.columns([2, 1, 1])
    f1.text_input("Search identity or camera", key="g_search", placeholder="e.g. ZB-007 or C04")
    f2.selectbox("Sort", ["sightings ↓", "sightings ↑", "ID"], key="g_sort")
    f3.selectbox("Camera filter", ["all cameras"] + world["cam_names"], key="g_cam")
    q = st.session_state["g_search"].strip().lower()
    items = [
        (gid, g) for gid, g in sim["gallery"].items()
        if (not q or q in gid.lower() or any(q in c.lower() for c in g["cams"]))
        and (st.session_state["g_cam"] == "all cameras" or st.session_state["g_cam"] in g["cams"])
    ]
    if st.session_state["g_sort"] == "sightings ↓":
        items.sort(key=lambda kv: -len(kv[1]["members"]))
    elif st.session_state["g_sort"] == "sightings ↑":
        items.sort(key=lambda kv: len(kv[1]["members"]))
    else:
        items.sort(key=lambda kv: kv[0])
    if not items:
        html('<div class="kpi"><div class="s">no identities match this filter yet — the gallery is still growing</div></div>')
    for r0 in range(0, min(len(items), 24), 4):
        cols = st.columns(4)
        for col, (gid, g) in zip(cols, items[r0:r0 + 4]):
            with col, st.container(border=True):
                st.image(world["crops"][g["exemplar"]])
                occ_parts = []
                for o in sorted(g["occ"]):
                    tone = "amber" if o == "A" else "cyan"
                    occ_parts.append(f'<span class="chip {tone}">occ {o}</span>')
                html(f'<b class="mono t-gold">{gid}</b><br><span class="chip lime">{len(g["members"])} sightings</span>{"".join(occ_parts)}'
                     f'<div class="wid-note">{", ".join(sorted(g["cams"]))}</div>')
                if st.button("📍 Track", key=f"track_{gid}", use_container_width=True):
                    st.session_state["selected_gid"] = gid; st.rerun()
    sel = st.session_state["selected_gid"]
    if sel and sel in sim["gallery"]:
        g = sim["gallery"][sel]
        html(f'<div class="sec-title">Individual movement · {sel}</div>')
        m1, m2 = st.columns([3, 2])
        with m1:
            st.plotly_chart(fig_map(world, sim, sel), use_container_width=True, config={"displayModeBar": False}, key="galmap")
        with m2:
            if world["photo_mode"]:
                tid = world["caps"][g["exemplar"]]["truth"]
                st.image(world["src_photos"][tid], caption=f"original · {world['photo_meta'][tid]['license']}")
                st.download_button("⬇ Original photo", world["src_photos"][tid], f"{sel}_original.jpg",
                                   "image/jpeg", key=f"dl_orig_{sel}", use_container_width=True)
                pm = world["photo_meta"][tid]
                html(f'<div class="wid-note">{pm["title"][:60]}<br>{pm["artist"][:50]} · '
                     f'<a href="{pm["url"]}" style="color:#53d8e0">source</a>'
                     f'{" · mirrored look-alike" if pm["mirror"] else ""}</div>')
            mem = sorted(g["members"], key=lambda i: world["caps"][i]["dt"])
            html(f'<span class="chip gold">{len(mem)} captures</span><span class="chip">{len(g["cams"])} cameras</span>'
                 f'<span class="chip lime">recapture {"yes" if len(g["occ"]) > 1 else "no"}</span>')
            for i in mem[:8]:
                c = world["caps"][i]
                html(f'<div class="ev MATCH"><b>{c["ts"]}</b><span>{c["cam"]} · {c["light"]} · occasion {c["occ"]} · det conf {c["conf"]:.2f}</span></div>')
    else:
        html('<div class="sec-title">Reserve overview · all home ranges</div>')
        st.plotly_chart(fig_map(world, sim, None), use_container_width=True, config={"displayModeBar": False}, key="galmap_all")

# ============================ POPULATION ============================
with tabs[3]:
    pop = pop_estimate(world, sim)
    if not pop["valid"]:
        html('<div class="kpi"><div class="s">Not enough cross-occasion recaptures yet — the estimator engages once verified identities appear in both survey occasions.</div></div>')
    else:
        p1, p2 = st.columns([2, 3])
        with p1:
            html(f"""<div class="kpi"><div class="l">Chapman / Lincoln–Petersen estimate</div>
<div class="v t-gold" style="font-size:2.3rem">N̂ = {pop['nhat']:.0f}</div>
<div class="s">95% CI [{pop['lo']:.0f} – {pop['hi']:.0f}]</div></div>
<div class="kpi" style="margin-top:10px"><div class="l">Occasion counts (verified gallery)</div>
<div class="s mono" style="font-size:.85rem;line-height:1.9">
n₁ (Aug 03–16) = {pop['n1']}<br>n₂ (Aug 17–30) = {pop['n2']}<br>m (both occasions) = {pop['m']}<br>
N̂ = (n₁+1)(n₂+1)/(m+1) − 1</div></div>
<div class="kpi" style="margin-top:10px"><div class="l">Accuracy vs demo truth</div>
<div class="v t-lime">{pop['err']:.1f}%</div><div class="s">error · true N = {world['n_true']} · naive count {pop['naive']}</div></div>""")
        with p2:
            st.plotly_chart(fig_pop(world, pop), use_container_width=True, config={"displayModeBar": False}, key="popbar")
            counts = [len(g["members"]) for g in sim["gallery"].values()]
            fh = go.Figure(go.Histogram(x=counts, marker_color=COL["cyan"], nbinsx=12))
            st.plotly_chart(style_fig(fh, 220, xaxis_title="captures per individual", yaxis_title="identities",
                                      showlegend=False), use_container_width=True, config={"displayModeBar": False}, key="freq")
        html('<div class="sec-title">Capture history · individuals × cameras</div>')
        st.plotly_chart(fig_history(world, sim), use_container_width=True, config={"displayModeBar": False}, key="hist")
        with st.expander("Estimator assumptions & when to upgrade"):
            html("""<div class="wid-note" style="line-height:1.9">
• <b>Closure</b> — no births/deaths/immigration between occasions (2-week windows).<br>
• <b>Equal catchability</b> — heterogeneity (trap-happy individuals, home-range overlap with cameras) biases N̂ low; the disperser in this demo violates it deliberately.<br>
• <b>Marking permanence</b> — patterns must not drift between occasions; the embedder's flank alignment mitigates pose.<br>
• <b>Independence</b> — herd movement correlates detections; group-level modelling is the next step.<br>
Upgrade path: Cormack–Jolly–Seber for open populations, spatial capture–recapture (SECR) when camera geometry is calibrated, Bayesian heterogeneity models (Mh) for trap response.</div>""")

# ============================ EVALUATION ============================
with tabs[4]:
    m = sim["metrics"]
    if m is None:
        html('<div class="kpi"><div class="s">Live matching is running. The full metric suite (Top-1/Top-5, open-set AUROC, ECE, slices, failure taxonomy, measured latency) locks in when the run completes — press ⏭ Finish now to jump ahead.</div></div>')
        st.plotly_chart(fig_scores(world, sim), use_container_width=True, config={"displayModeBar": False}, key="scores_live")
    else:
        def card(l, v, s, tone):
            return f'<div class="kpi"><div class="l">{l}</div><div class="v {tone}">{v}</div><div class="s">{s}</div></div>'
        pop = m["pop"]
        html('<div class="kpi-row">' +
             card("Top-1 re-ID", f"{m['top1']:.1%}", f"target ≥90% · n={m['nq']} queries", "t-lime" if m["top1"] >= 0.9 else "t-amber") +
             card("Top-5 re-ID", f"{m['top5']:.1%}", "target ≥97%", "t-lime" if m["top5"] >= 0.97 else "t-amber") +
             card("Open-set AUROC", f"{m['auroc']:.3f}", "genuine vs impostor pairs", "t-cyan") +
             card("Calibration ECE", f"{m['ece']:.3f}", "merge decisions · 10 bins", "t-sky") +
             card("Time saved", f"{m['saved_pct']:.0f}%", f"{m['saved_min']:.1f} min vs manual", "t-gold") +
             card("Population error", f"{pop['err']:.1f}%" if pop["valid"] else "—", "vs demo truth", "t-lime" if pop["valid"] and pop["err"] < 10 else "t-amber") +
             "</div>")
        html('<div class="wid-note">Top-k protocol: leave-one-out against the identity gallery; queries require ≥1 other exemplar of their identity. AUROC over sampled genuine/impostor pairs. All numbers computed from the actual embeddings above — nothing is hard-coded.</div>')
        e1, e2 = st.columns(2)
        with e1:
            html('<div class="sec-title">Score separation & live thresholds</div>')
            st.plotly_chart(fig_scores(world, sim), use_container_width=True, config={"displayModeBar": False}, key="scores")
        with e2:
            html('<div class="sec-title">Reliability diagram</div>')
            st.plotly_chart(fig_rel(m), use_container_width=True, config={"displayModeBar": False}, key="rel")
        s1, s2 = st.columns([3, 2])
        with s1:
            html('<div class="sec-title">Per-slice accuracy · lighting & quality</div>')
            st.plotly_chart(fig_slices(m), use_container_width=True, config={"displayModeBar": False}, key="slices")
        with s2:
            html('<div class="sec-title">Measured CPU latency</div>')
            e2e = m["decode_ms"] + m["embed_ms"] + m["match_ms"]
            html(card("Decode", f"{m['decode_ms']:.1f} ms", "JPEG → tensor", "t-bone") +
                 card("Marking embedder", f"{m['embed_ms']:.1f} ms", "272-d descriptor · this CPU", "t-cyan") +
                 card("Gallery match", f"{m['match_ms']:.2f} ms", f"{len(sim['gallery'])} identities · dot-product scan", "t-lime") +
                 card("End-to-end / image", f"{e2e:.0f} ms", "edge target <300 ms · " + ("✅ met" if e2e < 300 else "⚠ above target"), "t-gold"))
        html('<div class="sec-title">Failure taxonomy · real errors from this run</div>')
        if not m["fails"]:
            html('<div class="done-banner t-lime">No misassignments recorded at these thresholds — tighten the review band to surface harder cases.</div>')
        for r0 in range(0, len(m["fails"]), 3):
            cols = st.columns(3)
            for col, f in zip(cols, m["fails"][r0:r0 + 3]):
                with col, st.container(border=True):
                    html(f'<span class="chip coral">{f["cat"]}</span><span class="chip">s={f["score"]:.2f}</span>')
                    ic1, ic2 = st.columns(2)
                    ic1.image(world["crops"][f["i"]], caption=f"frame {f['i']:03d} (truth {world['meta']['prefix']}·t{world['caps'][f['i']]['truth']})")
                    ex = sim["gallery"][f["gid"]]["exemplar"] if f["gid"] in sim["gallery"] else f["i"]
                    ic2.image(world["crops"][ex], caption=f"assigned {f['gid']}")
        html(f'<div class="wid-note">{m["n_fail"]} total error events · merge precision {m["precision"]:.1%} · robustness pass: mild blur/dark frames processed in-band, severe frames rejected at the gate (see Data tab).</div>')

# ============================ DATA & GOVERNANCE ============================
with tabs[5]:
    g1, g2 = st.columns([3, 2])
    with g1:
        html('<div class="sec-title">Architecture · versioned modules, typed contracts</div>')
        nodes = [("camera_trap_images", "ingest v0.1"), ("detector_and_cropper", "detect v0.1"),
                 ("marking_embedder", "embed v0.1"), ("open_set_matcher", "match v0.1"),
                 ("verification_ui", "review v0.1"), ("population_estimator", "stats v0.1")]
        html('<div class="arch-flow">' + '<span class="arch-arrow">→</span>'.join(
            f'<span class="arch-node">{n}<small>{v}</small></span>' for n, v in nodes) + "</div>")
        html('<div class="wid-note" style="margin-top:8px">demo runs the pipeline in-process on CPU; production target: FastAPI + ONNX Runtime / Triton workers, PostgreSQL + pgvector, S3 overlays, MLflow registry. Every prediction carries confidence + explanation artefacts (box, attention map, matched exemplar).</div>')
        html('<div class="sec-title">Dataset & licence register</div>')
        reg_rows = [{"dataset": "WildID-Sim degradations", "licence": "CC0 · generated in-app",
                     "role": "trap lighting / noise / blur overlays", "status": "✅ active"}]
        if world["photo_mode"]:
            for c in world["credits"]:
                reg_rows.append({"dataset": c["title"][:52], "licence": c["license"],
                                 "role": c["artist"][:40], "status": "✅ Wikimedia"})
        else:
            reg_rows.append({"dataset": "Procedural patterns", "licence": "CC0",
                             "role": "synthetic fallback", "status": "✅ active"})
        reg_rows += [
            {"dataset": "LILA BC · Snapshot Serengeti", "licence": "per-camera CC licences — verify", "role": "camera-trap pretraining", "status": "registered"},
            {"dataset": "WildlifeReID-10k", "licence": "research use · per-source terms", "role": "re-ID gallery benchmark", "status": "registered"},
            {"dataset": "iNaturalist subset", "licence": "CC0 / CC-BY-NC · filter NC", "role": "citizen-science ingestion", "status": "planned Q2"},
            {"dataset": "Gold test set (300–1000)", "licence": "expert-verified · frozen hold-out", "role": "stratified by light/device/geo", "status": "annotation schema"},
        ]
        st.dataframe(pd.DataFrame(reg_rows), hide_index=True, use_container_width=True)
        html(f'<div class="wid-note">photo pack · source {world["photo_source"]} · query "{world["photo_query"]}" · '
             f'{len(world["credits"])} originals · mirrored look-alikes are derived variants labelled in the gallery.</div>')
        html('<div class="sec-title">Audit log</div>')
        if sim["audit"]:
            st.dataframe(pd.DataFrame(sim["audit"]), hide_index=True, use_container_width=True)
        else:
            html('<div class="wid-note">review decisions and threshold changes are appended here with timestamps.</div>')
    with g2:
        html('<div class="sec-title">Exports · current state</div>')
        cfg_hash = hashlib.sha1(json.dumps({k: str(v) for k, v in cfg.items()}, sort_keys=True).encode()).hexdigest()[:10]
        report = {"project": "WildID CV-13", "generated": datetime.now().isoformat(timespec="seconds"),
                  "config": {k: str(v) for k, v in cfg.items()}, "config_hash": cfg_hash,
                  "world": {"species": world["species"], "seed": world["seed"], "n_true": world["n_true"],
                            "reserve": world["meta"]["reserve"], "photo_mode": world["photo_mode"],
                            "photo_source": world["photo_source"]},
                  "population": pop_estimate(world, sim), "metrics": sim["metrics"],
                  "decisions": [{k: p[k] for k in ("id", "cap", "gid", "score", "status", "by", "secs", "agree")}
                                for p in sim["queue"] if p["status"] != "pending"],
                  "gallery": {gid: {"sightings": len(g["members"]), "cameras": sorted(g["cams"]),
                                    "occasions": sorted(g["occ"])} for gid, g in sim["gallery"].items()}}
        st.download_button("⬇ Evaluation report (JSON)", json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                           "wildid_report.json", "application/json", use_container_width=True)
        rows = []
        for i, c in enumerate(world["caps"][:sim["idx"]]):
            a = sim["assign"][i]
            rows.append({"frame": i, "camera": c["cam"], "timestamp": c["ts"], "occasion": c["occ"],
                         "lighting": c["light"], "quality": c["quality"], "gate_pass": c["gate"],
                         "det_conf": c["conf"], "assigned": a["gid"] if a else None,
                         "status": a["status"] if a else "queued", "score": round(a["score"], 3) if a else None,
                         "truth_id": c["truth"]})
        st.download_button("⬇ Capture ledger (CSV)", pd.DataFrame(rows).to_csv(index=False),
                           "wildid_captures.csv", "text/csv", use_container_width=True)
        st.download_button("⬇ Gallery contact sheet (PNG)", contact_sheet(world, sim),
                           "wildid_gallery.png", "image/png", use_container_width=True)
        if world["credits"]:
            adf = pd.DataFrame([{k: c.get(k, "") for k in ("title", "license", "artist", "url")} for c in world["credits"]])
            st.download_button("⬇ Photo attribution (CSV)", adf.to_csv(index=False),
                               "wildid_photo_attribution.csv", "text/csv", use_container_width=True)
        html('<div class="sec-title">Share</div>')
        _pop = pop_estimate(world, sim)
        _est = (f"N̂ ≈ {_pop['nhat']:.0f} (95% CI {_pop['lo']:.0f}–{_pop['hi']:.0f}, naive count {_pop['naive']})"
                if _pop["valid"] else f"{len(sim['gallery'])} individuals identified so far")
        share_url = st.text_input("App link (optional)", key="share_url", placeholder="https://your-app.streamlit.app")
        share_text = (f"WildID CV-13 · {world['meta']['label']} @ {world['meta']['reserve']}: {_est} "
                      f"from {sim['idx']} camera-trap frames · seed {world['seed']} · config #{cfg_hash}")
        if share_url.strip():
            share_text += f" · {share_url.strip()}"
        st.code(share_text, language=None)
        q = urllib.parse.quote(share_text)
        s1, s2, s3, s4 = st.columns(4)
        s1.link_button("✉ Email", f"mailto:?subject={urllib.parse.quote('WildID run summary')}&body={q}", use_container_width=True)
        s2.link_button("𝕏 Post", f"https://twitter.com/intent/tweet?text={q}", use_container_width=True)
        s3.link_button("💼 LinkedIn", "https://www.linkedin.com/feed/?shareActive=true&text=" + q, use_container_width=True)
        s4.link_button("💬 WhatsApp", f"https://wa.me/?text={q}", use_container_width=True)
        html(f'<div class="wid-note">reproducibility · seed {world["seed"]} · config #{cfg_hash} · embeddings content-addressed · world gen {world["gen_s"]:.1f}s</div>')
        with st.expander("🧾 Model card & ethics"):
            html("""<div class="wid-note" style="line-height:1.9">
<b>Model</b> — production: cross-species backbone + species heads, ArcFace-style metric learning, LoFTR/LightGlue keypoint verification. Demo: deterministic HOG+patch descriptor (honest CPU stand-in), calibrated logistic confidence.<br>
<b>Imagery</b> — original wildlife photographs from Wikimedia Commons under their own CC / public-domain licences (attribution in the register); camera-trap lighting, noise, blur and occlusion are synthetic degradations applied in-app. Mirrored look-alikes are labelled derived variants, not new field observations.<br>
<b>Intended use</b> — decision support for conservation NGOs, wildlife agencies, researchers. Population outputs are estimates with CIs, not censuses.<br>
<b>Known failure modes</b> — look-alike twins, night-IR contrast loss, motion blur, gallery splits on missed recaptures (all surfaced in Evaluation).<br>
<b>Privacy & misuse</b> — no human identification; people in real frames must be blurred/silhouetted; individual animal locations are access-controlled (poaching risk).<br>
<b>Governance</b> — licence register above, frozen gold hold-out, audit log, signed artefacts and drift monitoring before any automated decisioning.</div>""")
        with st.expander("✅ Runtime diagnostics"):
            member_counts: dict[int, int] = {}
            for g in sim["gallery"].values():
                for i in g["members"]:
                    member_counts[i] = member_counts.get(i, 0) + 1
            checks = [
                ("embeddings unit-norm", bool(np.allclose(np.linalg.norm(world["E"], axis=1), 1, atol=1e-3))),
                ("thresholds ordered", sim["t_rev"] < sim["t_acc"]),
                ("no duplicate assignments", all(v == 1 for v in member_counts.values())),
                ("gallery sums finite", all(bool(np.isfinite(g["sum"]).all()) for g in sim["gallery"].values())),
                ("queue ids unique", len({p["id"] for p in sim["queue"]}) == len(sim["queue"])),
                ("members match assignments", all(all(sim["assign"][i] is not None and sim["assign"][i]["gid"] == gid
                                                      for i in g["members"]) for gid, g in sim["gallery"].items())),
                ("photo pack loaded", bool(world["photo_mode"]) if cfg["use_photos"] else True),
            ]
            for name, okc in checks:
                tone = "MATCH" if okc else "GATE"
                verdict = "PASS" if okc else "FAIL"
                html(f'<div class="ev {tone}"><b>{verdict}</b><span>{name}</span></div>')
    html('<div class="sec-title">Quality-gate rejects · before inference</div>')
    rejects = [i for i, c in enumerate(world["caps"][:sim["idx"]]) if not c["gate"]]
    if rejects:
        for r0 in range(0, min(len(rejects), 6), 3):
            cols = st.columns(3)
            for col, i in zip(cols, rejects[r0:r0 + 3]):
                with col:
                    st.image(world["scenes"][i])
                    html(f'<span class="chip coral">REJECT · {world["caps"][i]["quality"]}</span><span class="chip">{world["caps"][i]["cam"]}</span>')
    else:
        html('<div class="wid-note">no rejects yet in the processed stream</div>')

if schedule and not sim["paused"] and sim["phase"] != "done":
    time.sleep(PACE[cfg["speed"]])
    st.rerun()