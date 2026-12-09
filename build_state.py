"""Whole-Assam 2D layers for the top-view map (index.html): every district package of the 3D/4D twin (assam-3d/sim25d/data/big/<slug>/)
stitched into one Web Mercator image per layer, so the zoomed-out map is one picture instead of 35 downloads.
  data/sat.jpg            Sentinel-2 true colour (each district's 40 m overview, s2/ov.jpg; tex.jpg where missing)
  data/lc.png             land cover: our Sentinel-2 crop model where it exists (lc_model.png), else ESA WorldCover 2021 (lc.png)
  data/flood/<date>.png   radar water + FwDET depth (twin/<date>.u8.gz) for every radar date; a district shows its newest pass up to 12 days
                          old (radar sees the ground only every few days), same rule as the 4D view
  data/index.json         bounds, image size, dates, per date which districts were seen and how old their pass is, district boxes
Districts are clipped by their own mask (mask.bin.gz), so neighbours never overlap. python build_state.py [--sat] [--lc] [--flood]"""
import os, sys, json, math, gzip, datetime as dt
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
BIG = os.path.expanduser("~/assam-3d/sim25d/data/big"); OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(os.path.join(OUT, "flood"), exist_ok=True)
SL = sorted(d for d in os.listdir(BIG) if os.path.exists(os.path.join(BIG, d, "meta.json")))
M = {s: json.load(open(os.path.join(BIG, s, "meta.json"))) for s in SL}
W_, S_, E_, N_ = (min(m["bbox"][0] for m in M.values()) - .02, min(m["bbox"][1] for m in M.values()) - .02,
                  max(m["bbox"][2] for m in M.values()) + .02, max(m["bbox"][3] for m in M.values()) + .02)
my = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))          # Web Mercator y (radians)
WPX = 4096; HPX = round(WPX * (my(N_) - my(S_)) / math.radians(E_ - W_))           # ~165 m per pixel across Assam
lon_of = lambda x: W_ + (x + .5) / WPX * (E_ - W_)
lat_of = lambda y: math.degrees(2 * math.atan(math.exp(my(N_) - (y + .5) / HPX * (my(N_) - my(S_)))) - math.pi / 2)
LATS = np.array([lat_of(y) for y in range(HPX)]); LONS = np.array([lon_of(x) for x in range(WPX)])

def place(s):
    """output pixel block covering district s and, for each pixel, its source cell (row from north, col) in the 30 m district grid + inside mask"""
    m = M[s]; w, so, e, n = m["bbox"]; nx, ny = m["nx"], m["ny"]
    xs = np.where((LONS >= w) & (LONS <= e))[0]; ys = np.where((LATS >= so) & (LATS <= n))[0]
    if not len(xs) or not len(ys): return None
    cc = np.clip(((LONS[xs] - w) / (e - w) * nx).astype(int), 0, nx - 1); rr = np.clip(((n - LATS[ys]) / (n - so) * ny).astype(int), 0, ny - 1)
    mp = os.path.join(BIG, s, "mask.bin.gz"); mk = np.frombuffer(gzip.open(mp).read(), np.uint8).reshape(ny, nx) if os.path.exists(mp) else np.ones((ny, nx), np.uint8)
    inside = mk[np.ix_(rr, cc)] > 0
    return ys, xs, rr, cc, inside

P = {s: place(s) for s in SL}
args = set(sys.argv[1:]) or {"--sat", "--lc", "--flood"}

def paste(canvas, s, src_rgb, frac=1.0):
    """src_rgb: image array (rows north first) covering district s's bbox at any resolution"""
    p = P[s]
    if p is None: return
    ys, xs, rr, cc, inside = p; m = M[s]; h, w = src_rgb.shape[:2]
    r2 = np.clip((rr * h // m["ny"]), 0, h - 1); c2 = np.clip((cc * w // m["nx"]), 0, w - 1)
    blk = src_rgb[np.ix_(r2, c2)]; sub = canvas[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    sub[inside] = blk[inside]

if "--sat" in args:
    sat = np.zeros((HPX, WPX, 3), np.uint8); sat[:] = (22, 21, 19)
    for s in SL:
        f = os.path.join(BIG, s, "s2", "ov.jpg"); t = os.path.join(BIG, s, "tex.jpg")
        im = np.asarray(Image.open(f if os.path.exists(f) else t).convert("RGB")).copy()
        hole = (im < 8).all(-1)                                                    # no Sentinel-2 scene there (e.g. half of Karbi Anglong East): 33 m district mosaic fills it
        if hole.mean() > .05 and os.path.exists(t):                               # a real gap, not dark corners outside the district
            tx = np.asarray(Image.open(t).convert("RGB").resize((im.shape[1], im.shape[0]))).astype(np.float32); ok = ~hole & (tx > 8).all(-1)
            for k in range(3):                                                     # match the older mosaic's colours to the Sentinel-2 scenes on the part both cover
                a_, b_ = tx[..., k][ok], im[..., k][ok].astype(np.float32); tx[..., k] = (tx[..., k] - a_.mean()) / max(1, a_.std()) * b_.std() + b_.mean()
            im[hole] = np.clip(tx, 0, 255).astype(np.uint8)[hole]
            os.makedirs(os.path.join(OUT, "fix"), exist_ok=True); Image.fromarray(im).save(os.path.join(OUT, "fix", f"{s}_ov.jpg"), quality=86)   # zoomed-in view uses this too
        paste(sat, s, im); print("sat", s, int(hole.mean() * 100), "% filled", flush=True)
    Image.fromarray(sat).save(os.path.join(OUT, "sat.jpg"), quality=86, optimize=True, progressive=True)
    al = np.zeros((HPX, WPX), np.uint8)                                             # sat.webp: same picture, see-through outside the districts (surround shows through)
    for s_ in SL:
        p_ = P[s_]
        if p_ is None: continue
        ys, xs, rr, cc, inside = p_; al[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1][inside] = 255
    Image.fromarray(np.dstack([sat, al])).save(os.path.join(OUT, "sat.webp"), quality=86, method=6)

if "--lc" in args:
    lc = np.zeros((HPX, WPX, 4), np.uint8); model = []
    for s in SL:
        f = os.path.join(BIG, s, "lc_model.png"); mdl = os.path.exists(f); f = f if mdl else os.path.join(BIG, s, "lc.png")
        im = np.asarray(Image.open(f).convert("RGBA")).copy(); im[(im[..., :3] == 0).all(-1)] = 0; paste(lc, s, im)
        if mdl: model.append(s)
    Image.fromarray(lc).save(os.path.join(OUT, "lc.png"), optimize=True); print("lc model districts", model, flush=True)

idx = {"bounds": [W_, S_, E_, N_], "size": [WPX, HPX], "districts": {s: {"name": M[s]["name"], "bbox": M[s]["bbox"], "nx": M[s]["nx"], "ny": M[s]["ny"],
       "twin": [t["date"] for t in M[s].get("twin", [])], "lc_model": os.path.exists(os.path.join(BIG, s, "lc_model.png"))} for s in SL}}
if "--flood" in args:
    BANDS = [(.5, (158, 217, 242)), (1, (89, 168, 224)), (2, (41, 107, 191)), (3, (31, 56, 148)), (1e9, (64, 18, 107))]   # same depth key as the 3D view
    LUT = np.zeros((256, 4), np.uint8); LUT[2] = (70, 110, 150, 150)                                                      # 2 = permanent water (river)
    for v in range(3, 256):
        d = (v - 3) * .05; LUT[v] = (*next(c for t, c in BANDS if d < t), 215)
    LUT[3] = (0, 0, 0, 0)                                                                                                  # depth 0: wet edge only, keep clear
    dates = sorted({d for s in SL for d in idx["districts"][s]["twin"]}); D = lambda x: dt.date.fromisoformat(x); cache = {}
    idx["dates"] = dates; idx["seen"] = {}
    for day in dates:
        img = np.zeros((HPX, WPX, 4), np.uint8); seen = {}
        for s in SL:
            ps = [t for t in idx["districts"][s]["twin"] if D(t) <= D(day) and (D(day) - D(t)).days <= 12]
            if not ps: continue
            # per cell: the newest pass that actually SAW it (a pass can clip a district at its swath edge: Barpeta 18 Jun 2022 saw 1%, 16 Jun 99%)
            m = M[s]; comp = np.zeros((m["ny"], m["nx"]), np.uint8)
            for t in ps:
                if (s, t) not in cache: cache[(s, t)] = np.frombuffer(gzip.open(os.path.join(BIG, s, "twin", f"{t}.u8.gz")).read(), np.uint8).reshape(m["ny"], m["nx"])
                a = cache[(s, t)]; comp[a > 0] = a[a > 0]
            cache = {k: v for k, v in cache.items() if k[0] != s or k[1] in ps}
            paste(img, s, LUT[comp]); seen[s] = (D(day) - D(ps[-1])).days
        Image.fromarray(img).save(os.path.join(OUT, "flood", f"{day}.png"), optimize=True); idx["seen"][day] = seen
        print("flood", day, len(seen), "districts", flush=True)
idx["fix"] = sorted(f[:-7] for f in os.listdir(os.path.join(OUT, "fix"))) if os.path.isdir(os.path.join(OUT, "fix")) else []
old = json.load(open(os.path.join(OUT, "index.json"))) if os.path.exists(os.path.join(OUT, "index.json")) else {}
for k in ("dates", "seen"):
    if k not in idx and k in old: idx[k] = old[k]
json.dump(idx, open(os.path.join(OUT, "index.json"), "w"), separators=(",", ":"))
print("size", WPX, HPX, "bounds", [round(v, 3) for v in idx["bounds"]])
