#!/usr/bin/env python3
"""
visual_metrics.py - frame-by-frame visual style measurement for animated explainer video.

Vendored from github.com/LeftSoft/claude-kurzgesagt-style (MIT, see tools/LICENSE-visual_metrics);
adapted to measure vertical (9:16) video at the same pixel budget. Same code runs on reference videos and on our own render,
so the numbers are directly comparable.

Subcommands
-----------
  measure   VIDEO --start S --duration D [--auto-start] [--label NAME] --out FILE.json
            (several --segment start:dur:label pairs may be given instead of --start/--duration)
  reference FILE1.json FILE2.json ... --out visual_reference.json
            per-metric median and min-max band over videos
  compare   OURS.json --reference visual_reference.json
            prints which metrics fall inside / outside the target band
  sheet     VIDEO --times t1,t2,... --out sheet.jpg  (contact sheet with timestamps)

Two decoding passes per segment (ffmpeg -> raw pipe):
  pass A  native fps, 480x270 (270x480 for vertical video)  -> cuts, holds, camera motion, transitions
  pass B  12 fps,     960x540 (540x960 for vertical video)  -> color, surface, composition, text
All sizes are relative (shares, %/s, screen-widths/s) so resolution and fps of
our own render do not matter as long as it is >= 960x540.

Requires: numpy, scipy, opencv-python, scikit-learn, Pillow; ffmpeg/ffprobe on PATH.
"""
import argparse
import json
import math
import subprocess
import sys

import cv2
import numpy as np

A_W, A_H = 480, 270
B_W, B_H = 960, 540
B_FPS = 12.0


def set_orientation(width, height):
    """Swap the analysis frame sizes for vertical video so both passes keep the source aspect."""
    global A_W, A_H, B_W, B_H
    (A_W, A_H), (B_W, B_H) = ((270, 480), (540, 960)) if height > width else ((480, 270), (960, 540))


# --------------------------------------------------------------------------- io
def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate,width,height:format=duration", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    num, den = j["streams"][0]["r_frame_rate"].split("/")
    return {"fps": float(num) / float(den), "duration": float(j["format"]["duration"]),
            "width": j["streams"][0]["width"], "height": j["streams"][0]["height"]}


def frames(path, start, dur, w, h, fps=None):
    vf = f"scale={w}:{h}:flags=area"
    if fps:
        vf = f"fps={fps}," + vf
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", path, "-t", f"{dur:.3f}",
           "-vf", vf, "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 3 * 4)
    n = w * h * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def find_content_start(path, max_scan=60.0):
    """First time (s) where the picture is no longer (near) black for >= 1 s."""
    run, t0 = 0, None
    for i, f in enumerate(frames(path, 0, max_scan, 160, 90, fps=4)):
        bright = f.mean() > 12 and f.std() > 4
        if bright:
            if run == 0:
                t0 = i / 4.0
            run += 1
            if run >= 4:
                return t0
        else:
            run = 0
    return 0.0


# --------------------------------------------------------------------- helpers
def q(a, p):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, p)) if a.size else float("nan")


def med(a):
    return q(a, 50)


def mean(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def rgb2lab(rgb):
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    return lab  # L 0..100, a,b ~ -127..127


def lab2hex(lab):
    px = cv2.cvtColor(np.array([[lab]], np.float32), cv2.COLOR_Lab2RGB)[0, 0]
    px = np.clip(px * 255 + 0.5, 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(px)


HUE_BINS = [("red", 345, 15), ("orange", 15, 45), ("yellow", 45, 70), ("green", 70, 150),
            ("teal", 150, 195), ("blue", 195, 250), ("purple", 250, 290), ("magenta", 290, 345)]


def hue_in(h, lo, hi):
    return (h >= lo) | (h < hi) if lo > hi else (h >= lo) & (h < hi)


# ---------------------------------------------------------------- pass A: motion
def pass_motion(path, start, dur, fps):
    gray_prev = None
    small_prev = None
    hist_prev = None
    diff, cutscore_h, cutscore_s = [], [], []
    mot = []  # (log_scale, pan_x, pan_y, inlier_ratio, n_feat) per frame pair
    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    cx, cy = A_W / 2.0, A_H / 2.0
    thumbs = []
    lum = []
    for i, f in enumerate(frames(path, start, dur, A_W, A_H)):
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        lum.append(float(g.mean()))
        small = cv2.resize(cv2.GaussianBlur(g, (5, 5), 0), (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
        hsv = cv2.cvtColor(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        if i % int(round(fps)) == 0:
            thumbs.append(small.copy())
        if gray_prev is None:
            gray_prev, small_prev, hist_prev = g, small, hist
            continue
        d = float(np.abs(g.astype(np.int16) - gray_prev.astype(np.int16)).mean())
        diff.append(d)
        cutscore_h.append(float(cv2.compareHist(hist_prev, hist, cv2.HISTCMP_BHATTACHARYYA)))
        a, b = small_prev - small_prev.mean(), small - small.mean()
        ncc = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
        cutscore_s.append(1.0 - ncc)
        # global motion (similarity transform) via sparse LK + RANSAC
        res = (0.0, 0.0, 0.0, float("nan"), 0)
        if d > 0.05:
            pts = cv2.goodFeaturesToTrack(gray_prev, maxCorners=400, qualityLevel=0.005, minDistance=7, blockSize=7)
            if pts is not None and len(pts) >= 12:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(gray_prev, g, pts, None, **lk)
                ok = st.ravel() == 1
                if ok.sum() >= 12:
                    M, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC,
                                                         ransacReprojThreshold=1.0, maxIters=500)
                    if M is not None:
                        s = math.hypot(M[0, 0], M[1, 0])
                        px = M[0, 0] * cx + M[0, 1] * cy + M[0, 2] - cx
                        py = M[1, 0] * cx + M[1, 1] * cy + M[1, 2] - cy
                        res = (math.log(max(s, 1e-3)), px, py, float(inl.mean()), int(ok.sum()))
            else:
                res = (0.0, 0.0, 0.0, float("nan"), 0 if pts is None else len(pts))
        mot.append(res)
        gray_prev, small_prev, hist_prev = g, small, hist
    return dict(diff=np.array(diff), h=np.array(cutscore_h), s=np.array(cutscore_s), lum=np.array(lum),
                mot=np.array(mot, float).reshape(-1, 5), thumbs=thumbs)


def detect_cuts(h, s, fps):
    """Hard cuts: a single-frame spike in (palette + structure) change far above its neighbours."""
    c = 0.5 * h + 0.5 * np.clip(s, 0, 1)
    n = len(c)
    cuts = []
    w = 4
    for i in range(n):
        if c[i] < 0.22:
            continue
        nb = np.concatenate([c[max(0, i - w):i], c[i + 1:i + 1 + w]])
        ref = nb.max() if nb.size else 0
        if c[i] > 2.5 * ref + 0.03 and c[i] == c[max(0, i - w):i + w + 1].max():
            if not cuts or i - cuts[-1] > fps * 0.15:
                cuts.append(i)
    return cuts, c


def analyse_motion(A, fps, dur):
    diff, mot = A["diff"], A["mot"]
    n = len(diff)
    cuts, c = detect_cuts(A["h"], A["s"], fps)
    cutset = set(cuts)
    # shots
    bounds = [0] + [k + 1 for k in cuts] + [n + 1]
    shot_len = np.diff(bounds) / fps
    # holds: near-identical consecutive frames (codec noise ~0.2 grey levels at this size)
    hold = diff < 0.35
    # longer "still" spans: frame vs frame 0.25 s later almost identical
    lag = int(round(fps * 0.25))
    # camera motion per frame (exclude cut frames)
    ls, px, py, inl, nf = mot.T
    valid = np.isfinite(inl) & (inl > 0.5) & (nf >= 12)
    for k in cuts:
        valid[max(0, k - 1):k + 2] = False
    ls = np.where(valid, ls, 0.0)
    px = np.where(valid, px, 0.0)
    py = np.where(valid, py, 0.0)
    # smooth over 0.2 s to suppress tracking jitter
    k = max(3, int(round(fps * 0.2)) | 1)
    ker = np.ones(k) / k
    ls_s = np.convolve(ls, ker, "same") * fps            # log-scale per second
    pan_s = np.hypot(np.convolve(px, ker, "same"), np.convolve(py, ker, "same")) * fps / A_W  # widths per s
    zoom_equiv = np.abs(ls_s) * 0.5  # displacement at frame edge, in widths/s (half-width lever)
    ZOOM_T, PAN_T = 0.02, 0.02       # 2 %/s zoom, 2 % of width per second
    is_zoom = (np.abs(ls_s) > ZOOM_T) & (zoom_equiv >= pan_s * 0.5)
    is_pan = (pan_s > PAN_T) & ~is_zoom
    is_static = ~is_zoom & ~is_pan
    # zoom runs -> speed & easing profile
    runs = []
    i = 0
    while i < n:
        if is_zoom[i]:
            j = i
            while j < n and is_zoom[j] and np.sign(ls_s[j]) == np.sign(ls_s[i]):
                j += 1
            if (j - i) / fps >= 1.0:
                sp = np.abs(ls_s[i:j])
                runs.append(dict(t=i / fps, dur=(j - i) / fps, mean_pct_s=float(sp.mean() * 100),
                                 peak_pct_s=float(sp.max() * 100), peak_over_mean=float(sp.max() / sp.mean()),
                                 total_scale=float(math.exp(abs(ls[i:j].sum()))),
                                 direction="in" if ls_s[i] > 0 else "out"))
            i = max(j, i + 1)
        else:
            i += 1
    # transitions: classify each cut
    trans = []
    W = int(round(fps * 0.15))
    for kc in cuts:
        bef = slice(max(0, kc - W - 2), max(0, kc - 2))
        aft = slice(kc + 2, min(n, kc + W + 2))
        mb = max(np.abs(ls_s[bef]).mean() if ls_s[bef].size else 0, pan_s[bef].mean() if pan_s[bef].size else 0)
        ma = max(np.abs(ls_s[aft]).mean() if ls_s[aft].size else 0, pan_s[aft].mean() if pan_s[aft].size else 0)
        moving = mb > 0.02 and ma > 0.02
        colour_match = A["h"][kc] < 0.30  # palette similar across the cut, structure changed
        kind = "continuous_move" if moving else ("colour_match" if colour_match else "hard")
        trans.append(dict(t=round(kc / fps, 2), kind=kind, score=round(float(c[kc]), 3)))
    # scene changes without a hard cut (zoom-through, morph, dissolve):
    thumbs = A["thumbs"]
    cut_secs = set(int(kc / fps) for kc in cuts)
    soft = 0
    soft_t = []
    for sidx in range(1, len(thumbs)):
        if thumbs[sidx - 1].std() < 3 or thumbs[sidx].std() < 3:
            continue
        a, b = thumbs[sidx - 1] - thumbs[sidx - 1].mean(), thumbs[sidx] - thumbs[sidx].mean()
        ncc = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
        if ncc < 0.3 and (sidx - 1) not in cut_secs and sidx not in cut_secs:
            soft += 1
            soft_t.append(sidx)
    # dips to (near) black: runs of frames with mean grey < 4
    lum = A["lum"]
    dark = lum < 4
    dips = int(((dark[1:].astype(int) - dark[:-1].astype(int)) == 1).sum() + (1 if dark[0] else 0))
    n_cuts = len(cuts)
    kinds = [t["kind"] for t in trans]
    zoom_pcts = np.abs(ls_s[is_zoom]) * 100
    m = {
        "cuts_per_min": n_cuts / (dur / 60.0),
        "avg_shot_len_s": float(shot_len.mean()),
        "median_shot_len_s": float(np.median(shot_len)),
        "hold_frame_share": float(hold.mean()),
        "still_share_0p25s": None,  # filled below
        "mean_frame_diff": float(diff[[i for i in range(n) if i not in cutset]].mean()),
        "camera_static_share": float(is_static.mean()),
        "camera_pan_share": float(is_pan.mean()),
        "camera_zoom_share": float(is_zoom.mean()),
        "zoom_in_share_of_zoom": float((ls_s[is_zoom] > 0).mean()) if is_zoom.any() else float("nan"),
        "zoom_speed_median_pct_s": med(zoom_pcts),
        "zoom_speed_p90_pct_s": q(zoom_pcts, 90),
        "pan_speed_median_w_s": med(pan_s[is_pan]),
        "zoom_ease_peak_over_mean": med([r["peak_over_mean"] for r in runs]),
        "trans_continuous_move_share": kinds.count("continuous_move") / n_cuts if n_cuts else float("nan"),
        "trans_colour_match_share": kinds.count("colour_match") / n_cuts if n_cuts else float("nan"),
        "trans_hard_share": kinds.count("hard") / n_cuts if n_cuts else float("nan"),
        "soft_scene_changes_per_min": soft / (dur / 60.0),
        "tracking_valid_share": float(valid.mean()),
        "dips_to_black_per_min": dips / (dur / 60.0),
    }
    if n > lag:
        # use precomputed consecutive diffs: span diff approximated by sum of |diff| over lag (upper bound)
        span = np.convolve(diff, np.ones(lag), "valid")
        m["still_share_0p25s"] = float((span < 0.35 * lag * 0.9).mean())
    detail = dict(cut_times=[round(k / fps, 2) for k in cuts], transitions=trans, zoom_runs=runs,
                  soft_scene_change_secs=soft_t,
                  camera_timeline_4hz=[("Z" if is_zoom[i] else "P" if is_pan[i] else "-")
                                       for i in range(0, n, max(1, int(fps / 4)))])
    per_sec = dict(zoom=np.abs(ls_s), pan=pan_s)
    return m, detail, cuts, per_sec


# ------------------------------------------------------------ pass B: per frame
MSER = cv2.MSER_create(5, 25, 4000)


def text_lines(gray):
    """Heuristic: >=4 MSER blobs of similar height aligned on a baseline with letter-like gaps."""
    regions, boxes = MSER.detectRegions(gray)
    cand = []
    for (x, y, w, h), r in zip(boxes, regions):
        if 9 <= h <= 70 and 0.12 <= w / h <= 1.3 and w >= 2:
            fill = len(r) / float(w * h)
            if 0.15 <= fill <= 0.95:
                cand.append((x, y, w, h))
    if len(cand) < 4:
        return 0
    cand = np.array(sorted(set(cand)), float)
    # dedupe nested boxes
    keep = []
    for b in cand:
        if all(not (abs(b[0] - k[0]) < 3 and abs(b[1] - k[1]) < 3) for k in keep):
            keep.append(b)
    cand = np.array(keep)
    used = np.zeros(len(cand), bool)
    lines = 0
    order = np.argsort(cand[:, 0])
    cand = cand[order]
    for i in range(len(cand)):
        if used[i]:
            continue
        chain = [i]
        last = i
        for j in range(i + 1, len(cand)):
            if used[j]:
                continue
            x0, y0, w0, h0 = cand[last]
            x1, y1, w1, h1 = cand[j]
            gap = x1 - (x0 + w0)
            if gap > 1.0 * h0:
                if x1 - (x0 + w0) > 3 * h0:
                    break
                continue
            if -0.3 * h0 <= gap and 0.75 < h1 / h0 < 1.33 and abs((y1 + h1) - (y0 + h0)) < 0.2 * h0:
                chain.append(j)
                last = j
        if len(chain) >= 4:
            hs = cand[chain, 3]
            if hs.std() / hs.mean() < 0.15:
                lines += 1
                used[chain] = True
    return lines


def frame_metrics(rgb, keep_pixels=False, debug=None):
    lab = rgb2lab(rgb)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    hsv = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    N = L.size
    out = {}
    # ---------------- colour
    chrom = (S > 0.25) & (V > 0.2)
    out["chromatic_share"] = chrom.mean()
    hc = H[chrom]
    for name, lo, hi in HUE_BINS:
        out["hue_" + name] = hue_in(hc, lo, hi).mean() if hc.size > 500 else np.nan
    out["sat_mean"] = S.mean()
    out["val_mean"] = V.mean()
    out["L_mean"] = L.mean()
    out["dark_pixel_share"] = (L < 25).mean()
    m = int(0.06 * min(L.shape))
    border = np.concatenate([L[:m].ravel(), L[-m:].ravel(), L[:, :m].ravel(), L[:, -m:].ravel()])
    out["dark_bg"] = float(np.median(border) < 30)
    out["contrast_L_std"] = L.std()
    out["contrast_L_p95_p5"] = np.percentile(L, 95) - np.percentile(L, 5)
    if hc.size > 0.05 * N:
        hh, _ = np.histogram(hc, bins=12, range=(0, 360))
        out["distinct_hues"] = int((hh / hc.size >= 0.03).sum())
    else:
        out["distinct_hues"] = int(hc.size > 500)
    rg = rgb[..., 0].astype(float) - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0].astype(float) + rgb[..., 1]) - rgb[..., 2]
    out["colorfulness"] = math.hypot(rg.std(), yb.std()) + 0.3 * math.hypot(rg.mean(), yb.mean())
    qc = (rgb[..., 0] >> 4).astype(np.int32) * 256 + (rgb[..., 1] >> 4) * 16 + (rgb[..., 2] >> 4)
    cnt = np.sort(np.bincount(qc.ravel(), minlength=4096))[::-1]
    out["colors_for_90pct"] = int(np.searchsorted(np.cumsum(cnt) / N, 0.90) + 1)
    # ---------------- edges / detail
    L8 = np.clip(L * 2.55, 0, 255).astype(np.uint8)
    Lb = cv2.GaussianBlur(L8, (3, 3), 0)
    edges = cv2.Canny(Lb, 30, 80)
    # colour edges too (shapes separated only by hue at equal lightness)
    ab = np.clip(A + 128, 0, 255).astype(np.uint8)
    bb = np.clip(B + 128, 0, 255).astype(np.uint8)
    edges |= cv2.Canny(cv2.GaussianBlur(ab, (3, 3), 0), 20, 50)
    edges |= cv2.Canny(cv2.GaussianBlur(bb, (3, 3), 0), 20, 50)
    E = edges > 0
    out["edge_density"] = E.mean()
    # ---------------- outlines: thin dark lines along shape borders (black-hat)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bh = cv2.morphologyEx(L8, cv2.MORPH_BLACKHAT, k5)
    th = cv2.morphologyEx(L8, cv2.MORPH_TOPHAT, k5)
    dark_line = bh > 40
    light_line = th > 40
    Ed = cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0
    ne = max(E.sum(), 1)
    out["outline_dark_share"] = (dark_line & E).sum() / ne
    out["outline_light_share"] = (light_line & E).sum() / ne
    # edge crispness: transition width. Compare gradient at edge pixels on sharp vs blurred image
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) / 8
    gm = np.hypot(gx, gy)
    out["soft_ramp_pixel_share"] = ((gm > 0.25) & (gm < 2.0) & ~Ed).mean()
    out["sharp_edge_pixel_share"] = (gm > 8).mean()
    # ---------------- regions: flat vs gradient vs textured
    n_lab, lbl, stats, _ = cv2.connectedComponentsWithStats((~Ed).astype(np.uint8), connectivity=4)
    hp = L - cv2.GaussianBlur(L, (0, 0), 2.0)
    area_min = 0.002 * N
    tot = {"flat": 0, "gradient": 0, "textured": 0}
    cnt_cls = {"flat": 0, "gradient": 0, "textured": 0}
    grad_amp, grad_lin = [], []
    big = np.where(stats[1:, cv2.CC_STAT_AREA] >= area_min)[0] + 1
    n_shapes = int((stats[1:, cv2.CC_STAT_AREA] >= 0.0005 * N).sum())
    ys_all, xs_all = None, None
    lbl_er = cv2.erode((lbl > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    for r in big[np.argsort(-stats[big, cv2.CC_STAT_AREA])][:40]:
        x, y, w, h, a = stats[r]
        sub = (lbl[y:y + h, x:x + w] == r) & (lbl_er[y:y + h, x:x + w] > 0)
        if sub.sum() < 0.5 * area_min:
            continue
        yy, xx = np.nonzero(sub)
        Ls, As, Bs = L[y:y + h, x:x + w][sub], A[y:y + h, x:x + w][sub], B[y:y + h, x:x + w][sub]
        noise = hp[y:y + h, x:x + w][sub].std()
        # low-frequency colour range: medians of 16x16 blocks lying (>=85%) inside the region,
        # so small embedded objects / anti-aliasing cannot fake a gradient
        bsz = 16
        hb_, wb_ = h // bsz, w // bsz
        rng = None
        if hb_ * wb_ >= 4:
            subc = sub[:hb_ * bsz, :wb_ * bsz]
            frac = subc.reshape(hb_, bsz, wb_, bsz).mean((1, 3))
            ok = frac >= 0.85
            if ok.sum() >= 4:
                meds = []
                for ch in (L, A, B):
                    c = ch[y:y + hb_ * bsz, x:x + wb_ * bsz].reshape(hb_, bsz, wb_, bsz)
                    c = np.median(c.transpose(0, 2, 1, 3).reshape(hb_, wb_, -1), axis=2)[ok]
                    meds.append(np.percentile(c, 95) - np.percentile(c, 5))
                rng = math.sqrt(sum(m_ * m_ for m_ in meds))
        if rng is None:
            rng = math.sqrt((np.percentile(Ls, 90) - np.percentile(Ls, 10)) ** 2 +
                            (np.percentile(As, 90) - np.percentile(As, 10)) ** 2 +
                            (np.percentile(Bs, 90) - np.percentile(Bs, 10)) ** 2)
        if noise >= 1.2:
            cls = "textured"
        elif rng < 3.0:
            cls = "flat"
        else:
            cls = "gradient"
            sel = np.random.default_rng(0).choice(len(yy), min(3000, len(yy)), replace=False)
            X = np.c_[xx[sel], yy[sel], np.ones(len(sel))]
            coef, *_ = np.linalg.lstsq(X, Ls[sel], rcond=None)
            pred = X @ coef
            r2 = 1 - ((Ls[sel] - pred) ** 2).sum() / (((Ls[sel] - Ls[sel].mean()) ** 2).sum() + 1e-9)
            grad_amp.append(rng)
            grad_lin.append(r2 > 0.8)
        tot[cls] += a
        cnt_cls[cls] += 1
        if debug is not None:
            debug.setdefault("regions", []).append((r, cls, rng, noise))
    if debug is not None:
        debug["lbl"] = lbl
        debug["dark_line"] = dark_line & E
    sm = sum(tot.values())
    for kk in tot:
        out["region_" + kk + "_share"] = tot[kk] / sm if sm else np.nan
    out["flat_looking_that_are_gradient"] = tot["gradient"] / (tot["gradient"] + tot["flat"]) if (tot["gradient"] + tot["flat"]) else np.nan
    out["gradient_region_count_share"] = cnt_cls["gradient"] / (cnt_cls["gradient"] + cnt_cls["flat"]) if (cnt_cls["gradient"] + cnt_cls["flat"]) else np.nan
    out["_grad_amp"] = grad_amp
    out["_grad_lin"] = grad_lin
    out["shape_count"] = n_shapes
    # ---------------- noise / texture (Immerkaer) on non-edge pixels
    Mk = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = np.abs(cv2.filter2D(L, -1, Mk))
    ne_mask = ~cv2.dilate(edges, np.ones((5, 5), np.uint8)).astype(bool)
    out["noise_sigma_L"] = math.sqrt(math.pi / 2) * conv[ne_mask].mean() / 6 if ne_mask.any() else np.nan
    # ---------------- glow: bright objects with soft radial falloff
    bright = ((L > 70) & (L > np.percentile(L, 97) - 5)).astype(np.uint8)
    nb, bl, bst, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    glow_n, bright_n, glow_r = 0, 0, []
    if nb > 1:
        dist, dlab = cv2.distanceTransformWithLabels(1 - bright, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
        # map distance labels to component ids
        comp_of_dlab = {}
        ys, xs = np.nonzero(bright)
        comp_of_dlab = dict(zip(dlab[ys, xs].tolist(), bl[ys, xs].tolist()))
        ring_edges = [1, 3, 6, 10, 15, 22, 32]
        cand = [c for c in range(1, nb) if 12 <= bst[c, cv2.CC_STAT_AREA] <= 0.02 * N]
        cand = sorted(cand, key=lambda c: -bst[c, cv2.CC_STAT_AREA])[:15]
        if cand:
            compmap = np.zeros(int(dlab.max()) + 1, np.int32)
            for dl, cc in comp_of_dlab.items():
                compmap[dl] = cc
            owner = compmap[dlab]
            hpabs = np.abs(hp)
            for c in cand:
                bright_n += 1
                x, y, w, h, a = bst[c]
                pad = 36
                x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(L.shape[1], x + w + pad), min(L.shape[0], y + h + pad)
                own = owner[y0:y1, x0:x1] == c
                dd = dist[y0:y1, x0:x1]
                Lw = L[y0:y1, x0:x1]
                prof, rough = [], []
                for r0, r1 in zip(ring_edges[:-1], ring_edges[1:]):
                    msk = own & (dd >= r0) & (dd < r1)
                    if msk.sum() < 8:
                        prof = None
                        break
                    prof.append(float(np.median(Lw[msk])))
                    rough.append(float(hpabs[y0:y1, x0:x1][msk].mean()))
                if not prof:
                    continue
                prof = np.array(prof)
                drop = prof[0] - prof[-1]
                steps = -np.diff(prof)
                if (drop > 6 and steps.min() > -2.5 and steps.max() < 0.75 * drop
                        and (prof[2] - prof[-1]) > 0.25 * drop and np.mean(rough) < 3.5):
                    glow_n += 1
                    if debug is not None:
                        debug.setdefault("glow", []).append((x, y, w, h))
                    half = prof[-1] + drop / 2
                    idx = int(np.argmax(prof < half))
                    glow_r.append(ring_edges[idx + 1] / B_W)
    out["glow_objects"] = glow_n
    out["bright_objects"] = bright_n
    out["_glow_r"] = glow_r
    # ---------------- composition
    bs = 24
    hb, wb = L.shape[0] // bs, L.shape[1] // bs
    blk = E[:hb * bs, :wb * bs].reshape(hb, bs, wb, bs).mean((1, 3))
    out["negative_space_share"] = (blk < 0.002).mean()
    # background = largest edge-free region touching the border
    if n_lab > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        bg = 1 + int(np.argmax(areas))
        bgmask = lbl == bg
        fg = (~bgmask).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nf, _, fst, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        out["object_count"] = int((fst[1:, cv2.CC_STAT_AREA] >= 0.001 * N).sum())
        out["background_share"] = bgmask.mean()
    else:
        out["object_count"] = 0
        out["background_share"] = 1.0
    wmap = cv2.GaussianBlur(E.astype(np.float32), (0, 0), 15)
    tw = wmap.sum()
    if tw > 0:
        yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]]
        cxn = float((wmap * xx).sum() / tw / L.shape[1])
        cyn = float((wmap * yy).sum() / tw / L.shape[0])
    else:
        cxn = cyn = np.nan
    out["subject_x"] = cxn
    out["subject_y"] = cyn
    flat = np.sort(blk.ravel())[::-1]
    out["detail_top20_share"] = flat[:max(1, len(flat) // 5)].sum() / max(flat.sum(), 1e-9)
    # ---------------- text
    out["text_lines"] = text_lines(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if keep_pixels:
        idx = np.random.default_rng(1).choice(N, 4000, replace=False)
        out["_px"] = lab.reshape(-1, 3)[idx]
    return out


def kmeans_palette(px, k):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(px)
    share = np.bincount(km.labels_, minlength=k) / len(px)
    order = np.argsort(-share)
    return [dict(hex=lab2hex(km.cluster_centers_[i]), share=round(float(share[i]), 3),
                 L=round(float(km.cluster_centers_[i][0]), 1)) for i in order]


def pass_heavy(path, start, dur, shot_bounds_s):
    rows, pxs, times = [], [], []
    for i, f in enumerate(frames(path, start, dur, B_W, B_H, fps=B_FPS)):
        r = frame_metrics(f, keep_pixels=True)
        pxs.append(r.pop("_px"))
        rows.append(r)
        times.append(i / B_FPS)
    times = np.array(times)
    # per-shot palettes
    palettes = []
    edges = list(shot_bounds_s) + [dur + 1]
    for a, b in zip(edges[:-1], edges[1:]):
        idx = np.where((times >= a) & (times < b))[0]
        if len(idx) == 0:
            continue
        P = np.concatenate([pxs[j] for j in idx[:: max(1, len(idx) // 8)]])
        k = 6 if len(P) >= 600 else 3
        palettes.append(dict(start=round(a, 2), end=round(min(b, dur), 2), palette=kmeans_palette(P, k)))
    allpx = np.concatenate(pxs[:: max(1, len(pxs) // 60)])
    seg_pal = kmeans_palette(allpx, 8)
    return rows, times, palettes, seg_pal


def summarise_heavy(rows):
    m = {}
    keys = [k for k in rows[0] if not k.startswith("_")]
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        m[k] = v
    s = {}
    for k in ["hue_red", "hue_orange", "hue_yellow", "hue_green", "hue_teal", "hue_blue", "hue_purple", "hue_magenta"]:
        s[k + "_share"] = mean(m[k])
    s["chromatic_pixel_share"] = mean(m["chromatic_share"])
    s["saturation_mean"] = mean(m["sat_mean"])
    s["saturation_frame_p10"] = q(m["sat_mean"], 10)
    s["saturation_frame_p90"] = q(m["sat_mean"], 90)
    s["value_mean"] = mean(m["val_mean"])
    s["lightness_mean_L"] = mean(m["L_mean"])
    s["dark_pixel_share"] = mean(m["dark_pixel_share"])
    s["dark_background_frame_share"] = mean(m["dark_bg"])
    s["contrast_L_std"] = med(m["contrast_L_std"])
    s["contrast_L_p95_p5"] = med(m["contrast_L_p95_p5"])
    s["distinct_hues_per_frame"] = med(m["distinct_hues"])
    s["colorfulness"] = med(m["colorfulness"])
    s["colors_for_90pct_pixels"] = med(m["colors_for_90pct"])
    s["edge_density"] = med(m["edge_density"])
    s["outline_dark_share_of_edges"] = med(m["outline_dark_share"])
    s["outline_light_share_of_edges"] = med(m["outline_light_share"])
    s["soft_ramp_pixel_share"] = med(m["soft_ramp_pixel_share"])
    s["sharp_edge_pixel_share"] = med(m["sharp_edge_pixel_share"])
    s["region_flat_share"] = mean(m["region_flat_share"])
    s["region_gradient_share"] = mean(m["region_gradient_share"])
    s["region_textured_share"] = mean(m["region_textured_share"])
    s["flat_looking_regions_that_are_gradients"] = mean(m["flat_looking_that_are_gradient"])
    s["gradient_share_of_untextured_shapes_by_count"] = mean(m["gradient_region_count_share"])
    amps = sum((r["_grad_amp"] for r in rows), [])
    lins = sum((r["_grad_lin"] for r in rows), [])
    s["gradient_amplitude_deltaE_median"] = med(amps)
    s["gradient_linear_share"] = float(np.mean(lins)) if lins else float("nan")
    s["noise_sigma_L"] = med(m["noise_sigma_L"])
    s["glow_frame_share"] = mean(m["glow_objects"] > 0)
    s["glow_objects_per_frame"] = mean(m["glow_objects"])
    gb = m["bright_objects"].sum()
    s["glow_share_of_bright_objects"] = float(m["glow_objects"].sum() / gb) if gb else float("nan")
    gr = sum((r["_glow_r"] for r in rows), [])
    s["glow_halfradius_w"] = med(gr)
    s["shape_count_per_frame"] = med(m["shape_count"])
    s["object_count_per_frame"] = med(m["object_count"])
    s["negative_space_share"] = med(m["negative_space_share"])
    s["background_region_share"] = med(m["background_share"])
    s["subject_x_median"] = med(m["subject_x"])
    s["subject_y_median"] = med(m["subject_y"])
    s["subject_center_third_share"] = mean(np.abs(m["subject_x"] - 0.5) < 1 / 6)
    s["detail_top20_block_share"] = med(m["detail_top20_share"])
    s["text_frame_share"] = mean(m["text_lines"] > 0)
    return s, m


# ------------------------------------------------------------------ highlights
def highlights(times, m, per_sec, fps, offset):
    """Candidate 2-3 s clips: windows with top glow, colourfulness, zoom speed."""
    out = {}

    def best(series, t, label, n=3):
        series = np.nan_to_num(np.asarray(series, float))
        # 2.5 s window mean
        w = min(len(series), max(1, int(2.5 / (t[1] - t[0])))) if len(t) > 1 else 1
        sm = np.convolve(series, np.ones(w) / w, "valid")
        picks = []
        if not len(sm):
            out[label] = []
            return
        for i in np.argsort(-sm):
            ts = t[i]
            if all(abs(ts - p) > 6 for p in picks):
                picks.append(ts)
            if len(picks) >= n:
                break
        out[label] = [round(float(p + offset), 1) for p in picks]
    best(m["glow_objects"], times, "glow")
    best(m["colorfulness"], times, "colourful")
    tz = np.arange(len(per_sec["zoom"])) / fps
    best(per_sec["zoom"], tz, "fast_zoom")
    return out


# -------------------------------------------------------------------- measure
def measure_segment(path, start, dur, label):
    info = probe(path)
    set_orientation(info["width"], info["height"])
    fps = info["fps"]
    dur = min(dur, info["duration"] - start)
    print(f"[{label}] pass A {start:.1f}+{dur:.1f}s @ {fps:.0f} fps", file=sys.stderr)
    A = pass_motion(path, start, dur, fps)
    mm, mdetail, cuts, per_sec = analyse_motion(A, fps, dur)
    bounds = [0.0] + [(k + 1) / fps for k in cuts]
    print(f"[{label}] pass B", file=sys.stderr)
    rows, times, palettes, seg_pal = pass_heavy(path, start, dur, bounds)
    hm, series = summarise_heavy(rows)
    # palette size: k-means(8) clusters with >= 5% share
    hm["palette_colors_ge5pct"] = int(sum(p["share"] >= 0.05 for p in seg_pal))
    metrics = {**mm, **hm}
    metrics = {k: (round(float(v), 4) if v is not None and np.isfinite(v) else None) for k, v in metrics.items()}
    return dict(label=label, start=round(start, 2), duration=round(dur, 2), fps=fps,
                metrics=metrics, segment_palette=seg_pal, shot_palettes=palettes,
                motion_detail=mdetail,
                highlights=highlights(times, series, per_sec, fps, start),
                timeline_1hz={k: [round(float(x), 3) for x in series[k][::int(B_FPS)]]
                              for k in ["colorfulness", "L_mean", "glow_objects", "edge_density", "text_lines"]})


def cmd_measure(a):
    info = probe(a.video)
    segs = []
    content0 = find_content_start(a.video) if a.auto_start else 0.0
    if a.segment:
        for s in a.segment:
            st, du, lb = s.split(":")
            st = content0 if st == "auto" else (info["duration"] / 2 - float(du) / 2 if st == "mid" else float(st))
            segs.append((st, float(du), lb))
    else:
        st = a.start if a.start is not None else content0
        segs.append((st, a.duration or info["duration"] - st, a.label or "segment"))
    res = dict(video=a.video, info=info, content_start=content0,
               segments=[measure_segment(a.video, st, du, lb) for st, du, lb in segs])
    # combined: duration-weighted mean of segment metrics
    keys = res["segments"][0]["metrics"].keys()
    comb = {}
    for k in keys:
        vals = [(s["metrics"][k], s["duration"]) for s in res["segments"] if s["metrics"][k] is not None]
        comb[k] = round(sum(v * d for v, d in vals) / sum(d for _, d in vals), 4) if vals else None
    res["combined"] = comb
    with open(a.out, "w", encoding="utf8") as fh:
        json.dump(res, fh, indent=1)
    print(a.out)


def cmd_reference(a):
    docs = [json.load(open(p, encoding="utf8")) for p in a.files]
    keys = docs[0]["combined"].keys()
    ref = {"videos": [d["video"] for d in docs], "metrics": {}}
    for k in keys:
        vals = [d["combined"][k] for d in docs if d["combined"].get(k) is not None]
        segv = [s["metrics"][k] for d in docs for s in d["segments"] if s["metrics"].get(k) is not None]
        if not vals:
            continue
        ref["metrics"][k] = dict(median=round(float(np.median(vals)), 4), min=round(min(vals), 4),
                                 max=round(max(vals), 4), per_video=vals,
                                 segment_min=round(min(segv), 4), segment_max=round(max(segv), 4))
    with open(a.out, "w", encoding="utf8") as fh:
        json.dump(ref, fh, indent=1)
    print(a.out)


def cmd_compare(a):
    ours = json.load(open(a.ours, encoding="utf8"))["combined"]
    ref = json.load(open(a.reference, encoding="utf8"))["metrics"]
    inside = 0
    for k, r in ref.items():
        v = ours.get(k)
        if v is None:
            print(f"{k:45s}  n/a")
            continue
        lo, hi = r["min"], r["max"]
        ok = lo <= v <= hi
        inside += ok
        flag = "OK " if ok else ("LOW" if v < lo else "HIGH")
        print(f"{k:45s} {flag}  ours={v:<10.4g} band=[{lo:.4g}, {hi:.4g}] median={r['median']:.4g}")
    print(f"\n{inside}/{len(ref)} metrics inside the band")


def cmd_sheet(a):
    from PIL import Image, ImageDraw
    times = [float(t) for t in a.times.split(",")]
    info = probe(a.video)
    set_orientation(info["width"], info["height"])
    tw, th = (A_W, A_H)
    cols = a.cols
    rows = math.ceil(len(times) / cols)
    sheet = Image.new("RGB", (cols * tw, rows * th), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(times):
        f = next(frames(a.video, t, 0.1, tw, th), None)
        if f is None:
            continue
        x, y = (i % cols) * tw, (i // cols) * th
        sheet.paste(Image.fromarray(f), (x, y))
        lab = f"{int(t // 60)}:{t % 60:04.1f}"
        d.rectangle([x, y, x + 70, y + 18], fill=(0, 0, 0))
        d.text((x + 4, y + 3), lab, fill=(255, 255, 255))
    sheet.save(a.out, quality=85)
    print(a.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("measure")
    m.add_argument("video")
    m.add_argument("--start", type=float)
    m.add_argument("--duration", type=float, help="seconds to measure (default: to the end)")
    m.add_argument("--auto-start", action="store_true", help="skip black intro")
    m.add_argument("--segment", action="append", help="start:dur:label, start may be 'auto' or 'mid'")
    m.add_argument("--label")
    m.add_argument("--out", required=True)
    r = sp.add_parser("reference")
    r.add_argument("files", nargs="+")
    r.add_argument("--out", required=True)
    c = sp.add_parser("compare")
    c.add_argument("ours")
    c.add_argument("--reference", required=True)
    s = sp.add_parser("sheet")
    s.add_argument("video")
    s.add_argument("--times", required=True)
    s.add_argument("--cols", type=int, default=4)
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"measure": cmd_measure, "reference": cmd_reference, "compare": cmd_compare, "sheet": cmd_sheet}[a.cmd](a)


if __name__ == "__main__":
    main()
