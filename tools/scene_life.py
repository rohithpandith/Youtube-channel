#!/usr/bin/env python3
"""
scene_life.py - how alive a film looks: independent movement and colour ramps.

Complements visual_metrics.py (cuts, camera, palette). Built from a study of the long-form films, where even a
2-3 s stretch has several things moving on their own while the camera mostly holds, and every creature is painted
in a 4-5 tone ramp whose shadows turn cooler and lights warmer (a red ant is crimson, red, orange and plum, not one
brown).

  measure   VIDEO [--start S] [--duration D] --out FILE.json
  reference FILE1.json FILE2.json ... --out life.json     per-metric median and 10-90% band
  compare   OURS.json --reference life.json              inside / outside the band

Motion: 12 fps grey frames at 320 px; Farneback flow; the camera move (a RANSAC similarity fit) is subtracted, so
only things moving on their own count. Per 2.5 s window: share of the frame moving, number of moving parts (>0.2%
of the frame) and big parts (>1%), their speed, and whether the camera moved. Caption band ignored in 9:16.
Colour: 30 frames, k-means palette in Lab; tones per hue family (45 deg bins), hue shift between the darkest and
lightest tone of a family, and the hue gap between the most saturated 5% of pixels and the frame border.

Requires: numpy, opencv-python; ffmpeg/ffprobe on PATH.
"""
import argparse
import json
import subprocess

import cv2
import numpy as np

FPS, WIN = 12, 2.5


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True).stdout
    return float(out)


def vertical(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout.split(",")
    return int(out[1]) > int(out[0])


def grey_frames(path, start, dur, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(start), "-i", path, "-t", str(dur), "-vf",
                          f"fps={FPS},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(w * h)
        if len(b) < w * h:
            return
        yield np.frombuffer(b, np.uint8).reshape(h, w)


def motion(path, start, dur):
    vert = vertical(path)
    w, h = (180, 320) if vert else (320, 180)
    ys, xs = np.mgrid[0:h:8, 0:w:8]
    pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    gx, gy = np.meshgrid(np.arange(w), np.arange(h))
    prev, rows = None, []
    for f in grey_frames(path, start, dur, w, h):
        if prev is not None:
            if np.abs(f.astype(int) - prev).mean() > 25:  # a cut, not movement
                rows.append(None)
                prev = f
                continue
            flow = cv2.calcOpticalFlowFarneback(prev, f, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            d = flow[ys, xs].reshape(-1, 2)
            M, _ = cv2.estimateAffinePartial2D(pts, pts + d, method=cv2.RANSAC, ransacReprojThreshold=0.5)
            if M is None:
                M = np.array([[1, 0, 0], [0, 1, 0]], float)
            cam = np.stack([M[0, 0] * gx + M[0, 1] * gy + M[0, 2] - gx, M[1, 0] * gx + M[1, 1] * gy + M[1, 2] - gy], -1)
            res = np.linalg.norm(flow - cam, axis=-1)
            mask = cv2.morphologyEx((res > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            _, _, st, _ = cv2.connectedComponentsWithStats(mask)
            st = st[1:]
            if vert:
                st = st[[not (0.62 * h < s[1] + s[3] / 2 < 0.8 * h) for s in st]]
                mask[int(0.62 * h):int(0.8 * h)] = 0
            area = st[:, cv2.CC_STAT_AREA] if len(st) else np.zeros(0)
            rows.append((mask.astype(bool), int((area > 0.002 * w * h).sum()), int((area > 0.01 * w * h).sum()),
                         float(res[mask.astype(bool)].mean() / w * FPS) if mask.any() else 0.0,
                         float(np.linalg.norm(cam, axis=-1).mean())))
        prev = f
    per, wins = int(FPS * WIN), []
    for i in range(0, len(rows), per):
        r = [x for x in rows[i:i + per] if x is not None]
        if len(r) < per * 0.6:
            continue
        wins.append(dict(moving_area=np.mean([x[0].mean() for x in r]),
                         touched_area=np.logical_or.reduce([x[0] for x in r]).mean(),
                         parts=np.median([x[1] for x in r]), big=np.median([x[2] for x in r]),
                         speed=np.median([x[3] for x in r]), camera=np.mean([x[4] for x in r]) > 0.15))
    if not wins:
        return {}
    k = lambda key: round(float(np.median([x[key] for x in wins])), 4)
    share = lambda f: round(float(np.mean([f(x) for x in wins])), 4)
    return {"moving_area": k("moving_area"), "touched_area_per_2.5s": k("touched_area"),
            "moving_parts": k("parts"), "big_moving_parts": k("big"),
            "part_speed_widths_per_s": k("speed"),
            "windows_with_3plus_parts": share(lambda x: x["parts"] >= 3),
            "windows_with_2plus_big_parts": share(lambda x: x["big"] >= 2),
            "still_windows": share(lambda x: x["touched_area"] < 0.02),
            "camera_moving_windows": share(lambda x: x["camera"])}


def grab(path, t, w):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1", "-vf",
                          f"scale={w}:-2", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True).stdout
    if not raw:
        return None
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def colour_frame(img, k=20):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, lbl, cen = cv2.kmeans(lab, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lbl.ravel(), minlength=k) / len(lbl)
    pal = []
    for i in np.argsort(-share):
        c = np.array([cen[i][0] * 100 / 255, cen[i][1] - 128, cen[i][2] - 128])
        if share[i] >= 0.004 and all(np.linalg.norm(c - p) > 10 for p in pal):
            pal.append(c)
    fam = {}
    for L, a, b in pal:
        if np.hypot(a, b) >= 12:
            h = np.degrees(np.arctan2(b, a)) % 360
            fam.setdefault(int(h // 45), []).append((L, h))
    shifts = [abs((min(v)[1] - max(v)[1] + 180) % 360 - 180) for v in fam.values() if len(v) >= 2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    border = np.concatenate([hsv[:15].reshape(-1, 3), hsv[-15:].reshape(-1, 3),
                             hsv[:, :15].reshape(-1, 3), hsv[:, -15:].reshape(-1, 3)])
    vivid = hsv[..., 1].astype(float) * hsv[..., 2] / 255
    fg = hsv.reshape(-1, 3)[vivid.ravel() >= np.percentile(vivid, 95)]
    circ = lambda hh: np.degrees(np.angle(np.exp(1j * np.radians(hh.astype(float) * 2)).mean())) % 360
    return {"colours": len(pal), "hue_families": len(fam),
            "tones_per_family": float(np.mean([len(v) for v in fam.values()])) if fam else 0.0,
            "shadow_light_hue_shift_deg": float(np.median(shifts)) if shifts else 0.0,
            "accent_vs_background_hue_deg": float(abs((circ(fg[:, 0]) - circ(border[:, 0]) + 180) % 360 - 180))}


def colour(path, start, dur, n=30):
    w = 270 if vertical(path) else 480
    imgs = [grab(path, t, w) for t in np.linspace(start, start + dur - 0.2, n)]
    rows = [colour_frame(img) for img in imgs if img is not None]
    return {k: round(float(np.median([r[k] for r in rows])), 4) for k in rows[0]}


def cmd_measure(a):
    total = duration(a.video)
    start = a.start if a.start is not None else (30.0 if total > 150 else 0.0)
    if a.duration is not None and a.duration <= 0:
        raise SystemExit("--duration must be positive")
    dur = a.duration if a.duration is not None else min(200.0, 0.8 * total - start) if total > 150 else 0.0
    if a.duration is None and dur <= 0:
        dur = total - start
    if dur <= 0:
        raise SystemExit(f"--start {start} is past the end of the video ({total:.1f} s)")
    doc = {"video": a.video, "start": start, "duration": dur,
           "metrics": {**motion(a.video, start, dur), **colour(a.video, start, dur)}}
    json.dump(doc, open(a.out, "w"), indent=1)
    print(json.dumps(doc["metrics"], indent=1))


def cmd_reference(a):
    docs = [json.load(open(p)) for p in a.files]
    ref = {"source": a.source, "videos": len(docs), "metrics": {}}
    for k in docs[0]["metrics"]:
        vals = sorted(d["metrics"][k] for d in docs if k in d["metrics"])
        ref["metrics"][k] = {"median": round(float(np.median(vals)), 4),
                             "min": round(float(np.percentile(vals, 10)), 4), "max": round(float(np.percentile(vals, 90)), 4)}
    json.dump(ref, open(a.out, "w"), indent=1)
    print(a.out)


def cmd_compare(a):
    ours = json.load(open(a.ours))["metrics"]
    ref = json.load(open(a.reference))["metrics"]
    inside = 0
    for k, r in ref.items():
        v = ours.get(k)
        if v is None:
            continue
        ok = r["min"] <= v <= r["max"]
        inside += ok
        flag = "OK  " if ok else ("LOW " if v < r["min"] else "HIGH")
        print(f"{k:32s} {flag} ours={v:<8.3g} band=[{r['min']:.3g}, {r['max']:.3g}] median={r['median']:.3g}")
    print(f"\n{inside}/{len(ref)} inside the band")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("measure")
    m.add_argument("video")
    m.add_argument("--start", type=float)
    m.add_argument("--duration", type=float)
    m.add_argument("--out", required=True)
    r = sp.add_parser("reference")
    r.add_argument("files", nargs="+")
    r.add_argument("--source", default="")
    r.add_argument("--out", required=True)
    c = sp.add_parser("compare")
    c.add_argument("ours")
    c.add_argument("--reference", required=True)
    a = p.parse_args()
    {"measure": cmd_measure, "reference": cmd_reference, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
