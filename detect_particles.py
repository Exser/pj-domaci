"""Detekcija feromagnetnih cestica na mikroskopskim slikama (OpenCV).

Za svaku ulaznu sliku pronalazi pojedinacne cestice i upisuje po jedan red
po cestici u CSV fajl istog imena (orijentisani bounding box).

    python detect_particles.py images/ predictions/
    python detect_particles.py images/ predictions/ --viz viz/   # i slike sa boxovima

Postupak (bez ikakvih modela masinskog ucenja):
  1. Gausovo zamucenje i prelazak u CIE Lab prostor boja.
  2. Obiljezje F = L + 1.25*(a-128) + 0.5*(b-128): bakarno-crvenkaste i
     svijetle cestice imaju veliko L i pozitivno a*/b*, tamno-siva izolacija ne.
  3. Globalni Otsu prag na F (racuna se posebno za svaku sliku), morfolosko
     otvaranje i popunjavanje malih rupa.
  4. Transformacija rastojanja; u svakoj povezanoj komponenti markeri su
     h-maksimumi (dubina >= H piksela), a komponenta se dijeli
     watershed plavljenjem po nivoima rastojanja.
  5. Spajanje susjednih regiona kod kojih je "vrat" sirok u odnosu na
     manji region (sedlo / maksimum rastojanja >= RHO).
  6. Za svaki region: cv2.minAreaRect nad konveksnim omotacem piksela,
     povrsina = broj piksela; regioni manji od 100 px se odbacuju.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Parametri (isti za sve slike)
# --------------------------------------------------------------------------
BLUR_SIGMA = 1.0        # sigma Gausovog zamucenja
A_WEIGHT = 1.25         # tezina a* kanala u obiljezju
B_WEIGHT = 0.5          # tezina b* kanala u obiljezju
OTSU_OFFSET = 2         # pomak Otsu praga
OPEN_K = 5              # precnik elipsastog elementa za otvaranje
HOLE_MAX = 1000         # rupe manje od ovoga (px) se popunjavaju
H_MIN = 6.0             # minimalna dubina h-maksimuma (px rastojanja)
MERGE_RHO = 0.85        # prag za spajanje: sedlo / manji maksimum
LEVEL_STEP = 1.0        # korak plavljenja po nivoima (px)
MIN_AREA = 100          # minimalna povrsina cestice (px)

_BLOCK = 1 << 30
_COLUMNS = ["centroid_x", "centroid_y", "area_px",
            "major_axis_px", "minor_axis_px", "orientation_deg"]


# --------------------------------------------------------------------------
# 1-3. Maska cestica
# --------------------------------------------------------------------------
def particle_feature(img: np.ndarray) -> np.ndarray:
    smooth = cv2.GaussianBlur(img, (0, 0), BLUR_SIGMA)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    F = L + A_WEIGHT * (a - 128.0) + B_WEIGHT * (b - 128.0)
    return np.clip(F, 0, 255).astype(np.uint8)


def foreground_mask(F: np.ndarray) -> np.ndarray:
    t, _ = cv2.threshold(F, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (F > t + OTSU_OFFSET).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_K, OPEN_K))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    # popunjavanje malih rupa (tamne mrlje unutar cestice)
    n, lab, st, _ = cv2.connectedComponentsWithStats(255 - fg, connectivity=4)
    small = np.where(st[:, cv2.CC_STAT_AREA] < HOLE_MAX)[0]
    small = small[small > 0]
    if len(small):
        fg[np.isin(lab, small)] = 255
    return fg


# --------------------------------------------------------------------------
# 4. Razdvajanje dodirujucih cestica
# --------------------------------------------------------------------------
def reconstruct(marker: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Morfoloska rekonstrukcija dilatacijom (marker <= mask)."""
    k = np.ones((3, 3), np.uint8)
    prev = marker
    while True:
        cur = cv2.min(cv2.dilate(prev, k), mask)
        if np.array_equal(cur, prev):
            return prev
        prev = cur


def h_maxima_markers(dist: np.ndarray, h: float) -> tuple[int, np.ndarray]:
    """Regionalni maksimumi transformacije rastojanja dubine >= h."""
    q = 8.0  # kvantizacija na 1/8 piksela
    hh = max(1, int(round(h * q)))
    d16 = np.round(dist * q).astype(np.int32) + (dist > 0) * hh
    d16 = np.clip(d16, 0, 65535).astype(np.uint16)
    rec = reconstruct(cv2.subtract(d16, np.full_like(d16, hh)), d16)
    rec2 = reconstruct(cv2.subtract(rec, np.ones_like(rec)), rec)
    reg = (((rec - rec2) > 0) & (dist > 0)).astype(np.uint8)
    return cv2.connectedComponents(reg, connectivity=8)


def flood_levels(dist: np.ndarray, markers: np.ndarray, comp: np.ndarray) -> np.ndarray:
    """Watershed nad -dist, plavljenjem nivo po nivo (cv2.watershed kao BFS)."""
    lab = markers.copy()
    lv = float(dist.max())
    while lv > 0:
        lv -= LEVEL_STEP
        allowed = dist > max(lv, 0)
        img = np.where(allowed, 0, 255).astype(np.uint8)
        m = lab.copy()
        m[~allowed & (m <= 0)] = _BLOCK
        m[m < 0] = 0
        out = cv2.watershed(cv2.merge([img, img, img]), m)
        out[out == _BLOCK] = 0
        out[~allowed] = np.where(lab[~allowed] > 0, lab[~allowed], 0)
        lab = out
    lab[lab < 0] = 0
    # preostali pikseli komponente (dist == 0 na rubu) idu najblizem regionu
    img = np.where(comp, 0, 255).astype(np.uint8)
    m = lab.copy()
    m[~comp] = _BLOCK
    out = cv2.watershed(cv2.merge([img, img, img]), m)
    out[(out == _BLOCK) | (out < 0)] = 0
    return np.where(comp, out, 0)


def split_components(fg: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Labele regiona (>= 2), pozadina = 1."""
    ncc, cc, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    out = np.zeros(fg.shape, np.int32)
    nxt = 2
    for c in range(1, ncc):
        x, y, w, h, area = st[c]
        if area < MIN_AREA:
            continue
        sl = (slice(y, y + h), slice(x, x + w))
        comp = cc[sl] == c
        dc = np.pad(dist[sl] * comp, 1)
        if float(dc.max()) <= H_MIN:
            out[sl][comp] = nxt
            nxt += 1
            continue
        nm, mk = h_maxima_markers(dc, H_MIN)
        if nm - 1 <= 1:
            out[sl][comp] = nxt
            nxt += 1
            continue
        mk = mk[1:-1, 1:-1]
        ids = np.unique(mk[mk > 0])
        mk2 = np.zeros(mk.shape, np.int32)
        for k, i in enumerate(ids):
            mk2[mk == i] = k + 1
        lab = flood_levels(dc, np.pad(mk2, 1), np.pad(comp, 1))[1:-1, 1:-1]
        lab[~comp] = 0
        sub = out[sl]
        sub[lab > 0] = lab[lab > 0] + nxt - 1
        nxt += len(ids)
    out[out == 0] = 1
    out[fg == 0] = 1
    return out


# --------------------------------------------------------------------------
# 5. Spajanje pretjerano podijeljenih regiona
# --------------------------------------------------------------------------
def merge_regions(ws: np.ndarray, dist: np.ndarray) -> np.ndarray:
    lab = ws.copy()
    lab[lab < 2] = 0
    n = int(lab.max()) + 1
    flat = lab.ravel()
    peak = np.zeros(n, np.float64)
    np.maximum.at(peak, flat, dist.ravel())

    # susjedni parovi (watershed ostavlja liniju sirine 1 px, pa i korak 2)
    I, J, S = [], [], []
    for k in (1, 2):
        for a_, b_, da, db in ((lab[:, :-k], lab[:, k:], dist[:, :-k], dist[:, k:]),
                               (lab[:-k, :], lab[k:, :], dist[:-k, :], dist[k:, :])):
            m = (a_ != b_) & (a_ > 0) & (b_ > 0)
            I.append(np.minimum(a_[m], b_[m]))
            J.append(np.maximum(a_[m], b_[m]))
            S.append(np.minimum(da[m], db[m]))
    I, J, S = np.concatenate(I), np.concatenate(J), np.concatenate(S)
    if len(I) == 0:
        return ws
    key = I.astype(np.int64) * n + J
    uk, inv = np.unique(key, return_inverse=True)
    saddle = np.zeros(len(uk))
    np.maximum.at(saddle, inv, S)
    ui = (uk // n).astype(np.int64)
    uj = (uk % n).astype(np.int64)

    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pk = peak.copy()
    ratio = saddle / np.maximum(np.minimum(pk[ui], pk[uj]), 1e-6)
    for e in np.argsort(-ratio):
        a, b = find(ui[e]), find(uj[e])
        if a == b:
            continue
        if saddle[e] / max(min(pk[a], pk[b]), 1e-6) < MERGE_RHO:
            continue
        parent[b] = a
        pk[a] = max(pk[a], pk[b])
    roots = np.array([find(x) for x in range(n)])
    out = roots[np.clip(ws, 0, None)]
    out[ws < 2] = 1
    return out.astype(np.int32)


# --------------------------------------------------------------------------
# 6. Orijentisani bounding boxovi
# --------------------------------------------------------------------------
def regions_to_rows(labels: np.ndarray) -> list[tuple]:
    rows = []
    lab = np.where(labels < 2, 0, labels).astype(np.int32)
    ids = np.unique(lab)
    ids = ids[ids > 0]
    flat = lab.ravel()
    order = np.argsort(flat, kind="stable")
    sf = flat[order]
    starts = np.searchsorted(sf, ids, "left")
    ends = np.searchsorted(sf, ids, "right")
    W = lab.shape[1]
    for s, e in zip(starts, ends):
        idx = order[s:e]
        if len(idx) < MIN_AREA:
            continue
        pts = np.stack([idx % W, idx // W], 1).astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(cv2.convexHull(pts))
        if w < h:
            w, h, ang = h, w, ang + 90.0
        ang = ang % 180.0
        if round(ang, 2) >= 180.0:
            ang = 0.0
        rows.append((cx, cy, len(idx), w, h, ang))
    return rows


def detect(img: np.ndarray) -> tuple[list[tuple], np.ndarray]:
    F = particle_feature(img)
    fg = foreground_mask(F)
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    labels = merge_regions(split_components(fg, dist), dist)
    return regions_to_rows(labels), labels


def write_csv(rows: list[tuple], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(_COLUMNS)
        for cx, cy, area, w, h, ang in rows:
            wr.writerow([f"{cx:.2f}", f"{cy:.2f}", int(area),
                         f"{w:.2f}", f"{h:.2f}", f"{ang:.2f}"])


def draw(img: np.ndarray, rows: list[tuple]) -> np.ndarray:
    vis = img.copy()
    for cx, cy, _, w, h, ang in rows:
        box = cv2.boxPoints(((cx, cy), (w, h), ang))
        cv2.polylines(vis, [np.round(box).astype(np.int32)], True, (0, 0, 255), 2)
    return vis


def _process(args):
    img_path, out_dir, viz_dir = args
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return img_path.name, -1
    rows, _ = detect(img)
    write_csv(rows, out_dir / f"{img_path.stem}.csv")
    if viz_dir is not None:
        cv2.imwrite(str(viz_dir / f"{img_path.stem}.jpg"), draw(img, rows))
    return img_path.name, len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Detekcija cestica -> CSV po slici.")
    ap.add_argument("images", type=Path, help="folder sa ulaznim slikama")
    ap.add_argument("output", type=Path, help="folder za izlazne CSV fajlove")
    ap.add_argument("--viz", type=Path, default=None, help="folder za slike sa boxovima")
    ap.add_argument("--jobs", type=int, default=1, help="broj paralelnih procesa")
    args = ap.parse_args(argv)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in exts)
    if not paths:
        print(f"Nema slika u {args.images}", file=sys.stderr)
        return 2
    args.output.mkdir(parents=True, exist_ok=True)
    if args.viz:
        args.viz.mkdir(parents=True, exist_ok=True)
    tasks = [(p, args.output, args.viz) for p in paths]
    if args.jobs > 1:
        from multiprocessing import Pool
        with Pool(args.jobs) as pool:
            results = pool.map(_process, tasks)
    else:
        results = map(_process, tasks)
    for name, n in results:
        print(f"{name}: {'nije moguce ucitati' if n < 0 else f'{n} cestica'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
