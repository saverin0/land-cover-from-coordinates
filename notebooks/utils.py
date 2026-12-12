"""Shared helpers for the three notebooks in this folder.

What is in here, in the order of the file
1. Constants of the task (classes, grid spacing, the grader's limits).
2. Loading the 5 km training grid.
3. Geometry on the sphere (x, y, z of a point, HEALPix cell numbers, one fixed rotation).
4. Small ONNX graph helpers.
5. Thinned copies of the grid for the change-of-scale test, and the gain measured by blocks of land.
6. Writing a hand-in zip.
7. Checking a hand-in zip the way the grader does.

Each function says what goes in, what comes out, and why it is written this way.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import random
import re
import stat
import struct
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pyarrow.parquet as pq

try:                      # notebook 03 needs no PyTorch, so a machine without it can still import this file
    import torch
except ImportError:
    torch = None

# ---------------------------------------------------------------------------
# 1. Constants of the task
# ---------------------------------------------------------------------------

R_KM = 6371.0088                 # mean radius of the Earth in km
SPACING_KM = 5.00626             # middle distance between neighbouring training points
TOTAL_EVAL_QUERIES = 6_504_940   # the grader asks 5,504,940 training points plus 1,000,000 held-out 1 km points
BATCH_SIZE = 8192                # the grader's batch size
CPU_SAFE_S = 450.0               # our own safety line for the processor time
CPU_LIMIT_S = 600.0              # the grader's hard limit for the processor time
MAX_MODEL_BYTES = 2**31 - 1      # model.onnx must stay under 2 GiB
MAX_SUBMISSION_BYTES = 4 * 1024**3
GRADER_ONNXRUNTIME = "1.22.0"   # the onnxruntime version the grader runs
DATA_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.data\Z")   # allowed name of the one extra weights file

# The 11 ESA WorldCover class codes. Their order is the order of the 11 output scores.
CLASS_CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype=np.uint8)
NUM_CLASSES = len(CLASS_CODES)
CLASS_NAMES = [
    "Tree cover", "Shrubland", "Grassland", "Cropland", "Built-up", "Bare / sparse",
    "Snow / ice", "Water", "Herbaceous wetland", "Mangroves", "Moss / lichen",
]
# Share of each class among the 5,504,940 training points.
CLASS_PRIOR = np.array(
    [0.32301, 0.07415, 0.23549, 0.09122, 0.00726, 0.16375, 0.01794, 0.04643, 0.01594, 0.00118, 0.02364],
    dtype=np.float32,
)

TRAIN_FILENAME = "healpix_5km_worldcover.parquet"
TRAIN_GDRIVE_ID = "1cJYy7f52VWs19yz3fgNGJWWvh5hzZgb_"   # the organisers' public file of the 5 km training grid


# ---------------------------------------------------------------------------
# 2. Loading the 5 km training grid
# ---------------------------------------------------------------------------


def _download_training_file(target: Path) -> None:
    """Fetch the 34 MB training file from the organisers' public link and save it as `target`.

    Why this way. A plain download can hand back a web page instead of the file, or stop half way. So the bytes
    go into a temporary file first, the first four bytes must spell PAR1 (the mark of a parquet file), and only
    then the file gets its final name. A half-written file can therefore never be mistaken for the real one.
    Timeouts, broken connections and busy-server answers are tried again, up to four times, each time after a
    longer wait. Any other answer of the server stops at once.
    """
    url = f"https://drive.usercontent.google.com/download?id={TRAIN_GDRIVE_ID}&export=download&confirm=t"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as f:
                while chunk := resp.read(1 << 20):
                    f.write(chunk)
            with tmp.open("rb") as f:
                if f.read(4) != b"PAR1":
                    raise RuntimeError("the download is not a parquet file")
            tmp.replace(target)
            return
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504):
                raise
            last_error = err
        except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError) as err:
            last_error = err
        time.sleep(2.0**attempt + random.random())
    raise RuntimeError(f"Could not download {TRAIN_FILENAME}: {last_error}")


def load_5km_data(data_dir: str | Path = "data") -> tuple[np.ndarray, np.ndarray]:
    """Load the 5 km training grid.

    In   the folder that holds (or will hold) the parquet file.
    Out  coords_f32 with shape [N, 2] (longitude, latitude in degrees, float32) and labels with shape [N]
         (class index 0 to 10, uint8). N is 5,504,940.

    Why float32. The grader hands the model float32 coordinates. Everything that must agree with the grader
    to the last bit (cell numbers, exact matches) has to start from the same float32 numbers, so the cast
    happens here, once, exactly as the grader does it.

    The file is looked for in `data_dir`, in `/content/data` and next to this file. If it is nowhere, it is
    downloaded from the organisers' link. Only the training file is ever fetched.
    """
    candidates = [
        Path(data_dir) / TRAIN_FILENAME,
        Path("/content/data") / TRAIN_FILENAME,
        Path(__file__).resolve().parent / "data" / TRAIN_FILENAME,
    ]
    parquet_path = next((p for p in candidates if p.is_file()), None)
    if parquet_path is None:
        parquet_path = Path(data_dir) / TRAIN_FILENAME
        _download_training_file(parquet_path)

    table = pq.read_table(parquet_path)
    names = set(table.schema.names)
    if "geometry" in names:
        geom = table["geometry"].combine_chunks()
        lon = geom.field("x").to_numpy()
        lat = geom.field("y").to_numpy()
    else:
        lon = table["lon"].to_numpy()
        lat = table["lat"].to_numpy()
    codes = table["worldcover"].to_numpy()
    idx = np.searchsorted(CLASS_CODES, codes)
    # searchsorted gives a slot for any number, so check that every code really is one of the 11 classes.
    if np.any(idx >= NUM_CLASSES) or np.any(CLASS_CODES[np.minimum(idx, NUM_CLASSES - 1)] != codes):
        raise ValueError("Unknown WorldCover class code in the training file")
    if len(idx) != 5_504_940:
        raise ValueError(f"The training file has {len(idx):,} rows, expected 5,504,940. Delete it and load again.")
    labels = idx.astype(np.uint8)
    coords_f32 = np.column_stack((lon, lat)).astype(np.float32)
    return coords_f32, labels


# ---------------------------------------------------------------------------
# 3. Geometry on the sphere
# ---------------------------------------------------------------------------


def to_xyz_f64(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Longitude and latitude in degrees to points on the unit sphere, shape [N, 3], float64.

    Why x, y, z. Straight-line distance between two such points is a true measure of how far apart they are on
    the globe, with no trouble at the poles or at the date line. Nearest-neighbour searches use it.
    """
    lo = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    la = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    cos_la = np.cos(la)
    return np.column_stack((cos_la * np.cos(lo), cos_la * np.sin(lo), np.sin(la)))


def to_xyz_f32(lon_f32: np.ndarray, lat_f32: np.ndarray) -> np.ndarray:
    """The same conversion in float32, in the order of operations the ONNX model uses.

    Used for the points stored inside a model. The model later computes the query point in float32 too, so a
    query that sits on a stored point lands within about a metre of it.
    """
    deg2rad = np.float32(math.pi / 180.0)
    lo = np.asarray(lon_f32, dtype=np.float32) * deg2rad
    la = np.asarray(lat_f32, dtype=np.float32) * deg2rad
    cos_la = np.cos(la)
    return np.column_stack((cos_la * np.cos(lo), cos_la * np.sin(lo), np.sin(la))).astype(np.float32)


def lonlat_to_xyz_torch(coords: torch.Tensor) -> torch.Tensor:
    """The same conversion for a torch tensor [..., 2] of (longitude, latitude) in degrees. Out [..., 3]."""
    deg2rad = math.pi / 180.0
    lon = coords[..., 0] * deg2rad
    lat = coords[..., 1] * deg2rad
    cos_lat = torch.cos(lat)
    return torch.stack((cos_lat * torch.cos(lon), cos_lat * torch.sin(lon), torch.sin(lat)), dim=-1)


def _healpix_prep_f32(lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared first step of the HEALPix cell number, all in float32.

    Out  tt (longitude as a number from 0 to 4, one unit per quarter turn), theta (latitude in radians),
         z = sin(latitude) and its absolute value.
    """
    lon = np.asarray(lon_deg, dtype=np.float32)
    lat = np.asarray(lat_deg, dtype=np.float32)
    lon_m = lon - np.float32(360.0) * np.floor(lon / np.float32(360.0))
    lon_m = np.where(lon_m < np.float32(0.0), lon_m + np.float32(360.0), lon_m)
    lon_m = np.where(lon_m >= np.float32(360.0), np.float32(0.0), lon_m)
    tt = lon_m / np.float32(90.0)
    tt = np.where(tt >= np.float32(4.0), np.float32(0.0), tt)
    theta = lat * np.float32(math.pi / 180.0)
    z = np.sin(theta)
    return tt, theta, z, np.abs(z)


def healpix_ring_np_f32(lon_deg: np.ndarray, lat_deg: np.ndarray, nside: int) -> np.ndarray:
    """HEALPix cell number of each point (RING numbering), computed with numpy in float32. Out int64 [N].

    HEALPix cuts the sphere into 12 * nside * nside cells of equal area. Cells are numbered ring by ring from
    north to south. This is the formula of Gorski et al. (2005) with two regions. In the belt around the equator
    (|z| <= 2/3) the cell follows from two diagonal counters jp and jm. In the two polar caps the rings get
    shorter, and the counters are taken from the distance to the pole.

    Why it is here. Equal-area cells are the fair way to thin the grid (one point per cell), to cut the land
    into blocks, and to build a coarse table of classes per region. Notebook 03 builds the same formula as ONNX
    nodes, where the rounding of the grader's own runtime decides.

    The cap uses sin of half the angle to the pole. The textbook form sqrt(3 * (1 - |z|)) loses digits near the
    pole, because 1 - |z| is then a difference of two almost equal numbers.
    """
    tt, theta, z, za = _healpix_prep_f32(lon_deg, lat_deg)
    nl4 = 4 * nside
    ncap = 2 * nside * (nside - 1)
    npix = 12 * nside * nside

    # Belt around the equator. The + 2 * nl4 keeps the number positive before the whole-number division.
    temp1 = np.float32(nside) * (np.float32(0.5) + tt)
    temp2 = np.float32(nside) * (z * np.float32(0.75))
    jp = np.maximum(np.floor(temp1 - temp2).astype(np.int64), 0)
    jm = np.maximum(np.floor(temp1 + temp2).astype(np.int64), 0)
    ir = nside + 1 + jp - jm
    kshift = 1 - (ir & 1)
    ip_eq = ((jp + jm - nside + kshift + 1 + 2 * nl4) // 2) % nl4
    pix_eq = ncap + (ir - 1) * nl4 + ip_eq

    # Polar caps.
    ntt = np.minimum(np.floor(tt).astype(np.int64), 3)
    tp = tt - ntt.astype(np.float32)
    half_colat = np.float32(0.5) * (np.float32(0.5 * math.pi) - np.abs(theta))
    tmp = np.float32(nside * math.sqrt(6.0)) * np.sin(half_colat)
    jp_p = np.maximum(np.floor(tmp * tp).astype(np.int64), 0)
    jm_p = np.maximum(np.floor(tmp * (np.float32(1.0) - tp)).astype(np.int64), 0)
    ir_p = np.minimum(jp_p + jm_p + 1, nside)
    ip_p = np.floor(tt * ir_p.astype(np.float32)).astype(np.int64) % (4 * ir_p)
    pix_n = 2 * ir_p * (ir_p - 1) + ip_p
    pix_s = npix - 2 * ir_p * (ir_p + 1) + ip_p
    pix_pol = np.where(z > np.float32(0.0), pix_n, pix_s)
    return np.where(za <= np.float32(2.0 / 3.0), pix_eq, pix_pol)


def make_so3_rotation(seed: int = 23) -> torch.Tensor:
    """One fixed 3 x 3 rotation matrix, the same for every run with the same seed.

    Why rotate. Notebook 02 projects the globe onto three flat maps. Without a turn, the edges and the centre
    of those maps would sit on the poles and on the equator. A fixed random turn moves them to places with no
    special meaning. Seed 23 gives the rotation our tested networks were trained with.

    How. A random 3 x 3 matrix is split into a turning part q and a stretching part r (QR). The signs of q are
    fixed so that the result does not depend on the library's sign choice, and a mirror image is flipped back
    into a true rotation (determinant +1).
    """
    gen = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=gen))
    diag_sign = torch.sign(torch.diag(r))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q = q * diag_sign.unsqueeze(0)
    if torch.det(q) < 0:
        q[:, 0] *= -1.0
    return q.to(torch.float32)


# ---------------------------------------------------------------------------
# 4. Small ONNX graph helpers
# ---------------------------------------------------------------------------


def make_onnx_const(inits: list[onnx.TensorProto], name: str, arr: np.ndarray) -> str:
    """Store a numpy array inside the model under `name` and hand the name back, so a node can use it."""
    inits.append(numpy_helper.from_array(np.asarray(arr), name=name))
    return name


def eval_onnx_int64_subgraph(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    out_name: str,
    coords_f32: np.ndarray,
    batch_size: int = 262_144,
) -> np.ndarray:
    """Run a list of ONNX nodes that turn coordinates into whole numbers, and return those numbers.

    In   the nodes and stored arrays built so far, the name of the int64 output, and coordinates [N, 2].
    Out  int64 [N], for example the cell number of every point.

    Why. A lookup table is only exact if it is filled with the very cell numbers the grader will compute. A
    point that sits near a cell border can fall on the other side when sine and rounding are done by another
    library. Running the nodes in onnxruntime itself removes that risk.
    """
    inp = helper.make_tensor_value_info("coords", TensorProto.FLOAT, [None, 2])
    out = helper.make_tensor_value_info(out_name, TensorProto.INT64, [None])
    model = helper.make_model(
        helper.make_graph(nodes, "cell_eval", [inp], [out], inits),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    coords = np.asarray(coords_f32, dtype=np.float32)
    res = np.empty(len(coords), dtype=np.int64)
    for start in range(0, len(coords), batch_size):
        chunk = np.ascontiguousarray(coords[start : start + batch_size])
        res[start : start + len(chunk)] = sess.run([out_name], {"coords": chunk})[0]
    return res


# ---------------------------------------------------------------------------
# 5. Thinned copies of the grid for the change-of-scale test
# ---------------------------------------------------------------------------


def thin_to_spacing(coords_f32: np.ndarray, size_km: float) -> np.ndarray:
    """Pick one point per equal-area cell of about `size_km`. Out the sorted row numbers of the kept points.

    How. Every point gets its HEALPix cell. Inside a cell, the point nearest to the middle of the cell's own
    points is kept.

    Why not a random point per cell, and why not cells cut along latitude and longitude. A copy of the grid is
    only a fair stand-in for the real test if its kept points are spread as evenly as the real grid. A random
    pick leaves pairs of kept points that almost touch and holes twice the cell size. Cells whose width is set
    by the latitude of each single point turn into long slanted strips far from the equator. Equal-area cells
    and the pick nearest to the middle avoid both.
    """
    lon32 = np.asarray(coords_f32[:, 0], dtype=np.float32)
    lat32 = np.asarray(coords_f32[:, 1], dtype=np.float32)
    xyz = to_xyz_f64(lon32, lat32)
    nside = max(1, int(round(R_KM / size_km * math.sqrt(math.pi / 3.0))))
    pix = healpix_ring_np_f32(lon32, lat32, nside=nside)
    counts = np.bincount(pix)
    c_x = np.bincount(pix, weights=xyz[:, 0], minlength=len(counts)) / np.maximum(counts, 1)
    c_y = np.bincount(pix, weights=xyz[:, 1], minlength=len(counts)) / np.maximum(counts, 1)
    c_z = np.bincount(pix, weights=xyz[:, 2], minlength=len(counts)) / np.maximum(counts, 1)
    norm = np.sqrt(c_x * c_x + c_y * c_y + c_z * c_z) + 1e-12
    dx = xyz[:, 0] - (c_x / norm)[pix]
    dy = xyz[:, 1] - (c_y / norm)[pix]
    dz = xyz[:, 2] - (c_z / norm)[pix]
    d2 = dx * dx + dy * dy + dz * dz
    order = np.lexsort((d2, pix))            # by cell, and inside a cell by distance to the middle
    sp = pix[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = sp[1:] != sp[:-1]
    return np.sort(order[first])


def spatial_blocks(coords_f32: np.ndarray, block_km: float = 200.0) -> np.ndarray:
    """Number of the block of land each point lies in. Blocks are equal-area cells of about `block_km`."""
    nside = max(1, int(round(R_KM / block_km * math.sqrt(math.pi / 3.0))))
    return healpix_ring_np_f32(coords_f32[:, 0], coords_f32[:, 1], nside=nside)


def training_block_mask(block_ids: np.ndarray) -> np.ndarray:
    """True for the blocks used for fitting (about 30 %), False for the blocks used for scoring (about 70 %).

    The choice depends only on the block number, through a fixed scramble of its digits. So the same piece of
    land is on the same side in every copy of the grid, whatever its spacing. Weights fitted on one copy can
    then be scored on another copy without ever having seen that land.
    """
    h = ((np.asarray(block_ids, dtype=np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) % np.uint64(10)
    return h < np.uint64(3)


def build_thinned_scale_split(
    coords_f32: np.ndarray,
    labels: np.ndarray,
    coarse_km: float = 25.0,
    fine_km: float = 5.0,
    n_queries: int | None = 240_000,
    block_km: float = 200.0,
    k_neighbors: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a test set that looks like the real task, from the training labels alone.

    The real task. Labels are known every 5 km and asked every 1 km. A point that is asked lies 0.2 to about
    0.6 grid spacings from the nearest known point.

    The copy. Keep one point per `coarse_km` cell as "known". Hide the other points of the `fine_km` grid and
    ask for their labels. With coarse 25 km and fine 5 km, or coarse 125 km and fine 25 km, one point in 25 is
    kept, and a hidden point again lies 0.2 to about 0.6 spacings from a kept one. Hiding single points of the
    full 5 km grid would not do that. Their nearest neighbour is a whole spacing away, and methods that look
    good there can stop helping in the real layout.

    In   coordinates [N, 2] float32 and labels [N]. `n_queries` caps the number of hidden points (None = all).
    Out  a dict with, for every hidden point,
         q_coords [M, 2], y_tgt [M] its true class,
         nb_km [M, k] distances to its k nearest kept points in km (nearest first), nb_lab [M, k] their classes,
         ux, uy [M, k] the direction to each kept point as a unit vector (east, north),
         blk [M] the 200 km block it lies in, train_mask and score_mask [M] (fit on one, score on the other),
         and spacing_km, the middle distance between neighbouring kept points.
    """
    from scipy.spatial import cKDTree

    coords_f32 = np.asarray(coords_f32, dtype=np.float32)
    labels = np.asarray(labels)

    # The pool of points at the fine spacing. For fine_km near 5 km that is the whole grid.
    pool_idx = thin_to_spacing(coords_f32, fine_km) if fine_km > SPACING_KM * 1.2 else np.arange(len(coords_f32))
    p_coords = coords_f32[pool_idx]
    p_labels = labels[pool_idx]

    # Known points, one per coarse cell. All other points of the pool are hidden.
    keep = thin_to_spacing(p_coords, coarse_km)
    hidden = np.setdiff1d(np.arange(len(p_coords)), keep, assume_unique=True)
    rng = np.random.default_rng(seed)
    n_take = len(hidden) if n_queries is None else min(len(hidden), int(n_queries))
    tgt = np.sort(rng.choice(hidden, n_take, replace=False))

    kept_coords, kept_labels = p_coords[keep], p_labels[keep]
    q_coords, q_labels = p_coords[tgt], p_labels[tgt]

    # The k nearest kept points of every hidden point. Distances along the surface, in km.
    kept_xyz = to_xyz_f64(kept_coords[:, 0], kept_coords[:, 1])
    tree = cKDTree(kept_xyz)
    k_eff = min(k_neighbors, len(keep) - 1)
    d_self, _ = tree.query(kept_xyz, k=2, workers=-1)
    spacing_km = float(np.median(2.0 * R_KM * np.arcsin(np.clip(0.5 * d_self[:, 1], 0.0, 1.0))))
    q_xyz = to_xyz_f64(q_coords[:, 0], q_coords[:, 1])
    d_chord, nb_i = tree.query(q_xyz, k=k_eff, workers=-1)
    nb_km = (2.0 * R_KM * np.arcsin(np.clip(0.5 * d_chord, 0.0, 1.0))).astype(np.float32)
    nb_lab = kept_labels[nb_i]

    # Direction from each hidden point to each of its neighbours, in the local east and north of the hidden
    # point. Done in pieces to keep the memory small.
    q_lo = np.deg2rad(q_coords[:, 0].astype(np.float64))
    q_la = np.deg2rad(q_coords[:, 1].astype(np.float64))
    e_vec = np.column_stack((-np.sin(q_lo), np.cos(q_lo), np.zeros_like(q_lo)))
    n_vec = np.column_stack((-np.sin(q_la) * np.cos(q_lo), -np.sin(q_la) * np.sin(q_lo), np.cos(q_la)))
    ux = np.empty((len(tgt), k_eff), dtype=np.float32)
    uy = np.empty((len(tgt), k_eff), dtype=np.float32)
    for s in range(0, len(tgt), 50_000):
        e = min(len(tgt), s + 50_000)
        dv = kept_xyz[nb_i[s:e]] - q_xyz[s:e, None, :]
        dx = np.einsum("nkd,nd->nk", dv, e_vec[s:e])
        dy = np.einsum("nkd,nd->nk", dv, n_vec[s:e])
        dn = np.sqrt(dx * dx + dy * dy) + 1e-8
        ux[s:e] = (dx / dn).astype(np.float32)
        uy[s:e] = (dy / dn).astype(np.float32)

    blk = spatial_blocks(q_coords, block_km)
    is_train = training_block_mask(blk)
    return {
        "q_coords": q_coords,
        "y_tgt": q_labels,
        "nb_km": nb_km,
        "nb_lab": nb_lab,
        "ux": ux,
        "uy": uy,
        "blk": blk,
        "train_mask": is_train,
        "score_mask": ~is_train,
        "spacing_km": spacing_km,
    }


def block_accuracy_gain(ok_candidate: np.ndarray, ok_baseline: np.ndarray, blocks: np.ndarray) -> dict[str, Any]:
    """How much more often a candidate is right than a baseline, with an honest error bar.

    In   two arrays of right (True) or wrong (False) on the same points, and the block number of every point.
    Out  gain_pts (difference in percentage points), two_se (twice the standard error), significant
         (gain above two_se) and a verdict in words.

    Why by blocks. Neighbouring points are right or wrong together, so counting each point as an independent
    trial makes the error bar far too small. Here a whole 200 km block counts as one unit. Blocks differ in
    size, so the gain is a ratio (sum of differences over sum of points) and the error bar is the usual one
    for such a ratio over clusters.
    """
    diff = (ok_candidate.astype(np.float64) - ok_baseline.astype(np.float64)) * 100.0
    uniq_b, inv = np.unique(blocks, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=diff)
    n_tot = float(len(diff))
    mean_gain = float(diff.mean())
    if len(uniq_b) < 2:
        return {"gain_pts": round(mean_gain, 4), "two_se": 99.0, "significant": False, "verdict": "no clear difference"}
    resid = sums - counts * mean_gain
    var = (len(uniq_b) / (len(uniq_b) - 1.0)) * float((resid * resid).sum()) / (n_tot * n_tot)
    two_se = 2.0 * math.sqrt(max(var, 0.0))
    verdict = "clearly ahead" if mean_gain > two_se else "clearly behind" if mean_gain < -two_se else "no clear difference"
    return {
        "gain_pts": round(mean_gain, 4),
        "two_se": round(two_se, 4),
        "significant": bool(mean_gain > two_se),
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 6. Writing a hand-in zip
# ---------------------------------------------------------------------------


def clamp_onnx_ir(proto: onnx.ModelProto, max_ir: int = 9) -> onnx.ModelProto:
    """Write file format version 9 at most into the model header, and refuse an operator set above 18.

    The exporter may stamp a newer format number although the model uses nothing new, so that number is simply
    lowered. The operator set is different. A model exported for a newer set may use operators in their newer
    form, and writing 18 over it would only hide that. So a set above 18 stops the run. Export with
    opset_version=18 instead.
    """
    proto.ir_version = min(int(proto.ir_version), max_ir)
    for op in proto.opset_import:
        if op.domain in ("", "ai.onnx") and op.version > 18:
            raise ValueError(f"Operator set {op.version} is above 18. Export again with opset_version=18.")
    return proto


def _check_stored_array(tensor: onnx.TensorProto, directory: Path) -> None:
    """An array kept outside model.onnx must sit in one local .data file and fit inside it (the grader's rule)."""
    if not tensor.external_data and tensor.data_location != onnx.TensorProto.EXTERNAL:
        return                                    # the array is inside model.onnx, nothing to check
    entries = {entry.key: entry.value for entry in tensor.external_data}
    if (
        tensor.data_location != onnx.TensorProto.EXTERNAL
        or len(entries) != len(tensor.external_data)
        or set(entries) - {"location", "offset", "length", "checksum"}
    ):
        raise ValueError("Outside weights carry entries the grader does not accept")
    name = entries.get("location", "")
    if not DATA_NAME.fullmatch(name):
        raise ValueError("Outside weights must point to a local .data file")
    path = directory / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != directory.resolve():
        raise ValueError("The outside weights file is missing or outside the folder")
    file_size = path.stat().st_size
    offset = entries.get("offset", "0")
    length = entries.get("length", str(file_size))
    if not (offset.isascii() and offset.isdecimal() and length.isascii() and length.isdecimal()):
        raise ValueError("Offset and length of outside weights must be whole numbers")
    start = int(offset)
    size = int(length) if "length" in entries else file_size - start
    if start > file_size or size < 0 or start + size > file_size:
        raise ValueError("A stored array reaches past the end of its weights file")


def _walk_graph_rules(graph: onnx.GraphProto, directory: Path | None = None) -> None:
    """Raise if a graph, or a graph nested inside one of its nodes, breaks one of the grader's rules.

    With `directory` given, arrays kept outside model.onnx are checked too (the folder the zip was unpacked to).
    """
    if directory is not None:
        for tensor in graph.initializer:
            _check_stored_array(tensor, directory)
    if graph.sparse_initializer:
        raise ValueError("Sparse stored arrays are not allowed")
    for node in graph.node:
        if node.domain not in ("", "ai.onnx"):
            raise ValueError(f"Operator outside the standard set ai.onnx - {node.domain} {node.op_type}")
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                _walk_graph_rules(attr.g, directory)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for child in attr.graphs:
                    _walk_graph_rules(child, directory)
            elif attr.type in (onnx.AttributeProto.TENSOR, onnx.AttributeProto.TENSORS):
                if directory is not None:
                    tensors = [attr.t] if attr.type == onnx.AttributeProto.TENSOR else attr.tensors
                    for tensor in tensors:
                        _check_stored_array(tensor, directory)
            elif attr.type in (onnx.AttributeProto.SPARSE_TENSOR, onnx.AttributeProto.SPARSE_TENSORS):
                raise ValueError("Sparse arrays inside a node are not allowed")


def check_model_rules(proto: onnx.ModelProto, directory: Path | None = None) -> dict[str, int]:
    """The grader's rules for the graph. Raise if one is broken, else return the two version numbers.

    Rules. Only standard ai.onnx operators, also inside nested graphs. No sparse arrays. No model-local
    functions and no training graph. If `directory` is given, outside weights must sit in one local .data file.
    A file that breaks one of these is rejected by the grader before it scores a single point.
    """
    _walk_graph_rules(proto.graph, None if directory is None else Path(directory))
    if proto.functions or proto.training_info:
        raise ValueError("Model-local functions and training graphs are not allowed")
    opset = max((int(op.version) for op in proto.opset_import if op.domain in ("", "ai.onnx")), default=0)
    return {"ir_version": int(proto.ir_version), "opset": opset}


def _single_file_deflate_zip(filename: str, raw_data: bytes, raw_deflate: bytes, crc32: int) -> bytes:
    """Wrap already compressed bytes into a normal zip file with one member.

    Why by hand. Python's zipfile can only compress with zlib. Zopfli makes a smaller stream in the very same
    format (Deflate), but zipfile has no way to take a finished stream. So the three parts of a zip are written
    here directly. A local header, then the data, then the directory and the end record. Any unzip tool reads
    the result as an ordinary zip.
    """
    name_b = filename.encode("ascii")
    dos_time, dos_date = 0, (1 << 5) | 1      # midnight, 1 January 1980 (a zip must carry some valid date)
    lfh = struct.pack(
        "<4sHHHHHIIIHH", b"PK\x03\x04", 20, 0, zipfile.ZIP_DEFLATED, dos_time, dos_date,
        crc32, len(raw_deflate), len(raw_data), len(name_b), 0,
    )
    cd_offset = len(lfh) + len(name_b) + len(raw_deflate)
    cdh = struct.pack(
        "<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", 20, 20, 0, zipfile.ZIP_DEFLATED, dos_time, dos_date,
        crc32, len(raw_deflate), len(raw_data), len(name_b), 0, 0, 0, 0, 0o100644 << 16, 0,
    )
    eocd = struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, 1, 1, len(cdh) + len(name_b), cd_offset, 0)
    return lfh + name_b + raw_deflate + cdh + name_b + eocd


def save_onnx_zip(
    proto: onnx.ModelProto,
    out_zip: str | Path,
    use_zopfli: bool = True,
    zopfli_iters: int = 15,
) -> dict[str, Any]:
    """Check a model that fits in one file and write it as `model.onnx` inside a zip.

    In   the model, the path of the zip, and whether to try zopfli with how many passes.
    Out  a dict with the path, the size in MB (1 MB = 1,000,000 bytes, as the grader counts), the packer that
         won, and a checksum.

    If zopfli is wanted and installed, its stream is wrapped into a zip and unpacked again as a test. If zopfli
    is switched off or not installed, the normal zip compression at its strongest level is used and, in the
    second case, a note is printed. The returned `packer` says which one made the file. Any other zopfli
    failure stops the run, so a larger file can never slip through unnoticed.
    """
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    clamp_onnx_ir(proto, max_ir=9)
    check_model_rules(proto)
    onnx.checker.check_model(proto)

    raw_bytes = proto.SerializeToString()
    if not 0 < len(raw_bytes) <= MAX_MODEL_BYTES:
        raise ValueError("model.onnx must be between 1 byte and 2 GiB")
    best_bytes, packer = None, "zlib_9"

    if use_zopfli:
        try:
            import zopfli.zlib as zopfli_zlib  # type: ignore
        except ImportError:
            print("zopfli is not installed, so the normal zip compression is used (the file is larger)")
        else:
            # zopfli returns a zlib stream. Without its 2 leading and 4 trailing bytes it is plain Deflate.
            z_stream = zopfli_zlib.compress(raw_bytes, numiterations=int(zopfli_iters))
            crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
            cand = _single_file_deflate_zip("model.onnx", raw_bytes, z_stream[2:-4], crc)
            with zipfile.ZipFile(io.BytesIO(cand), "r") as zchk:
                info = zchk.infolist()
                if len(info) != 1 or info[0].compress_type != zipfile.ZIP_DEFLATED or zchk.read("model.onnx") != raw_bytes:
                    raise RuntimeError("The zopfli zip does not give the model back")
            best_bytes, packer = cand, f"zopfli_{zopfli_iters}"

    if best_bytes is None:
        buf_zlib = io.BytesIO()
        with zipfile.ZipFile(buf_zlib, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.writestr("model.onnx", raw_bytes)
        best_bytes = buf_zlib.getvalue()

    out_zip.write_bytes(best_bytes)
    return {
        "zip_path": str(out_zip),
        "size_mb": round(len(best_bytes) / 1_000_000, 4),
        "size_bytes": len(best_bytes),
        "packer": packer,
        "md5": hashlib.md5(best_bytes).hexdigest(),
    }


def export_pytorch_to_zip(
    module: torch.nn.Module,
    out_zip: str | Path,
    use_external_data: bool = False,
    use_zopfli: bool = False,
    zopfli_iters: int = 15,
) -> dict[str, Any]:
    """Turn a PyTorch module (coords [B, 2] in, logits [B, 11] out) into a hand-in zip.

    In   the module, the path of the zip, and two switches.
         use_external_data False puts everything into model.onnx. Right for small models.
         use_external_data True moves every stored array of 1 MB or more into `weights.data` next to
         model.onnx. Needed for models that carry the whole training grid.
    Out  the same kind of dict as save_onnx_zip.

    The batch size is left open (1 to 65,536 rows), because the grader sends batches of 8,192 and a shorter
    last batch. The file format number is lowered to 9 after the export.
    """
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    module = module.cpu().eval()
    dummy = torch.zeros((16, 2), dtype=torch.float32)
    batch_dim = torch.export.Dim("batch", min=1, max=65536)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_onnx = tmp_dir / "raw.onnx"
        torch.onnx.export(
            module,
            (dummy,),
            str(raw_onnx),
            input_names=["coords"],
            output_names=["logits"],
            dynamic_shapes={"coords": {0: batch_dim}},
            opset_version=18,
            dynamo=True,
        )
        proto = onnx.load(str(raw_onnx), load_external_data=True)
        clamp_onnx_ir(proto, max_ir=9)

        if not use_external_data:
            return save_onnx_zip(proto, out_zip, use_zopfli=use_zopfli, zopfli_iters=zopfli_iters)

        ext_dir = tmp_dir / "ext"
        ext_dir.mkdir()
        model_p = ext_dir / "model.onnx"
        onnx.save_model(
            proto,
            str(model_p),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="weights.data",
            size_threshold=1_048_576,
            convert_attribute=False,
        )
        # Read the small header back (without the weights) and run the same checks as for a one-file model.
        hdr = onnx.load(str(model_p), load_external_data=False)
        clamp_onnx_ir(hdr, max_ir=9)
        onnx.save_model(hdr, str(model_p))
        check_model_rules(hdr, directory=ext_dir)
        onnx.checker.check_model(str(model_p))

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.write(model_p, arcname="model.onnx")
            wp = ext_dir / "weights.data"
            if wp.exists():
                zf.write(wp, arcname="weights.data")

    raw_zip = out_zip.read_bytes()
    return {
        "zip_path": str(out_zip),
        "size_mb": round(len(raw_zip) / 1_000_000, 4),
        "size_bytes": len(raw_zip),
        "packer": "zlib_9_external",
        "md5": hashlib.md5(raw_zip).hexdigest(),
    }


# ---------------------------------------------------------------------------
# 7. Checking a hand-in zip the way the grader does
# ---------------------------------------------------------------------------


def _check_zip_layout(zip_path: Path) -> list[str]:
    """The grader's rules for the zip itself. Out the names of its members."""
    if not 0 < zip_path.stat().st_size <= MAX_SUBMISSION_BYTES:
        raise ValueError("The zip is empty or larger than 4 GiB")
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        names = [m.filename for m in members]
        if len(names) not in (1, 2) or len(set(names)) != len(names) or "model.onnx" not in names:
            raise ValueError("The zip must hold model.onnx and at most one .data file")
        total = 0
        for member in members:
            if member.filename != "model.onnx" and not DATA_NAME.fullmatch(member.filename):
                raise ValueError(f"Not allowed in the zip - {member.filename}")
            mode = stat.S_IFMT(member.external_attr >> 16)
            if mode not in (0, stat.S_IFREG) or member.flag_bits & 1:
                raise ValueError("Links, folders and encrypted files are not allowed in the zip")
            if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("Zip members must be stored or deflated")
            limit = MAX_MODEL_BYTES if member.filename == "model.onnx" else MAX_SUBMISSION_BYTES
            total += member.file_size
            if not 0 < member.file_size <= limit or total > MAX_SUBMISSION_BYTES:
                raise ValueError("The unpacked files are too large")
    return names


def _check_session_signature(sess: ort.InferenceSession) -> None:
    """One float32 input `coords` [batch, 2] and one float32 output `logits` [batch, 11], nothing else."""
    inputs, outputs = sess.get_inputs(), sess.get_outputs()
    if (
        len(inputs) != 1
        or inputs[0].name != "coords"
        or inputs[0].type != "tensor(float)"
        or len(inputs[0].shape) != 2
        or inputs[0].shape[1] != 2
    ):
        raise ValueError("The model must take one float32 input named coords with shape [batch, 2]")
    if (
        len(outputs) != 1
        or outputs[0].name != "logits"
        or outputs[0].type != "tensor(float)"
        or len(outputs[0].shape) != 2
        or outputs[0].shape[1] != NUM_CLASSES
    ):
        raise ValueError(f"The model must give one float32 output named logits with shape [batch, {NUM_CLASSES}]")


def _predict_classes(sess: ort.InferenceSession, coords: np.ndarray, n_threads: int = 1) -> np.ndarray:
    """The class the model picks for every point, asked in the grader's batches of 8,192 rows in file order.

    With n_threads above 1 several batches run at the same time on separate cores. Each batch still holds the
    very same rows as in the grader's single pass, so the answers are the same and only the wait is shorter.
    """

    def run(start: int) -> np.ndarray:
        chunk = np.ascontiguousarray(coords[start : start + BATCH_SIZE], dtype=np.float32)
        logits = sess.run(["logits"], {"coords": chunk})[0]
        if logits.shape != (len(chunk), NUM_CLASSES) or not np.isfinite(logits).all():
            raise ValueError(f"Scores must be finite numbers of shape [{len(chunk)}, {NUM_CLASSES}]")
        return logits.argmax(1)

    starts = range(0, len(coords), BATCH_SIZE)
    if n_threads <= 1:
        parts = [run(s) for s in starts]
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            parts = list(pool.map(run, starts))
    return np.concatenate(parts)


def predict_with_zip(zip_path: str | Path, coords_f32: np.ndarray, n_threads: int | None = None) -> np.ndarray:
    """The class a hand-in zip picks for every point, asked through onnxruntime like the grader does.

    In   the zip and coordinates [N, 2]. n_threads None uses all cores.
    Out  int64 [N], the index of the highest score per point.

    Why ask the file and not the network in PyTorch. The file is what gets handed in. Rounding of stored
    numbers and the export can change an answer here and there, so numbers we report should come from the file.
    """
    zip_path = Path(zip_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(tmp_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        n = n_threads if n_threads is not None else (os.cpu_count() or 1)
        pred = _predict_classes(sess, np.asarray(coords_f32, dtype=np.float32), n_threads=max(1, int(n)))
        del sess   # close the model before the temporary folder is removed
    return pred


def verify_submission_zip(
    zip_path: str | Path,
    train_coords_f32: np.ndarray | None = None,
    train_labels: np.ndarray | None = None,
    latency_iters: int = 6,
    label_check_threads: int | None = None,
    timing_coords: np.ndarray | None = None,
) -> dict[str, Any]:
    """Check a hand-in zip against the grader's rules and measure its time on one processor core.

    In   the zip. Optionally all training coordinates and labels, to count wrong training labels. Optionally
         `timing_coords`, real points to time the model on when no training coordinates are passed.
    Out  a dict with size_mb, members of the zip, ir_version, opset, domains, onnxruntime (the version that did
         this check, the grader runs GRADER_ONNXRUNTIME), proj_6m5_cpu_s (processor seconds projected to the
         grader's 6,504,940 points), under_450s_safe, and train_errors (None if not asked).

    Steps
    1. The zip may hold model.onnx and at most one .data file, stored or deflated, within the size limits.
    2. The graph may use only standard operators, no sparse arrays, no local functions, no training graph.
    3. The model opens in onnxruntime with one thread and has the right input and output.
    4. Five hard places (both poles, the date line, the equator, a lonely island) must give finite scores.
    5. Eight of the grader's batches of 8,192 real points, spread over the whole grid, are timed and projected
       to the grader's point count. Real points, because the grader asks land points and a model can be faster
       or slower on open sea. Without any real points one batch of random points is timed `latency_iters`
       times. The time is processor time, which is what the grader limits. The scores of every timed batch
       must be ordinary numbers. They are checked after the clock has stopped, so the check costs no measured
       time.
    6. If asked, every training point is sent through the model and wrong labels are counted. Never a sample,
       because a single wrong label already costs one full point in award 1.
    7. Then every real point that was passed in (training coordinates, or `timing_coords`) is asked once
       more, moved by about 1 km. The grader also asks a million places between the training points and
       rejects a file whose scores there are not ordinary numbers. There are no labels for these places, so
       only the scores are checked.
    Steps 6 and 7 may use several cores (label_check_threads, default all cores). They run after the timing,
    so they cannot disturb it.
    """
    zip_path = Path(zip_path)
    size_mb = zip_path.stat().st_size / 1_000_000
    members = _check_zip_layout(zip_path)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)
        model_path = tmp_dir / "model.onnx"
        proto = onnx.load(str(model_path), load_external_data=False)
        facts = check_model_rules(proto, directory=tmp_dir)
        domains = sorted({n.domain or "ai.onnx" for n in proto.graph.node})
        onnx.checker.check_model(str(model_path))
        del proto

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        _check_session_signature(sess)

        # Poles, date line, equator and a lonely island with no neighbour nearby.
        edge = np.array(
            [[-180.0, -90.0], [180.0, 90.0], [0.0, 0.0], [-168.03337, 53.92613], [179.999, -60.0]],
            dtype=np.float32,
        )
        edge_out = sess.run(["logits"], {"coords": edge})[0]
        if not np.isfinite(edge_out).all() or edge_out.shape != (len(edge), NUM_CLASSES):
            raise ValueError("Scores at the poles, the date line or a lonely island are not finite")

        # Time on one core. Real points if there are any (65,536 of them, spread over the whole grid), else
        # one batch of random points.
        real = train_coords_f32 if train_coords_f32 is not None else timing_coords
        if real is not None:
            sample = np.ascontiguousarray(real[:: max(1, len(real) // 65536)][:65536], dtype=np.float32)
            rounds = 1
        else:
            rng = np.random.default_rng(7)
            sample = np.column_stack(
                (rng.uniform(-180.0, 180.0, BATCH_SIZE), rng.uniform(-60.0, 78.0, BATCH_SIZE))
            ).astype(np.float32)
            rounds = max(1, int(latency_iters))
        timed_out = [sess.run(["logits"], {"coords": sample[:BATCH_SIZE]})[0]]      # warm-up, not timed
        c0 = time.process_time()
        for _ in range(rounds):
            for a in range(0, len(sample), BATCH_SIZE):
                timed_out.append(sess.run(["logits"], {"coords": sample[a : a + BATCH_SIZE]})[0])
        proj_cpu_s = (time.process_time() - c0) / rounds / len(sample) * TOTAL_EVAL_QUERIES
        # The clock has stopped. Now make sure every timed batch gave ordinary numbers.
        for out in timed_out:
            if out.ndim != 2 or out.shape[1] != NUM_CLASSES or not np.isfinite(out).all():
                raise ValueError("Scores of the timing batches are not finite")
        del timed_out

        n_threads = label_check_threads if label_check_threads is not None else (os.cpu_count() or 1)
        n_threads = max(1, int(n_threads))
        train_errors = None
        if train_coords_f32 is not None and train_labels is not None:
            pred = _predict_classes(sess, train_coords_f32, n_threads=n_threads)
            train_errors = int((pred != np.asarray(train_labels)).sum())
        if real is not None:
            # Places between the training points. Every real point once more, moved by about 1 km.
            # _predict_classes raises if any score there is not an ordinary number.
            moved = np.asarray(real, dtype=np.float32) + np.array([0.012, 0.009], dtype=np.float32)
            moved[:, 0] = np.where(moved[:, 0] > 180.0, moved[:, 0] - 360.0, moved[:, 0])
            moved[:, 1] = np.minimum(moved[:, 1], 90.0)
            _predict_classes(sess, moved, n_threads=n_threads)
            del moved

        del sess   # close the model before the temporary folder is removed

    return {
        "size_mb": round(size_mb, 4),
        "members": members,
        "ir_version": facts["ir_version"],
        "opset": facts["opset"],
        "domains": domains,
        "onnxruntime": ort.__version__,
        "proj_6m5_cpu_s": round(proj_cpu_s, 1),
        "under_450s_safe": bool(proj_cpu_s < CPU_SAFE_S),
        "train_errors": train_errors,
    }
