"""Local GPU HTTP daemon for 3D Slicer semi-automatic ST/GT tendon 3D propagation.

Runs on http://127.0.0.1:8001 (alongside MONAI Label on port 8000 without conflict).
Keeps SAM2.1-Small (1024x1024) preloaded on GPU and caches last volume's logits so
threshold adjustments in 3D Slicer update in <0.1s.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import urllib.request
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore", category=UserWarning)

SERVER_DIR = Path(__file__).resolve().parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import sam2.sam2_video_predictor as svp
from sam2.build_sam import build_sam2_video_predictor

from engine import (
    compute_roi_box,
    decode_predictions_from_logits,
    init_state_from_volume_roi,
    mask_to_box_and_center,
)

svp.tqdm = lambda iterable, **kwargs: iterable

SAM2_SMALL_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"
_LOCK = threading.Lock()
_PREDICTOR = None
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Pascal consumer/mining GPUs (sm_61, e.g. P104-100 / GTX 1080) have 1:64 FP16 throughput,
# so FP32 (autocast disabled) is ~20x faster than FP16 on sm<70!
if _DEVICE == "cuda":
    _cc_major, _cc_minor = torch.cuda.get_device_capability(0)
    if _cc_major >= 8:
        _AMP_DTYPE = torch.bfloat16
    elif _cc_major == 7:
        _AMP_DTYPE = torch.float16
    else:
        _AMP_DTYPE = None  # Pure FP32 for Pascal sm_61
else:
    _AMP_DTYPE = None
_CKPT_DIR = Path(os.environ.get("SAM2_CKPT_DIR", str(SERVER_DIR / "checkpoints")))
_LOGIT_CACHE: dict[str, dict] = {}


def ensure_checkpoint(ckpt_dir: Path | None = None) -> Path:
    target_dir = ckpt_dir or _CKPT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    ckpt = target_dir / "sam2.1_hiera_small.pt"
    if not ckpt.exists():
        print(f"Downloading {SAM2_SMALL_URL} -> {ckpt} ...", flush=True)
        urllib.request.urlretrieve(SAM2_SMALL_URL, ckpt)
    return ckpt


def get_predictor():
    global _PREDICTOR
    if _PREDICTOR is None:
        ckpt = ensure_checkpoint()
        print(f"Loading SAM2.1-Small (1024x1024) on {_DEVICE}...", flush=True)
        _PREDICTOR = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_s.yaml",
            str(ckpt),
            device=_DEVICE,
        )
        print("SAM2.1-Small ready on GPU!", flush=True)
    return _PREDICTOR


def compute_telemetry(pred_yxz: np.ndarray, spacing_xyz: tuple[float, float, float]) -> dict:
    """Compute cross-sectional areas and geometric 4xST graft diameter in mm."""
    px_area = float(spacing_xyz[0] * spacing_xyz[1])
    out = {}
    for cid, name in [(1, "ST"), (2, "GT")]:
        areas = (pred_yxz == cid).sum(axis=(0, 1)) * px_area
        active = areas > 0
        if active.any():
            mean_area = float(np.mean(areas[active]))
            med_area = float(np.median(areas[active]))
            d_4x = 2.0 * math.sqrt(4.0 * mean_area / math.pi)
            out[name] = {
                "active_slices": int(active.sum()),
                "mean_area_mm2": round(mean_area, 2),
                "median_area_mm2": round(med_area, 2),
                "diam_4x_mm": round(d_4x, 2),
            }
        else:
            out[name] = {"active_slices": 0, "mean_area_mm2": 0.0, "median_area_mm2": 0.0, "diam_4x_mm": 0.0}
    return out


@torch.inference_mode()
def propagate_from_user_slices(
    vol_yxz: np.ndarray,
    prompt_yxz: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    prompt_type: str = "mask",
    thresh_st: float = 3.0,
    thresh_gt: float = 3.5,
    preserve_anchors: bool = True,
) -> tuple[np.ndarray, dict]:
    """Propagate 1..N user-annotated slices across the entire 3D volume.

    Args:
        vol_yxz: float32 array shaped (H=Y, W=X, Z)
        prompt_yxz: uint8 array shaped (H=Y, W=X, Z) with user annotations (1=ST, 2=GT) ONLY on anchor slices
        spacing_xyz: (dx, dy, dz) in mm
        prompt_type: 'mask' (contour painted) or 'box' (bounding box of painted strokes)
        thresh_st: calibrated logit threshold for ST (default 3.0 for mask, 5.0 for box)
        thresh_gt: calibrated logit threshold for GT (default 3.5 for mask, 5.0 for box)
        preserve_anchors: keep exact user-drawn pixels on anchor slices
    """
    t0 = time.perf_counter()
    anchors: dict[int, list[int]] = {}
    all_boxes = []
    prompts_info: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = {1: [], 2: []}
    anchor_centroids: dict[int, dict[int, tuple[float, float]]] = {1: {}, 2: {}}

    for c in (1, 2):
        z_list = [int(z) for z in np.where((prompt_yxz == c).any(axis=(0, 1)))[0]]
        if not z_list:
            continue
        anchors[c] = z_list
        for z in z_list:
            m2d = prompt_yxz[:, :, z] == c
            box, pt = mask_to_box_and_center(m2d)
            all_boxes.append(box)
            prompts_info[c].append((z, box, pt, m2d))
            anchor_centroids[c][z] = (float(pt[0, 0]), float(pt[0, 1]))

    if not all_boxes:
        raise ValueError("Не найдено ни одного размеченного среза ST или GT. Разметьте хотя бы 1 срез в Segment Editor.")

    roi = compute_roi_box(vol_yxz.shape, all_boxes, min_crop_size=288, margin=110)

    # Hash (vol_stats + prompt_yxz + prompt_type + roi) so threshold tweaks skip GPU re-propagation!
    h = hashlib.sha1()
    h.update(str(vol_yxz.shape).encode())
    h.update(vol_yxz[::8, ::8, :].tobytes())
    h.update(prompt_yxz.tobytes())
    h.update(f"{prompt_type}:{roi}".encode())
    cache_key = h.hexdigest()

    cache_hit = cache_key in _LOGIT_CACHE
    if cache_hit:
        logits_roi = _LOGIT_CACHE[cache_key]["logits_roi"]
    else:
        predictor = get_predictor()
        x0, y0, x1, y1 = roi
        roi_h, roi_w = y1 - y0, x1 - x0
        num_z = vol_yxz.shape[2]

        amp_ctx = (
            torch.autocast("cuda", dtype=_AMP_DTYPE)
            if (_DEVICE == "cuda" and _AMP_DTYPE is not None)
            else torch.autocast("cpu", enabled=False)
        )
        with amp_ctx:
            state = init_state_from_volume_roi(predictor, vol_yxz, roi)
            for c, plist in prompts_info.items():
                for z, box, pt, m2d in plist:
                    roi_box = box - np.array([x0, y0, x0, y0], dtype=np.float32)
                    if prompt_type == "mask":
                        roi_mask = m2d[y0:y1, x0:x1].astype(np.float32)
                        predictor.add_new_mask(inference_state=state, frame_idx=z, obj_id=c, mask=roi_mask)
                    else:
                        predictor.add_new_points_or_box(inference_state=state, frame_idx=z, obj_id=c, box=roi_box)

            logits_roi = {c: np.full((roi_h, roi_w, num_z), -20.0, dtype=np.float16) for c in anchors}
            all_anchor_zs = [z for zs in anchors.values() for z in zs]
            start_fwd = min(all_anchor_zs)
            start_bwd = max(all_anchor_zs)

            for out_z, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state, start_frame_idx=start_fwd, reverse=False):
                for i, obj_id in enumerate(out_obj_ids):
                    logits_roi[int(obj_id)][:, :, out_z] = out_mask_logits[i, 0].float().cpu().numpy().astype(np.float16)

            for out_z, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state, start_frame_idx=start_bwd, reverse=True):
                for i, obj_id in enumerate(out_obj_ids):
                    oid = int(obj_id)
                    arr = out_mask_logits[i, 0].float().cpu().numpy().astype(np.float16)
                    if out_z < start_fwd or logits_roi[oid][:, :, out_z].max() <= -19.0:
                        logits_roi[oid][:, :, out_z] = arr
                    elif start_fwd < out_z < start_bwd:
                        logits_roi[oid][:, :, out_z] = 0.5 * (logits_roi[oid][:, :, out_z] + arr)

            del state
            gc.collect()
            if _DEVICE == "cuda":
                torch.cuda.empty_cache()

        # Keep only most recent 1 volume in cache to stay lightweight on low-RAM home servers
        _LOGIT_CACHE.clear()
        _LOGIT_CACHE[cache_key] = {"logits_roi": logits_roi}

    pred_yxz = decode_predictions_from_logits(
        vol_yxz.shape,
        logits_roi,
        roi,
        anchor_centroids,
        thresh_st=thresh_st,
        thresh_gt=thresh_gt,
    )

    if preserve_anchors:
        for c, z_list in anchors.items():
            for z in z_list:
                # Clear class `c` on anchor slice `z` and restore exact user contour
                pred_yxz[:, :, z][pred_yxz[:, :, z] == c] = 0
                pred_yxz[:, :, z][prompt_yxz[:, :, z] == c] = c

    elapsed = time.perf_counter() - t0
    meta = {
        "elapsed_sec": round(elapsed, 3),
        "cache_hit": cache_hit,
        "device": _DEVICE,
        "roi": list(roi),
        "anchors": { ("ST" if k == 1 else "GT"): v for k, v in anchors.items() },
        "telemetry": compute_telemetry(pred_yxz, spacing_xyz),
    }
    return pred_yxz, meta


class SAM2RequestHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] " + (fmt % args), flush=True)

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": "sam2.1_hiera_small_1024_roi",
                    "device": _DEVICE,
                    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                    "loaded": _PREDICTOR is not None,
                },
            )
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/propagate_npz":
            self._send_json(404, {"error": "Unknown endpoint"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            npz = np.load(io.BytesIO(raw), allow_pickle=False)

            # Slicer arrays arrive in (Z, Y, X) order -> transpose to (Y, X, Z)
            vol_zyx = npz["vol"].astype(np.float32)
            prompt_zyx = npz["prompt"].astype(np.uint8)
            spacing_xyz = tuple(float(x) for x in npz["spacing_xyz"])
            cfg = json.loads(str(npz["config_json"]))

            vol_yxz = np.transpose(vol_zyx, (1, 2, 0))
            prompt_yxz = np.transpose(prompt_zyx, (1, 2, 0))

            with _LOCK:
                pred_yxz, meta = propagate_from_user_slices(
                    vol_yxz=vol_yxz,
                    prompt_yxz=prompt_yxz,
                    spacing_xyz=spacing_xyz,
                    prompt_type=cfg.get("prompt_type", "mask"),
                    thresh_st=float(cfg.get("thresh_st", 3.0)),
                    thresh_gt=float(cfg.get("thresh_gt", 3.5)),
                    preserve_anchors=bool(cfg.get("preserve_anchors", True)),
                )

            pred_zyx = np.transpose(pred_yxz, (2, 0, 1)).astype(np.uint8)
            out_buf = io.BytesIO()
            np.savez_compressed(
                out_buf,
                pred=pred_zyx,
                meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
            )
            resp_bytes = out_buf.getvalue()

            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)
        except Exception as exc:
            traceback.print_exc()
            self._send_json(400, {"error": str(exc)})


def main() -> None:
    global _CKPT_DIR
    parser = argparse.ArgumentParser(description="Start SAM2.1-Small GPU server for 3D Slicer.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--ckpt-dir", type=Path, default=_CKPT_DIR)
    args = parser.parse_args()

    _CKPT_DIR = args.ckpt_dir
    get_predictor()
    server = HTTPServer((args.host, args.port), SAM2RequestHandler)
    print("============================================================", flush=True)
    print(f" KOLENI SAM2.1-Small 3D Slicer Server running on http://{args.host}:{args.port}", flush=True)
    print(f" Device: {_DEVICE} | AMP dtype: {_AMP_DTYPE} | Checkpoints: {_CKPT_DIR}", flush=True)
    print("============================================================", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
