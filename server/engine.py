"""Optimized GPU-direct MedSAM2 3D engine for knee tendon (ST/GT) segmentation.

Key improvements over naive SAM2 video inference:
1. Canonical RAS+ NIfTI alignment (`nib.as_closest_canonical`) fixing LAS-vs-LAI Z-inversion.
2. Official medical `MedSAM2_latest.pt` weights.
3. Direct float32 -> GPU bilinear tensor pipeline (zero uint8/JPEG compression artifacts, ~3x faster).
4. Anatomical ROI zoom crop around the prompt trajectory + ROI-local MRI percentile windowing.
5. Fast ROI-scoped 3D trajectory connected-component filtering.
6. Calibrated per-class logit thresholds and support for 1-slice or 3-slice box/point/mask prompts.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label as cc_label
import torch
import torch.nn.functional as F


IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)


def load_canonical_pair(scan_path: Path, label_path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], nib.Nifti1Image]:
    """Load scan and label reoriented to canonical RAS+ voxel space so axes and spacing match 1:1."""
    sn_can = nib.as_closest_canonical(nib.load(str(scan_path)))
    ln_can = nib.as_closest_canonical(nib.load(str(label_path)))
    vol = sn_can.get_fdata(dtype=np.float32)
    ref_vol = np.asarray(ln_can.dataobj).astype(np.int32)
    if vol.shape != ref_vol.shape:
        raise ValueError(f"Canonical shape mismatch for {scan_path.name}: {vol.shape} vs {ref_vol.shape}")
    spacing = tuple(float(abs(z)) for z in sn_can.header.get_zooms()[:3])
    return vol, ref_vol, spacing, sn_can


def load_medsam2_predictor(ckpt_path: Path, cfg_name: str = "configs/sam2.1/sam2.1_hiera_t.yaml", device: str = "cuda"):
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(cfg_name, str(ckpt_path), device=device)


def compute_roi_box(
    vol_shape: tuple[int, int, int],
    boxes_list: list[np.ndarray],
    min_crop_size: int = 288,
    margin: int = 72,
) -> tuple[int, int, int, int]:
    """Compute square/clamped [x0, y0, x1, y1] ROI covering all prompt boxes with safety margin."""
    h, w, _ = vol_shape
    all_boxes = np.stack(boxes_list, axis=0)
    xmin = float(all_boxes[:, 0].min()) - margin
    ymin = float(all_boxes[:, 1].min()) - margin
    xmax = float(all_boxes[:, 2].max()) + margin
    ymax = float(all_boxes[:, 3].max()) + margin

    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    side = int(max(xmax - xmin, ymax - ymin, min_crop_size))
    side = min(side, min(h, w))

    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x0 = max(0, min(w - side, x0))
    y0 = max(0, min(h - side, y0))
    return x0, y0, x0 + side, y0 + side


@torch.inference_mode()
def init_state_from_volume_roi(
    predictor,
    vol: np.ndarray,
    roi: tuple[int, int, int, int],
    p_low: float = 0.5,
    p_high: float = 99.5,
) -> dict:
    """Build SAM2 inference_state directly from float32 MRI ROI volume on GPU (no JPEG files)."""
    x0, y0, x1, y1 = roi
    roi_vol = vol[y0:y1, x0:x1, :].astype(np.float32)
    roi_h, roi_w, num_frames = roi_vol.shape

    lo = np.percentile(roi_vol, p_low, axis=(0, 1), keepdims=True)
    hi = np.percentile(roi_vol, p_high, axis=(0, 1), keepdims=True)
    denom = np.where((hi - lo) > 1e-6, hi - lo, 1.0)
    norm = np.clip((roi_vol - lo) / denom, 0.0, 1.0)

    device = predictor.device
    image_size = predictor.image_size

    frames_t = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(1).to(device=device, dtype=torch.float32)
    resized = F.interpolate(frames_t, size=(image_size, image_size), mode="bilinear", align_corners=False)
    images = resized.repeat(1, 3, 1, 1)

    mean = torch.tensor(IMG_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMG_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    images = (images - mean) / std

    inference_state = {
        "images": images,
        "num_frames": num_frames,
        "offload_video_to_cpu": False,
        "offload_state_to_cpu": False,
        "video_height": roi_h,
        "video_width": roi_w,
        "device": device,
        "storage_device": device,
        "point_inputs_per_obj": {},
        "mask_inputs_per_obj": {},
        "cached_features": {},
        "constants": {},
        "obj_id_to_idx": OrderedDict(),
        "obj_idx_to_id": OrderedDict(),
        "obj_ids": [],
        "output_dict_per_obj": {},
        "temp_output_dict_per_obj": {},
        "frames_tracked_per_obj": {},
    }
    # Batch-precompute ViT backbone features with shared static 2D vision_pos_enc.
    # Use bs=2 on <=9 GB GPUs (e.g. Pascal P104-100 8 GB) to stay well within VRAM limits.
    bs = 4
    if torch.cuda.is_available() and device.type == "cuda":
        total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if total_vram_gb <= 9.0:
            bs = 2
    shared_pos_enc = None
    for b0 in range(0, num_frames, bs):
        b1 = min(num_frames, b0 + bs)
        batch_imgs = images[b0:b1].float()
        b_out = predictor.forward_image(batch_imgs)
        if shared_pos_enc is None:
            shared_pos_enc = [t[0:1].clone() for t in b_out["vision_pos_enc"]]
        for f in range(b1 - b0):
            f_out = {
                "backbone_fpn": [t[f : f + 1].clone() for t in b_out["backbone_fpn"]],
                "vision_pos_enc": shared_pos_enc,
            }
            inference_state["cached_features"][b0 + f] = (batch_imgs[f : f + 1], f_out)
        del b_out
    return inference_state


def extract_anchor_slices(ref_vol: np.ndarray, mode: str = "1slice") -> dict[int, list[int]]:
    """Select realistic clinician prompt slice(s) per class: '1slice' (mid) or '3slice' (15%, 50%, 85%)."""
    anchors: dict[int, list[int]] = {}
    for c in (1, 2):
        active_z = np.where((ref_vol == c).sum(axis=(0, 1)) > 0)[0]
        if len(active_z) == 0:
            continue
        if mode == "1slice" or len(active_z) < 3:
            anchors[c] = [int(active_z[len(active_z) // 2])]
        elif mode == "3slice":
            idxs = [
                int(active_z[max(0, int(round(0.15 * (len(active_z) - 1))))]),
                int(active_z[len(active_z) // 2]),
                int(active_z[min(len(active_z) - 1, int(round(0.85 * (len(active_z) - 1))))]),
            ]
            anchors[c] = sorted(list(set(idxs)))
        else:
            raise ValueError(f"Unknown anchor mode: {mode}")
    return anchors


def mask_to_box_and_center(mask_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ([xmin, ymin, xmax, ymax], [cx, cy] interior peak point) in (col=x, row=y)."""
    ys, xs = np.where(mask_2d)
    box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
    dt = distance_transform_edt(mask_2d)
    py, px = np.unravel_index(int(np.argmax(dt)), mask_2d.shape)
    pt = np.array([[float(px), float(py)]], dtype=np.float32)
    return box, pt


def clean_3d_component_trajectory_roi(mask_roi: np.ndarray, anchor_centroids_roi: dict[int, tuple[float, float]]) -> np.ndarray:
    """Fast ROI-scoped connected-component tracking outward from anchor slices."""
    cleaned = np.zeros_like(mask_roi, dtype=bool)
    if not anchor_centroids_roi or not mask_roi.any():
        return cleaned

    # Further crop to tight 2D bounding box of non-zero foreground inside ROI for speed.
    ys_all, xs_all, _ = np.where(mask_roi)
    by0, by1 = max(0, int(ys_all.min()) - 1), min(mask_roi.shape[0], int(ys_all.max()) + 2)
    bx0, bx1 = max(0, int(xs_all.min()) - 1), min(mask_roi.shape[1], int(xs_all.max()) + 2)
    sub = mask_roi[by0:by1, bx0:bx1, :]

    num_z = sub.shape[2]
    anchor_zs = sorted(anchor_centroids_roi.keys())
    known_xy: dict[int, tuple[float, float]] = {
        z: (xy[0] - bx0, xy[1] - by0) for z, xy in anchor_centroids_roi.items()
    }

    order = sorted(range(num_z), key=lambda z: min(abs(z - az) for az in anchor_zs))
    for z in order:
        sl = sub[:, :, z]
        if not sl.any():
            continue
        sl = binary_fill_holes(sl)
        labeled, n_cc = cc_label(sl)
        if n_cc == 0:
            continue
        nearest_z = min(known_xy.keys(), key=lambda kz: abs(z - kz))
        ref_x, ref_y = known_xy[nearest_z]

        best_cc = None
        best_score = float("inf")
        max_jump = 35.0 + 18.0 * abs(z - nearest_z)
        for cc_id in range(1, n_cc + 1):
            ys, xs = np.where(labeled == cc_id)
            if len(xs) < 2:
                continue
            cx, cy = float(xs.mean()), float(ys.mean())
            dist = float(np.hypot(cx - ref_x, cy - ref_y))
            if dist <= max_jump and dist < best_score:
                best_score = dist
                best_cc = (cc_id, cx, cy)

        if best_cc is not None:
            cc_id, cx, cy = best_cc
            cleaned[by0:by1, bx0:bx1, z][labeled == cc_id] = True
            known_xy[z] = (cx, cy)

    return cleaned


@torch.inference_mode()
def run_volume_logits(
    predictor,
    vol: np.ndarray,
    ref_vol: np.ndarray,
    anchor_mode: str = "1slice",
    prompt_type: str = "box_point",
    use_roi_zoom: bool = True,
    min_crop_size: int = 288,
) -> tuple[dict[int, np.ndarray], dict[int, list[int]], tuple[int, int, int, int], dict[int, dict[int, tuple[float, float]]]]:
    """Run MedSAM2 propagation and return raw float16 ROI logits per class."""
    anchors = extract_anchor_slices(ref_vol, mode=anchor_mode)
    if not anchors:
        return {}, {}, (0, 0, vol.shape[1], vol.shape[0]), {}

    all_boxes = []
    prompts_info: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = {1: [], 2: []}
    anchor_centroids: dict[int, dict[int, tuple[float, float]]] = {1: {}, 2: {}}

    for c, z_list in anchors.items():
        for z in z_list:
            m2d = ref_vol[:, :, z] == c
            if not m2d.any():
                continue
            box, pt = mask_to_box_and_center(m2d)
            all_boxes.append(box)
            prompts_info[c].append((z, box, pt, m2d))
            anchor_centroids[c][z] = (float(pt[0, 0]), float(pt[0, 1]))

    if use_roi_zoom:
        min_crop = 240 if anchor_mode == "3slice" else min_crop_size
        roi = compute_roi_box(vol.shape, all_boxes, min_crop_size=min_crop, margin=80)
    else:
        roi = (0, 0, vol.shape[1], vol.shape[0])

    x0, y0, x1, y1 = roi
    roi_h, roi_w = y1 - y0, x1 - x0
    num_z = vol.shape[2]
    device = str(predictor.device).split(":")[0]

    with torch.autocast(device, dtype=torch.bfloat16 if device == "cuda" else torch.float32):
        state = init_state_from_volume_roi(predictor, vol, roi)

        for c, plist in prompts_info.items():
            for z, box, pt, m2d in plist:
                roi_box = box - np.array([x0, y0, x0, y0], dtype=np.float32)
                roi_pt = pt - np.array([[x0, y0]], dtype=np.float32)
                if prompt_type == "mask":
                    roi_mask = m2d[y0:y1, x0:x1].astype(np.float32)
                    predictor.add_new_mask(inference_state=state, frame_idx=z, obj_id=c, mask=roi_mask)
                elif prompt_type == "box_point":
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=z,
                        obj_id=c,
                        points=roi_pt,
                        labels=np.array([1], dtype=np.int32),
                        box=roi_box,
                    )
                else:
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=z,
                        obj_id=c,
                        box=roi_box,
                    )

        logits_roi = {
            c: np.full((roi_h, roi_w, num_z), -20.0, dtype=np.float16)
            for c in anchors.keys()
        }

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

    return logits_roi, anchors, roi, anchor_centroids


def decode_predictions_from_logits(
    vol_shape: tuple[int, int, int],
    logits_roi: dict[int, np.ndarray],
    roi: tuple[int, int, int, int],
    anchor_centroids: dict[int, dict[int, tuple[float, float]]],
    thresh_st: float = 0.0,
    thresh_gt: float = 0.0,
) -> np.ndarray:
    """Fast ROI-scoped binary mask decoding + calibrated logit thresholds + CC trajectory cleanup."""
    x0, y0, x1, y1 = roi
    roi_h, roi_w = y1 - y0, x1 - x0
    num_z = vol_shape[2]
    pred_roi = np.zeros((roi_h, roi_w, num_z), dtype=np.uint8)
    thresholds = {1: thresh_st, 2: thresh_gt}

    masks_roi = {}
    margins_roi = {}
    for c, l_roi in logits_roi.items():
        thr = thresholds.get(c, 0.0)
        ac_roi = {z: (xy[0] - x0, xy[1] - y0) for z, xy in anchor_centroids.get(c, {}).items()}
        masks_roi[c] = clean_3d_component_trajectory_roi(l_roi > thr, ac_roi)
        margins_roi[c] = l_roi.astype(np.float32) - thr

    if 1 in masks_roi and 2 in masks_roi:
        only1 = masks_roi[1] & (~masks_roi[2])
        only2 = masks_roi[2] & (~masks_roi[1])
        both = masks_roi[1] & masks_roi[2]
        pred_roi[only1] = 1
        pred_roi[only2] = 2
        pred_roi[both & (margins_roi[1] >= margins_roi[2])] = 1
        pred_roi[both & (margins_roi[2] > margins_roi[1])] = 2
    else:
        for c, m in masks_roi.items():
            pred_roi[m] = c

    pred_vol = np.zeros(vol_shape, dtype=np.uint8)
    pred_vol[y0:y1, x0:x1, :] = pred_roi
    return pred_vol
