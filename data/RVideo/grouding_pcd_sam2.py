# Get One frame's pcd, ervey pcd joint save
#
#   use GroudingDINO to detect two objects (hand + target object)
#   use SAM2 (image predictor) to convert bbox -> mask
#   backproject depth to point cloud
#   split hand into 2-jaw gripper-like contact points
#   save pcd.npy and visualization
#
#   This is a debug file (non-invasive).

import os
import json
import cv2
import numpy as np
from pathlib import Path

# =========================
#  (NEW) SAM2 imports (robust)
# =========================
def build_sam2_image_predictor(model_cfg: str, ckpt: str, device: str = "cuda"):
    """
    Try to build SAM2 ImagePredictor across common repo layouts.
    You may need to adjust imports depending on your sam2 installation.
    """
    try:
        from sam2.build_sam import build_sam2  # type: ignore
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
        model = build_sam2(model_cfg, ckpt, device=device)
        predictor = SAM2ImagePredictor(model)
        return predictor
    except Exception:
        # fallback (some forks don't accept device in build_sam2)
        from sam2.build_sam import build_sam2  # type: ignore
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
        model = build_sam2(model_cfg, ckpt)
        predictor = SAM2ImagePredictor(model)
        return predictor


# =========================
#  Utils: bbox -> mask
# =========================
def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.array(x)

def boxes_to_xyxy_pixel(boxes, W, H):
    """
    Robust-ish conversion:
    - If values in [0,1] -> assume normalized (xyxy or cxcywh)
    - If not -> assume pixel
    - If format seems cxcywh (w/h positive and x2<x1 often) -> convert
    """
    b = _to_numpy(boxes).astype(np.float32)
    b = b.reshape(-1, 4)

    normalized = (np.max(b) <= 1.5)
    if normalized:
        bb = b.copy()
        if np.any(bb[:, 2] < bb[:, 0]) or np.any(bb[:, 3] < bb[:, 1]):
            cx, cy, w, h = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]
            x1 = (cx - w / 2) * W
            y1 = (cy - h / 2) * H
            x2 = (cx + w / 2) * W
            y2 = (cy + h / 2) * H
        else:
            x1 = bb[:, 0] * W
            y1 = bb[:, 1] * H
            x2 = bb[:, 2] * W
            y2 = bb[:, 3] * H
    else:
        bb = b
        if np.any(bb[:, 2] < bb[:, 0]) or np.any(bb[:, 3] < bb[:, 1]):
            cx, cy, w, h = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]
            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2
        else:
            x1, y1, x2, y2 = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]

    xyxy = np.stack([x1, y1, x2, y2], axis=1)
    xyxy[:, 0] = np.clip(xyxy[:, 0], 0, W - 1)
    xyxy[:, 2] = np.clip(xyxy[:, 2], 0, W - 1)
    xyxy[:, 1] = np.clip(xyxy[:, 1], 0, H - 1)
    xyxy[:, 3] = np.clip(xyxy[:, 3], 0, H - 1)

    x1 = np.minimum(xyxy[:, 0], xyxy[:, 2])
    x2 = np.maximum(xyxy[:, 0], xyxy[:, 2])
    y1 = np.minimum(xyxy[:, 1], xyxy[:, 3])
    y2 = np.maximum(xyxy[:, 1], xyxy[:, 3])
    return np.stack([x1, y1, x2, y2], axis=1).astype(np.int32)

def bbox_mask(H, W, xyxy):
    x1, y1, x2, y2 = map(int, xyxy)
    m = np.zeros((H, W), dtype=np.bool_)
    m[y1:y2+1, x1:x2+1] = True
    return m


# =========================
#  Utils: intrinsics
# =========================
def try_load_intrinsics(depth_path):
    dp = Path(depth_path)
    candidates = []
    for p in [dp.parent, dp.parent.parent, dp.parent.parent.parent, dp.parent.parent.parent.parent]:
        candidates += [
            p / "intrinsics.json",
            p / "intrin.json",
            p / "intrinsics.txt",
            p / "intrin.txt",
            p / "K.txt",
            p / "cam_K.txt",
            p / "camera_intrinsics.json",
        ]
    for f in candidates:
        if f.exists():
            if f.suffix == ".json":
                j = json.load(open(f, "r"))
                if "fx" in j:
                    return float(j["fx"]), float(j["fy"]), float(j["cx"]), float(j["cy"])
                if "K" in j:
                    K = np.array(j["K"], dtype=np.float32)
                    return float(K[0,0]), float(K[1,1]), float(K[0,2]), float(K[1,2])
            else:
                txt = open(f, "r").read().strip().split()
                vals = list(map(float, txt))
                if len(vals) >= 9:
                    K = np.array(vals[:9], dtype=np.float32).reshape(3,3)
                    return float(K[0,0]), float(K[1,1]), float(K[0,2]), float(K[1,2])
    return None


# =========================
#  Backproject: mask pixels -> xyzrgb
# =========================
def backproject_mask_to_points(rgb, depth, mask, fx, fy, cx, cy, depth_scale=1000.0, stride=1):
    ys, xs = np.where(mask)
    if stride > 1:
        sel = np.arange(0, len(xs), stride)
        xs, ys = xs[sel], ys[sel]

    z = depth[ys, xs].astype(np.float32)
    valid = z > 0
    xs, ys, z = xs[valid], ys[valid], z[valid]
    z = z / float(depth_scale)

    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    pts = np.stack([x, y, z], axis=1).astype(np.float32)

    col = rgb[ys, xs, :].astype(np.float32) / 255.0
    return pts, col


# =========================
#  Gripper segmentation (indices)
# =========================
def min_dist_hand_to_obj(hand_xyz, obj_xyz):
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(obj_xyz)
        d, _ = tree.query(hand_xyz, k=1, workers=-1)
        return d.astype(np.float32)
    except Exception:
        out = np.empty((hand_xyz.shape[0],), dtype=np.float32)
        chunk = 2048
        for i in range(0, hand_xyz.shape[0], chunk):
            a = hand_xyz[i:i+chunk]
            d2 = np.sum((a[:, None, :] - obj_xyz[None, :, :])**2, axis=-1)
            out[i:i+chunk] = np.sqrt(np.min(d2, axis=1))
        return out

def segment_hand_as_gripper_idx(hand_xyz, obj_xyz, tau="quantile:0.10", min_pts_per_jaw=80):
    d = min_dist_hand_to_obj(hand_xyz, obj_xyz)
    if isinstance(tau, str) and tau.startswith("quantile:"):
        q = float(tau.split(":")[1])
        thr = float(np.quantile(d, q))
    else:
        thr = float(tau)

    idxC = np.where(d <= thr)[0]
    if idxC.shape[0] < 2 * min_pts_per_jaw:
        thr2 = float(np.quantile(d, 0.20))
        idxC = np.where(d <= thr2)[0]
        thr = thr2

    if idxC.shape[0] == 0:
        return idxC, idxC, idxC, {"status":"no_contact", "contact_threshold":thr}

    C = hand_xyz[idxC]
    mu = C.mean(axis=0, keepdims=True)
    X = C - mu
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    u1 = vt[0]
    s = X @ u1
    idxA_local = np.where(s >= 0)[0]
    idxB_local = np.where(s < 0)[0]

    if idxA_local.shape[0] < min_pts_per_jaw or idxB_local.shape[0] < min_pts_per_jaw:
        rng = np.random.default_rng(0)
        sub = rng.choice(C.shape[0], size=min(512, C.shape[0]), replace=False)
        Cs = C[sub]
        d2 = np.sum((Cs[:, None, :] - Cs[None, :, :])**2, axis=-1)
        i, j = np.unravel_index(np.argmax(d2), d2.shape)
        c1, c2 = Cs[i], Cs[j]
        g = c1 - c2
        g = g / (np.linalg.norm(g) + 1e-9)
        mid = 0.5 * (c1 + c2)
        s2 = (C - mid) @ g
        idxA_local = np.where(s2 >= 0)[0]
        idxB_local = np.where(s2 < 0)[0]

    idxA = idxC[idxA_local]
    idxB = idxC[idxB_local]
    meta = {
        "status": "ok",
        "contact_threshold": thr,
        "contact_points": int(idxC.shape[0]),
        "jawA": int(idxA.shape[0]),
        "jawB": int(idxB.shape[0]),
    }
    return idxC, idxA, idxB, meta


# =========================
#  Noise filter in 3D
# =========================
def keep_largest_cluster(xyz, rgb=None, label=None, jaw_id=None, eps=0.02, min_points=30):
    import open3d as o3d
    if xyz.shape[0] == 0:
        return xyz, rgb, label, jaw_id

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    cluster_ids = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    if cluster_ids.max() < 0:
        return xyz, rgb, label, jaw_id

    valid = cluster_ids >= 0
    counts = np.bincount(cluster_ids[valid])
    largest = counts.argmax()
    keep = (cluster_ids == largest)

    xyz2 = xyz[keep]
    rgb2 = rgb[keep] if rgb is not None else None
    label2 = label[keep] if label is not None else None
    jaw2 = jaw_id[keep] if jaw_id is not None else None
    return xyz2, rgb2, label2, jaw2

def remove_statistical_outliers(xyz, rgb=None, label=None, jaw_id=None, nb_neighbors=30, std_ratio=2.0):
    import open3d as o3d
    if xyz.shape[0] == 0:
        return xyz, rgb, label, jaw_id

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    if rgb is not None:
        pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64))

    pcd2, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    ind = np.array(ind, dtype=np.int64)

    xyz2 = xyz[ind]
    rgb2 = rgb[ind] if rgb is not None else None
    label2 = label[ind] if label is not None else None
    jaw2 = jaw_id[ind] if jaw_id is not None else None
    return xyz2, rgb2, label2, jaw2


# =========================
#  Save + visualize
# =========================
def save_pcd_npy(save_fp, xyz, rgb, label, jaw_id):
    save_fp = Path(save_fp)
    save_fp.mkdir(parents=True, exist_ok=True)
    out = np.concatenate([
        xyz.astype(np.float32),
        rgb.astype(np.float32),
        label.reshape(-1,1).astype(np.float32),
        jaw_id.reshape(-1,1).astype(np.float32)
    ], axis=1)
    np.save(save_fp / "pcd.npy", out)
    return save_fp / "pcd.npy"

def visualize_and_save(save_fp, obj_xyz, hand_xyz, jawA_xyz, jawB_xyz, max_points=20000):
    import matplotlib.pyplot as plt

    def subsample(x):
        if x.shape[0] <= max_points:
            return x
        rng = np.random.default_rng(0)
        idx = rng.choice(x.shape[0], size=max_points, replace=False)
        return x[idx]

    obj = subsample(obj_xyz)
    hand = subsample(hand_xyz)
    jawA = subsample(jawA_xyz)
    jawB = subsample(jawB_xyz)

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(obj[:,0], obj[:,1], obj[:,2], s=1, alpha=0.35)
    ax.scatter(hand[:,0], hand[:,1], hand[:,2], s=1, alpha=0.08)
    ax.scatter(jawA[:,0], jawA[:,1], jawA[:,2], s=10, alpha=0.95)
    ax.scatter(jawB[:,0], jawB[:,1], jawB[:,2], s=10, alpha=0.95)
    ax.set_title("Object + 2-jaw gripper-like hand (SAM2 masks)")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.view_init(elev=18, azim=35)
    plt.tight_layout()
    out_png = Path(save_fp) / "pcd_vis.png"
    plt.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


# =========================
#  SAM2: bbox -> mask
# =========================
def sam2_masks_from_boxes(image_predictor, rgb_image, xyxy_boxes):
    """
    xyxy_boxes: (K,4) pixel coords
    returns: list(bool mask HxW)
    """
    image_predictor.set_image(rgb_image)
    masks_out = []
    for i in range(xyxy_boxes.shape[0]):
        box = xyxy_boxes[i].astype(np.float32)[None, :]  # (1,4)
        masks, scores, logits = image_predictor.predict(box=box, multimask_output=False)
        masks_out.append(masks[0].astype(bool))
    return masks_out


# =========================
#  GroundingDINO wrapper (your original)
# =========================
from data_utils import *

def GroundingDINO_Detect(IMAGE_PATH, label_class, TEXT_PROMPT):
    CONFIG_PATH = "/home/ljx/文档/work/general_flow/data/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    CHECKPOINT_PATH = "/home/ljx/文档/work/general_flow/data/GroundingDINO/checkpoint/groundingdino_swint_ogc.pth"
    BOX_TRESHOLD = 0.30
    TEXT_TRESHOLD = 0.3
    DEVICE = "cuda"

    image_source, boxes, logits, phrases = Seg_with_DG(
        IMAGE_PATH, CONFIG_PATH, CHECKPOINT_PATH, TEXT_PROMPT,
        BOX_TRESHOLD, TEXT_TRESHOLD, DEVICE
    )
    boxes, logits, phrases = filter_bbox(image_source, boxes, logits, phrases, len(label_class))
    return boxes, logits, phrases


if __name__ == '__main__':

    rgb_path = "/media/ljx/UBU/data/HOI4D/HOI4D_release/ZY20210800001/H1/C1/N19/S100/s02/T1/align_rgb/00188.jpg"
    depth_path = "/media/ljx/UBU/data/HOI4D/HOI4D_release/ZY20210800001/H1/C1/N19/S100/s02/T1/align_depth/00188.png"
    save_path = "/home/ljx/文档/work/general_flow/data/JxRVideo/save"

    TEXT_PROMPT = "hand . toy car ."
    boxes, logits, phrases = GroundingDINO_Detect(rgb_path, ["hand", "toy car"], TEXT_PROMPT)

    # --- load rgb + depth ---
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)  # BGR
    if rgb is None:
        raise FileNotFoundError(rgb_path)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(depth_path)

    H, W = depth.shape[:2]

    # ---- intrinsics ----
    intr = try_load_intrinsics(depth_path)
    if intr is None:
        fx, fy, cx, cy = 600.0, 600.0, W/2.0, H/2.0
        print("[WARN] intrinsics not found. Using fallback fx,fy,cx,cy = ", fx, fy, cx, cy)
    else:
        fx, fy, cx, cy = intr
        print("[INFO] intrinsics loaded:", fx, fy, cx, cy)

    # ---- convert boxes to pixel xyxy ----
    xyxy = boxes_to_xyxy_pixel(boxes, W, H)
    hand_box = xyxy[0]
    obj_box  = xyxy[1]

    # =========================
    #  bbox -> SAM2 mask
    # =========================
    sam2_checkpoint = "/home/ljx/文档/work/general_flow/data/sam2/checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "/home/ljx/文档/work/general_flow/data/sam2/configs/sam2.1/sam2.1_hiera_l.yaml"

    image_predictor = build_sam2_image_predictor(model_cfg, sam2_checkpoint, device="cuda")
    hand_m, obj_m = sam2_masks_from_boxes(image_predictor, rgb, np.stack([hand_box, obj_box], axis=0))

    save_fp = Path(save_path)
    save_fp.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_fp / "debug_hand_mask.png"), (hand_m.astype(np.uint8) * 255))
    cv2.imwrite(str(save_fp / "debug_obj_mask.png"), (obj_m.astype(np.uint8) * 255))

    # ---- backproject to points ----
    depth_scale = 1000.0  # uint16 mm -> m
    hand_xyz, hand_rgb = backproject_mask_to_points(rgb, depth, hand_m, fx, fy, cx, cy, depth_scale=depth_scale, stride=1)
    obj_xyz,  obj_rgb  = backproject_mask_to_points(rgb, depth, obj_m,  fx, fy, cx, cy, depth_scale=depth_scale, stride=1)

    print("[INFO] obj pts:", obj_xyz.shape[0], "hand pts:", hand_xyz.shape[0])

    # ---- gripper-like segmentation on hand ----
    idxC, idxA, idxB, meta = segment_hand_as_gripper_idx(hand_xyz, obj_xyz, tau="quantile:0.10", min_pts_per_jaw=80)
    print("[INFO] gripper meta:", meta)

    # ---- build unified pcd + labels ----
    xyz = np.concatenate([obj_xyz, hand_xyz], axis=0)
    rgb_all = np.concatenate([obj_rgb, hand_rgb], axis=0)
    label = np.concatenate([
        np.full((obj_xyz.shape[0],), 1, dtype=np.int64),
        np.full((hand_xyz.shape[0],), 2, dtype=np.int64)
    ], axis=0)

    jaw_id = np.full((xyz.shape[0],), -1, dtype=np.int64)
    offset = obj_xyz.shape[0]
    jaw_id[offset + idxA] = 0
    jaw_id[offset + idxB] = 1

    # ---- Noise Filter ----
    xyz, rgb_all, label, jaw_id = keep_largest_cluster(xyz, rgb_all, label, jaw_id, eps=0.02, min_points=30)
    xyz, rgb_all, label, jaw_id = remove_statistical_outliers(xyz, rgb_all, label, jaw_id, nb_neighbors=30, std_ratio=2.0)

    # recompute for visualization after filtering
    obj_xyz_vis = xyz[label == 1]
    hand_xyz_vis = xyz[label == 2]
    jawA_xyz_vis = xyz[(label == 2) & (jaw_id == 0)]
    jawB_xyz_vis = xyz[(label == 2) & (jaw_id == 1)]

    # ---- save ----
    pcd_npy_path = save_pcd_npy(save_fp, xyz, rgb_all, label, jaw_id)

    # ---- visualize ----
    out_png = visualize_and_save(save_fp, obj_xyz_vis, hand_xyz_vis, jawA_xyz_vis, jawB_xyz_vis)

    print("[DONE] saved:", pcd_npy_path)
    print("[DONE] vis:", out_png)
