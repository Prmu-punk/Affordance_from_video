import argparse
import os
import sys
import traceback
from typing import Literal, Optional

import cv2
import numpy as np
import open3d as o3d
import torch
from hydra.core.global_hydra import GlobalHydra
from transformers import CLIPModel, CLIPTokenizer

import camera as camera_client
from inference import load_model
from openpoints.dataset.data_util import crop_pc
from openpoints.transforms import build_transforms_from_cfg
from util import cuda_autocast, enable_fast_fp32, load_easyconfig_from_yaml, nearest_indices, save_pickle

enable_fast_fp32()


GlobalHydra.instance().clear()

ROBOENGINE_ROOT = "/home/ljx/文档/work/general_flow/tool_repos/roboengine"
if ROBOENGINE_ROOT not in sys.path and os.path.isdir(ROBOENGINE_ROOT):
    sys.path.append(ROBOENGINE_ROOT)

from robo_engine.infer_engine import RoboEngineRobotSegmentation 


def _ensure_dir(path):
    if path is not None:
        os.makedirs(path, exist_ok=True)


def _load_local_frame(rgb_path, depth_path, K_path, depth_scale_local=1000.0):
    rgb_bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(f"Cannot read rgb image: {rgb_path}")

    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise FileNotFoundError(f"Cannot read depth image: {depth_path}")
    if depth_raw.ndim != 2:
        raise ValueError(f"Depth image should be single-channel, got shape {depth_raw.shape}")

    K = np.load(K_path).astype(np.float32)
    if K.shape != (3, 3):
        raise ValueError(f"K must have shape (3,3), got {K.shape}")

    if np.issubdtype(depth_raw.dtype, np.integer):
        # Keep the same convention as camera server:
        # depth_image_meter = depth_raw * depth_scale
        depth_scale = 1.0 / float(depth_scale_local)
        depth_u16 = depth_raw.astype(np.uint16)
    else:
        # For meter-depth float images, convert to uint16-equivalent storage and use scale=1.0 downstream.
        depth_scale = 1.0
        depth_u16 = depth_raw.astype(np.float32)

    return rgb_bgr, depth_u16, K, depth_scale


def estimate_normals_o3d(
    xyz: np.ndarray,
    *,
    method: Literal["hybrid", "knn"] = "hybrid",
    k_est: int = 30,
    radius: Optional[float] = None,
    max_nn: int = 64,
    orient_mode: Literal["consistent", "camera", "center_outward", "z+", "none"] = "consistent",
    k_orient: int = 50,
    camera_location: Optional[np.ndarray] = None,
    normalize: bool = True,
    fallback_normal=(0.0, 0.0, 1.0),
    force_float32: bool = True,
) -> np.ndarray:
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz shape must be (N,3), got {xyz.shape}")

    n = xyz.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if force_float32 else np.float64)

    if n < 3:
        out = np.tile(np.asarray(fallback_normal, dtype=np.float64), (n, 1))
        if normalize:
            out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)
        return out.astype(np.float32) if force_float32 else out

    finite_mask = np.isfinite(xyz).all(axis=1)
    if not finite_mask.all():
        xyz_valid = xyz[finite_mask]
    else:
        xyz_valid = xyz

    n_valid = xyz_valid.shape[0]
    if n_valid < 3:
        out = np.tile(np.asarray(fallback_normal, dtype=np.float64), (n, 1))
        if normalize:
            out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)
        return out.astype(np.float32) if force_float32 else out

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz_valid.astype(np.float64, copy=False))

    if method == "knn":
        k_est_eff = int(np.clip(k_est, 3, n_valid - 1))
        search_param = o3d.geometry.KDTreeSearchParamKNN(knn=k_est_eff)
    elif method == "hybrid":
        max_nn_eff = int(np.clip(max_nn, 3, n_valid - 1))
        if radius is None:
            bbox_min = xyz_valid.min(axis=0)
            bbox_max = xyz_valid.max(axis=0)
            diag = float(np.linalg.norm(bbox_max - bbox_min))
            radius_eff = max(diag * 0.01, 1e-6)
        else:
            radius_eff = float(radius)
        search_param = o3d.geometry.KDTreeSearchParamHybrid(radius=radius_eff, max_nn=max_nn_eff)
    else:
        raise ValueError(f"Unknown method: {method}")

    pcd.estimate_normals(search_param=search_param)
    pcd.normalize_normals()

    try:
        if orient_mode == "consistent":
            k_orient_eff = int(np.clip(k_orient, 3, n_valid - 1))
            pcd.orient_normals_consistent_tangent_plane(k_orient_eff)
        elif orient_mode == "camera":
            if camera_location is None:
                raise ValueError("orient_mode='camera' requires camera_location")
            cam = np.asarray(camera_location, dtype=np.float64).reshape(3)
            pcd.orient_normals_towards_camera_location(cam)
        elif orient_mode == "center_outward":
            normals = np.asarray(pcd.normals)
            pts = np.asarray(pcd.points)
            center = pts.mean(axis=0, keepdims=True)
            outward = pts - center
            flip = np.sum(normals * outward, axis=1) < 0
            normals[flip] *= -1.0
            pcd.normals = o3d.utility.Vector3dVector(normals)
        elif orient_mode == "z+":
            normals = np.asarray(pcd.normals)
            flip = normals[:, 2] < 0
            normals[flip] *= -1.0
            pcd.normals = o3d.utility.Vector3dVector(normals)
        elif orient_mode == "none":
            pass
        else:
            raise ValueError(f"Unknown orient_mode: {orient_mode}")
    except Exception:
        pass

    normals_valid = np.asarray(pcd.normals).copy()
    bad = ~np.isfinite(normals_valid).all(axis=1)
    if np.any(bad):
        normals_valid[bad] = np.asarray(fallback_normal, dtype=np.float64)

    lens = np.linalg.norm(normals_valid, axis=1, keepdims=True)
    tiny = lens[:, 0] < 1e-12
    if np.any(tiny):
        normals_valid[tiny] = np.asarray(fallback_normal, dtype=np.float64)
        lens = np.linalg.norm(normals_valid, axis=1, keepdims=True)

    if normalize:
        normals_valid = normals_valid / (lens + 1e-12)

    normals_full = np.tile(np.asarray(fallback_normal, dtype=np.float64), (n, 1))
    normals_full[finite_mask] = normals_valid

    if normalize:
        normals_full /= (np.linalg.norm(normals_full, axis=1, keepdims=True) + 1e-12)

    return normals_full.astype(np.float32) if force_float32 else normals_full


def filter_floating_clusters(
    coord,
    feat,
    gripper_3d_pos,
    plane_dist=0.02,
    high_z=0.12,
    dbscan_eps=0.035,
    dbscan_min_pts=15,
    min_cluster_pts=60,
    keep_near_gripper=0.40,
):
    if coord is None or coord.shape[0] < 50:
        return coord, feat

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(coord.astype(np.float64)))
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=plane_dist,
        ransac_n=3,
        num_iterations=500,
    )
    a, b, c, d = plane_model
    nrm = np.array([a, b, c], dtype=np.float32)
    nrm_norm = np.linalg.norm(nrm) + 1e-8
    nrm = nrm / nrm_norm

    signed = (coord @ nrm.reshape(3, 1)).reshape(-1) + d / nrm_norm
    signed_inl = signed[np.array(inliers, dtype=np.int64)]
    base = float(np.median(signed_inl))
    height = signed - base

    keep_table = np.abs(height) <= plane_dist
    idx_high = np.where(np.abs(height) > high_z)[0]
    if idx_high.shape[0] == 0:
        keep = np.abs(height) <= high_z
        return coord[keep], (feat[keep] if feat is not None else None)

    coord_high = coord[idx_high]
    pcd_high = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(coord_high.astype(np.float64)))
    labels = np.array(
        pcd_high.cluster_dbscan(
            eps=dbscan_eps,
            min_points=dbscan_min_pts,
            print_progress=False,
        ),
        dtype=np.int32,
    )

    keep_high = np.zeros(idx_high.shape[0], dtype=bool)
    if labels.max() >= 0:
        for lab in range(labels.max() + 1):
            mask = labels == lab
            pts = coord_high[mask]
            if pts.shape[0] < min_cluster_pts:
                continue
            center = pts.mean(axis=0)
            dist_g = float(np.linalg.norm(center - gripper_3d_pos.reshape(3)))
            if dist_g <= keep_near_gripper:
                keep_high[mask] = True

    keep = np.zeros(coord.shape[0], dtype=bool)
    keep |= keep_table
    keep |= (np.abs(height) > plane_dist) & (np.abs(height) <= high_z)
    keep[idx_high] |= keep_high
    return coord[keep], (feat[keep] if feat is not None else None)


def remove_flying_points(
    coord,
    feat,
    gripper_3d_pos=None,
    *,
    sor_nb_neighbors=24,
    sor_std_ratio=1.5,
    dbscan_eps=0.03,
    dbscan_min_points=12,
    min_cluster_size=24,
    keep_largest_k=2,
    keep_near_gripper=0.20,
):
    """Remove sparse outliers and tiny floating clusters."""
    if coord is None or coord.shape[0] < 32:
        return coord, feat

    coord = np.asarray(coord, dtype=np.float32)
    feat_in = None if feat is None else np.asarray(feat, dtype=np.float32)
    n0 = coord.shape[0]

    # 1) Statistical outlier removal.
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(coord.astype(np.float64))
    if n0 > max(8, int(sor_nb_neighbors) + 2):
        _, ind = pcd.remove_statistical_outlier(
            nb_neighbors=max(8, int(sor_nb_neighbors)),
            std_ratio=float(sor_std_ratio),
        )
        ind = np.asarray(ind, dtype=np.int64)
        if ind.size >= 16:
            coord = coord[ind]
            if feat_in is not None and feat_in.shape[0] == n0:
                feat_in = feat_in[ind]

    # 2) Cluster-based cleanup.
    if coord.shape[0] < max(24, int(dbscan_min_points)):
        return coord, feat_in

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(coord.astype(np.float64))
    labels = np.asarray(
        pcd.cluster_dbscan(
            eps=float(dbscan_eps),
            min_points=max(3, int(dbscan_min_points)),
            print_progress=False,
        ),
        dtype=np.int32,
    )

    if labels.max() < 0:
        return coord, feat_in

    clusters = []
    for lab in range(labels.max() + 1):
        idx = np.where(labels == lab)[0]
        if idx.size == 0:
            continue
        center = coord[idx].mean(axis=0)
        if gripper_3d_pos is None:
            dist_g = np.inf
        else:
            dist_g = float(np.linalg.norm(center - np.asarray(gripper_3d_pos).reshape(3)))
        clusters.append((lab, int(idx.size), dist_g))

    if len(clusters) == 0:
        return coord, feat_in

    clusters_sorted = sorted(clusters, key=lambda x: x[1], reverse=True)
    keep_labels = set()

    # Keep largest clusters first.
    for lab, size, _ in clusters_sorted[: max(1, int(keep_largest_k))]:
        if size >= int(min_cluster_size):
            keep_labels.add(lab)

    # Also keep clusters close to gripper to avoid removing manipulated object parts.
    for lab, size, dist_g in clusters:
        if size >= int(min_cluster_size) and dist_g <= float(keep_near_gripper):
            keep_labels.add(lab)

    # Fallback: if threshold too strict, keep the largest cluster.
    if len(keep_labels) == 0:
        keep_labels.add(clusters_sorted[0][0])

    keep = np.isin(labels, list(keep_labels))
    if keep.sum() < 16:
        return coord, feat_in

    coord = coord[keep]
    if feat_in is not None and feat_in.shape[0] == keep.shape[0]:
        feat_in = feat_in[keep]

    return coord, feat_in


def _sample_depth_at_uv(depth_image, uv_hw, r=3):
    h, w = int(uv_hw[0]), int(uv_hw[1])
    h0, h1 = max(0, h - r), min(depth_image.shape[0], h + r + 1)
    w0, w1 = max(0, w - r), min(depth_image.shape[1], w + r + 1)
    patch = depth_image[h0:h1, w0:w1]
    valid = patch > 1e-6
    if not np.any(valid):
        return float("nan")
    return float(np.median(patch[valid]))


def _backproject_hwz_to_xyz(K, uv_hw, z):
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    h, w = float(uv_hw[0]), float(uv_hw[1])
    x = (w - cx) / fx * z
    y = (h - cy) / fy * z
    return np.array([x, y, z], dtype=np.float64)


def _project_xyz_to_hw(K, xyz):
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    if z <= 1e-9:
        return np.array([np.nan, np.nan], dtype=np.float64)
    w = fx * x / z + cx
    h = fy * y / z + cy
    return np.array([h, w], dtype=np.float64)


def _apply_motion_plan_to_point_cam(p_cam, motion_plan):
    p = np.asarray(p_cam, dtype=np.float64).reshape(3)
    for R_cam, t_cam, success in motion_plan:
        if not bool(success):
            continue
        R = np.asarray(R_cam, dtype=np.float64).reshape(3, 3)
        t = np.asarray(t_cam, dtype=np.float64).reshape(3)
        p = R @ p + t
    return p


def _rollout_points_hw(K, depth_image, points_hw, motion_plan, image_shape):
    next_points = []
    H, W = image_shape[:2]
    for point_hw in points_hw:
        z = _sample_depth_at_uv(depth_image, point_hw, r=3)
        if not np.isfinite(z):
            next_points.append(np.asarray(point_hw, dtype=np.float32))
            continue
        p_cam = _backproject_hwz_to_xyz(K, point_hw, z)
        p_next = _apply_motion_plan_to_point_cam(p_cam, motion_plan)
        hw_next = _project_xyz_to_hw(K, p_next)
        if np.any(~np.isfinite(hw_next)):
            next_points.append(np.asarray(point_hw, dtype=np.float32))
            continue
        h = float(np.clip(hw_next[0], 0, H - 1))
        w = float(np.clip(hw_next[1], 0, W - 1))
        next_points.append(np.array([h, w], dtype=np.float32))
    return np.stack(next_points, axis=0)


def motion_plan_cam_to_base(motion_plan, T_cam_base):
    R_bc = T_cam_base[:3, :3]
    t_bc = T_cam_base[:3, 3]
    R_cb = R_bc.T
    result = []
    for R_cam, t_cam, success in motion_plan:
        R_cam = np.asarray(R_cam).reshape(3, 3)
        t_cam = np.asarray(t_cam).reshape(3)
        R_base = R_bc @ R_cam @ R_cb
        t_base = R_bc @ t_cam + t_bc - R_base @ t_bc
        result.append((R_base, t_base, success))
    return result


def motion_plan_to_actions(motion_plan, T_cam_base):
#     try:
#         from Action import motion_plan_to_action

#         return motion_plan_to_action(motion_plan, T_cam_base)
#     except ImportError:
    base_motion = motion_plan_cam_to_base(motion_plan, T_cam_base)
    actions = []
    for R_base, t_base, success in base_motion:
        actions.append(
            {
                "mode": "cart_delta_se3",
                "success": bool(success),
                "rotation": np.asarray(R_base, dtype=np.float64),
                "translation": np.asarray(t_base, dtype=np.float64),
            }
        )
    return actions


import numpy as np


def pixel_to_cam_3d(uv, depth_image, K, depth_search_radius=2):
    """
    uv: [v, u] float32 or int, image coord
    return: p_cam (3,) in camera frame, unit: meter
    """
    v, u = float(uv[0]), float(uv[1])
    h, w = depth_image.shape[:2]

    ui = int(round(u))
    vi = int(round(v))

    if not (0 <= ui < w and 0 <= vi < h):
        raise ValueError(f"pixel out of range: uv={uv}, image size={(h, w)}")

    z = depth_image[vi, ui]

    # 如果点击点深度无效，就在邻域里找最近的有效深度
    if not np.isfinite(z) or z <= 1e-8:
        found = False
        for r in range(1, depth_search_radius + 1):
            v0 = max(0, vi - r)
            v1 = min(h, vi + r + 1)
            u0 = max(0, ui - r)
            u1 = min(w, ui + r + 1)
            patch = depth_image[v0:v1, u0:u1]
            valid = patch[np.isfinite(patch) & (patch > 1e-8)]
            if valid.size > 0:
                z = float(np.median(valid))
                found = True
                break
        if not found:
            raise ValueError(f"No valid depth around clicked point: uv={uv}")

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.array([x, y, z], dtype=np.float64)


def motion_plan_cam_to_base_via_ref_point(motion_plan, T_cam_base, ref_point_cam):
    """
    把 camera 系下的 motion_plan 转成机器人执行 action。
    translation 不再用刚体参数里的 t，而是用参考点的真实位移。

    motion_plan step:
        p_next = R_cam @ p + t_cam

    ref_point_cam:
        camera 系下参考点（例如 gripper clicked point 的 3D 反投影）
    """
    R_bc = np.asarray(T_cam_base[:3, :3], dtype=np.float64)
    R_cb = R_bc.T

    p_cam = np.asarray(ref_point_cam, dtype=np.float64).reshape(3).copy()
    actions = []

    for step_idx, (R_cam, t_cam, success) in enumerate(motion_plan):
        R_cam = np.asarray(R_cam, dtype=np.float64).reshape(3, 3)
        t_cam = np.asarray(t_cam, dtype=np.float64).reshape(3)

        # 旋转增量转到 base
        R_base = R_bc @ R_cam @ R_cb

        # 参考点在 camera 系下的真实位移
        p_cam_next = R_cam @ p_cam + t_cam
        disp_cam = p_cam_next - p_cam

        # 位移向量转到 base
        disp_base = R_bc @ disp_cam

        actions.append(
            {
                "mode": "cart_delta_se3",
                "success": bool(success),
                "rotation": R_base,
                "translation": disp_base,
            }
        )

        print(f"[motion->action] step {step_idx}")
        print("  ref_point_cam =", np.round(p_cam, 6))
        print("  disp_cam      =", np.round(disp_cam, 6))
        print("  disp_base     =", np.round(disp_base, 6))

        # 参考点更新到下一步
        p_cam = p_cam_next

    return actions




class KPSTExecutor(object):
    def __init__(self, args, cfg):
        if not torch.cuda.is_available():
            raise ValueError("Please use GPU for KPST Executor.")
        self.device = "cuda"
        self.args = args
        self.cfg = cfg
        self.camera = None
        self.desc = "None"
        self.desc_feat = None
        self.gripper_2d_pos = None

        self.clip_model = {
            "tokenizer": CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32"),
            "model": CLIPModel.from_pretrained("openai/clip-vit-base-patch32"),
        }
        self.clip_model["model"].eval()
        print("Finish Loading CLIP Model.")

        args.not_load = False
        self.kpst_model = None
        self.unit_crop_r = None
        self.data_transform = build_transforms_from_cfg("test", cfg.datatransforms)
        self.set_kpst_model(args.pretrained_path)
        print("Finish Loading KPST Model.")

    def set_kpst_model(self, pretrained_path):
        self.args.cfg = "/".join(pretrained_path.split("/")[:-2] + ["cfg.yaml"])
        cfg = load_easyconfig_from_yaml(self.args.cfg)
        if cfg.seed is None:
            cfg.seed = 0
        self.args.pretrained_path = pretrained_path
        self.kpst_model = load_model(self.args, cfg)
        self.kpst_model.to(self.device)
        self.kpst_model.eval()
        self.unit_crop_r = 0.4
        self.args.voxel_max = cfg.dataset.test.voxel_max
        self.cfg = cfg
        self.engine_robo_seg = RoboEngineRobotSegmentation()
        print(f"cfg_file_path={self.args.cfg}")

    def set_desc(self, desc):
        clip_dir = os.path.join("results", "exec_save", "clip_feat")
        os.makedirs(clip_dir, exist_ok=True)
        cache_path = os.path.join(clip_dir, f"{desc}.npy")
        if not os.path.exists(cache_path):
            text_desc = " ".join(desc.split("_"))
            self.desc = text_desc
            inputs = self.clip_model["tokenizer"](text_desc, padding=True, return_tensors="pt")
            with torch.inference_mode():
                text_features = self.clip_model["model"].get_text_features(**inputs)
            self.desc_feat = text_features.detach().cpu().numpy().reshape(-1)
            np.save(cache_path, self.desc_feat)
        else:
            self.desc = desc
            self.desc_feat = np.load(cache_path)
            print("load pre_clip_feature!")
        print(f"Set Desc: {desc}.")

    def set_camera(self, camera, H=0, W=0):
        if isinstance(camera, o3d.camera.PinholeCameraIntrinsic):
            self.camera = camera
            return
        if H == 0 or W == 0:
            raise ValueError(f"When set camera manually, H and W must be non-zero, got ({H}, {W}).")
        self.camera = o3d.camera.PinholeCameraIntrinsic()
        self.camera.set_intrinsics(W, H, camera[0, 0], camera[1, 1], camera[0, 2], camera[1, 2])


    def reweight_kps_for_pour(
        self,
        kps_3d,
        gripper_3d_pos,
        sigma=0.03,
        top_scale=10.0,
        bottom_scale=0.02,
        up_axis="camera_y_negative",
        slope_alpha=4.0,
    ):
        """
        高斯 + 斜坡 权重：
        - 离 gripper_3d_pos (实际上是你点的杯口 query 3D) 越近，权重越高
        - 越在上方，权重越高；越在下方，权重越低
        - 连续变化，不是硬切
        """
        kps_3d = np.asarray(kps_3d, dtype=np.float32)
        center = np.asarray(gripper_3d_pos, dtype=np.float32).reshape(3)

        rel = kps_3d - center[None, :]

        # 1) 高斯距离项
        dist = np.linalg.norm(rel, axis=1)
        w_dist = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))

        # 2) 上下方向分数
        if up_axis == "camera_y_negative":
            h = -rel[:, 1]   # camera y 越小越“上”
        elif up_axis == "camera_y_positive":
            h = rel[:, 1]
        elif up_axis == "camera_z_negative":
            h = -rel[:, 2]
        elif up_axis == "camera_z_positive":
            h = rel[:, 2]
        else:
            raise ValueError(f"Unknown up_axis: {up_axis}")

        # 归一化，避免不同场景尺度差异太大
        h_scale = np.percentile(np.abs(h), 90) + 1e-6
        h_norm = h / h_scale

        # 3) 平滑斜坡项（sigmoid）
        s = 1.0 / (1.0 + np.exp(-slope_alpha * h_norm))
        w_slope = bottom_scale + (top_scale - bottom_scale) * s

        # 4) 最终权重
        weights = w_dist * w_slope
        weights = np.clip(weights, 1e-6, None)
        weights = weights / (weights.sum() + 1e-12)

        return weights.astype(np.float32)



    # def _normalize_vec(x, eps=1e-8):
    #     x = np.asarray(x, dtype=np.float32).reshape(3)
    #     n = np.linalg.norm(x)
    #     if n < eps:
    #         return None
    #     return x / n


    # def reweight_kps_for_pour_fan(
    #     self,
    #     kps_3d,
    #     gripper_3d,
    #     query_3d,
    #     sigma_d=0.05,
    #     alpha_h=4.0,
    #     alpha_s=6.0,
    #     min_w=1e-4,
    # ):
    #     """
    #     连续扇形权重：
    #     - 靠近 query 点更高
    #     - 越往杯口上方更高
    #     - 越往“出水侧”更高
    #     """
    #     kps_3d = np.asarray(kps_3d, dtype=np.float32)
    #     gripper_3d = np.asarray(gripper_3d, dtype=np.float32).reshape(3)
    #     query_3d = np.asarray(query_3d, dtype=np.float32).reshape(3)

    #     center = np.mean(kps_3d, axis=0)

    #     # 1) 杯体“上方向”：从 gripper 指向 query
    #     u = self._normalize_vec(query_3d - gripper_3d)
    #     if u is None:
    #         u = np.array([0.0, -1.0, 0.0], dtype=np.float32)

    #     # 2) “出水侧”方向：从杯体中心指向 query，再去掉 u 分量
    #     v0 = query_3d - center
    #     v = v0 - np.dot(v0, u) * u
    #     v = self._normalize_vec(v)
    #     if v is None:
    #         # 退化时给个默认方向
    #         v = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    #     rel_q = kps_3d - query_3d[None, :]
    #     rel_c = kps_3d - center[None, :]

    #     # 离 query 的距离
    #     d = np.linalg.norm(rel_q, axis=1)
    #     w_d = np.exp(-(d ** 2) / (2.0 * sigma_d ** 2))

    #     # 高度项：越往“上”越大
    #     h = rel_c @ u
    #     h_scale = np.percentile(np.abs(h), 90) + 1e-6
    #     h_norm = h / h_scale
    #     w_h = 1.0 / (1.0 + np.exp(-alpha_h * h_norm))

    #     # 侧向项：越靠近“出水侧”越大
    #     s = rel_c @ v
    #     s_scale = np.percentile(np.abs(s), 90) + 1e-6
    #     s_norm = s / s_scale
    #     w_s = 1.0 / (1.0 + np.exp(-alpha_s * s_norm))

    #     # 最终权重：扇形 + 斜坡
    #     weights = w_d * w_h * w_s

    #     # 防止太尖
    #     weights = np.clip(weights, min_w, None)
    #     weights = weights / (weights.sum() + 1e-12)
    #     return weights.astype(np.float32)


    @staticmethod
    def display_and_capture_points(image, title="Default"):
        # OpenCV-only point picker: close window => done.
        points = []
        image_u8 = np.uint8(image)
        canvas = image_u8.copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        elif canvas.shape[2] == 4:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_RGBA2BGR)
        else:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

        win_name = title if isinstance(title, str) and len(title) > 0 else "pick_points"

        def _on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append((float(x), float(y)))
                cv2.circle(canvas, (x, y), 4, (0, 0, 255), -1)
                cv2.imshow(win_name, canvas)
                print(f"Point: ({x}, {y})")

        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win_name, _on_mouse)
        cv2.imshow(win_name, canvas)

        # Closing the window means "done selecting points".
        while True:
            try:
                key = cv2.waitKey(20) & 0xFF
            except cv2.error:
                break
            if key in (27, ord("q")):  # Optional quick-exit keys.
                break
            try:
                visible = cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                break
            if visible < 1:
                break

        try:
            cv2.destroyWindow(win_name)
        except cv2.error:
            pass
        # Let HighGUI flush the destroy event before the next picker opens.
        try:
            cv2.waitKey(1)
        except cv2.error:
            pass
        return np.asarray(points, dtype=np.float32)

    def segment_robot_body(self, image, vis_dir=None, commit=""):
        _ensure_dir(vis_dir)
        robot_mask = self.engine_robo_seg.gen_image(
            image_np=image,
            prompt="robot",
            preset_mask=None,
        )
        robot_mask = (robot_mask > 0).astype(np.uint8)
        if vis_dir is not None:
            suffix = f"_{commit}" if commit else ""
            cv2.imwrite(os.path.join(vis_dir, f"robot_full{suffix}.png"), robot_mask * 255)
        return robot_mask

    def _get_intrinsic_parameter(self):
        cx = self.camera.intrinsic_matrix[0, 2]
        cy = self.camera.intrinsic_matrix[1, 2]
        fx = self.camera.intrinsic_matrix[0, 0]
        fy = self.camera.intrinsic_matrix[1, 1]
        return cx, cy, fx, fy

    def find_corresponding_3d_point(
        self,
        gripper_2d_pos,
        pcd_scene,
        depth_image,
        win0=5,
        win_max=60,
        step=5,
        max_nn=0.10,
        min_valid=1,
    ):
        y_f, x_f = float(gripper_2d_pos[0]), float(gripper_2d_pos[1])
        H, W = depth_image.shape[:2]
        y0 = int(round(y_f))
        x0 = int(round(x_f))
        if not (0 <= y0 < H and 0 <= x0 < W):
            return None

        cx, cy, fx, fy = self._get_intrinsic_parameter()
        pcd_points = np.asarray(pcd_scene.points)
        if pcd_points.shape[0] == 0:
            return None

        best = None
        for win in range(int(win0), int(win_max) + 1, int(step)):
            y1 = max(0, y0 - win)
            y2 = min(H, y0 + win + 1)
            x1 = max(0, x0 - win)
            x2 = min(W, x0 + win + 1)
            patch = depth_image[y1:y2, x1:x2]
            valid = patch > 0
            if valid.sum() < min_valid:
                continue
            ys, xs = np.where(valid)
            ys = ys + y1
            xs = xs + x1
            d2 = (ys - y_f) ** 2 + (xs - x_f) ** 2
            idx = int(np.argmin(d2))
            best = (int(ys[idx]), int(xs[idx]), float(depth_image[int(ys[idx]), int(xs[idx])]))
            break

        if best is not None:
            yy, xx, depth_raw = best
            z = depth_raw / 1000.0 if depth_raw > 10.0 else depth_raw
            point_3d = np.array([(xx - cx) * z / fx, (yy - cy) * z / fy, z], dtype=np.float32)
            dist = np.linalg.norm(pcd_points - point_3d[None, :], axis=1)
            idx = int(np.argmin(dist))
            if dist[idx] <= max_nn:
                return pcd_points[idx]

        X = pcd_points[:, 0]
        Y = pcd_points[:, 1]
        Z = pcd_points[:, 2]
        valid_z = Z > 1e-6
        if valid_z.sum() == 0:
            return None

        X = X[valid_z]
        Y = Y[valid_z]
        Z = Z[valid_z]
        u = fx * (X / Z) + cx
        v = fy * (Y / Z) + cy
        valid_uv = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if valid_uv.sum() == 0:
            return None

        u = u[valid_uv]
        v = v[valid_uv]
        pts = pcd_points[valid_z][valid_uv]
        d2 = (u - x_f) ** 2 + (v - y_f) ** 2
        return pts[int(np.argmin(d2))]

    def resolve_click_to_3d_point(
        self,
        click_2d_pos,
        pcd_scene,
        depth_image,
        *,
        label="point",
        depth_search_radius=8,
    ):
        click_2d_pos = np.asarray(click_2d_pos, dtype=np.float32).reshape(2)
        h, w = depth_image.shape[:2]
        v = int(round(float(click_2d_pos[0])))
        u = int(round(float(click_2d_pos[1])))
        if not (0 <= u < w and 0 <= v < h):
            print(f"[resolve_3d:{label}] click out of image: hw={click_2d_pos}, image={(h, w)}")
            return None

        raw_depth = float(depth_image[v, u])
        print(f"[resolve_3d:{label}] click_hw={click_2d_pos} raw_depth={raw_depth:.6f}")

        try:
            direct_p3 = pixel_to_cam_3d(
                click_2d_pos,
                depth_image,
                self.camera.intrinsic_matrix,
                depth_search_radius=depth_search_radius,
            ).astype(np.float32)
            print(f"[resolve_3d:{label}] direct_backproject={np.round(direct_p3, 6)}")

            pcd_points = np.asarray(pcd_scene.points, dtype=np.float32)
            if pcd_points.shape[0] > 0:
                dist = np.linalg.norm(pcd_points - direct_p3[None, :], axis=1)
                idx = int(np.argmin(dist))
                snapped_p3 = pcd_points[idx]
                print(
                    f"[resolve_3d:{label}] snap_dist={float(dist[idx]):.6f} "
                    f"snapped={np.round(snapped_p3, 6)}"
                )
                return snapped_p3
            return direct_p3
        except Exception as exc:
            print(f"[resolve_3d:{label}] direct backproject failed: {exc}")

        snapped = self.find_corresponding_3d_point(click_2d_pos, pcd_scene, depth_image)
        if snapped is not None:
            snapped = np.asarray(snapped, dtype=np.float32)
            print(f"[resolve_3d:{label}] fallback_snap={np.round(snapped, 6)}")
        else:
            print(f"[resolve_3d:{label}] fallback_snap failed")
        return snapped

    def pcd_cut(self, pcd, area_bound):
        pcd_pos = np.asarray(pcd.points)
        is_available = (
            (pcd_pos[:, 0] > area_bound[0])
            & (pcd_pos[:, 0] < area_bound[1])
            & (pcd_pos[:, 1] > area_bound[2])
            & (pcd_pos[:, 1] < area_bound[3])
            & (pcd_pos[:, 2] > area_bound[4])
            & (pcd_pos[:, 2] < area_bound[5])
        )
        pcd_cut = o3d.geometry.PointCloud()
        pcd_cut.points = o3d.utility.Vector3dVector(np.asarray(pcd.points)[is_available])
        pcd_cut.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors)[is_available])
        return pcd_cut

    def geometric_generation(self, rgb_image, depth_image, gripper_pos, mask=None, area_bound=None):

        # mask = None
        color_raw = o3d.geometry.Image(rgb_image[:, :, :3])
        depth_scene = depth_image.copy()
        if mask is not None:
            mask_u8 = (mask > 0).astype(np.uint8)
            n = max(0, int(getattr(self.args, "mask_dilate_px", 10)))
            mode = str(getattr(self.args, "mask_dilate_mode", "all"))
            if n > 0:
                if mode == "all":
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
                elif mode == "no_down":
                    # Only dilate to left/right/up in image coordinates, not downward.
                    kernel = np.ones((2 * n + 1, 2 * n + 1), dtype=np.uint8)
                    kernel[n + 2 :, :] = 0
                else:
                    raise ValueError(f"Unknown mask_dilate_mode: {mode}")
                mask_u8 = cv2.dilate(mask_u8, kernel, iterations=1)
            depth_scene[mask_u8 > 0] = 0.0
        depth_scene = o3d.geometry.Image(depth_scene)

        rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_raw,
            depth_scene,
            depth_scale=1.0,
            convert_rgb_to_intensity=False,
            depth_trunc=float(getattr(self.args, "depth_trunc", 1.5)),
        )
        pcd_scene = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, self.camera)

        if len(gripper_pos) == 3:
            gripper_3d_pos = np.asarray(gripper_pos, dtype=np.float32)
        else:
            gripper_3d_pos = self.resolve_click_to_3d_point(
                gripper_pos,
                pcd_scene,
                depth_image,
                label="gripper",
            )
            if gripper_3d_pos is None:
                raise ValueError(f"gripper_2d_pos={gripper_pos}, but depth is broken, can not find gripper_3d_pos")
            gripper_3d_pos = np.asarray(gripper_3d_pos, dtype=np.float32)

        if area_bound is not None:
            pcd_scene = self.pcd_cut(pcd_scene, area_bound)

        voxel_down_pcd = pcd_scene.voxel_down_sample(voxel_size=self.args.voxel_size)
        coord = np.asarray(voxel_down_pcd.points, dtype=np.float32)
        feat = np.asarray(voxel_down_pcd.colors, dtype=np.float32) if voxel_down_pcd.has_colors() else None

        if bool(getattr(self.args, "remove_fly_points", True)):
            n_before = coord.shape[0]
            dbscan_eps = float(getattr(self.args, "fly_dbscan_eps", max(0.02, 2.5 * self.args.voxel_size)))
            coord, feat = remove_flying_points(
                coord,
                feat,
                gripper_3d_pos=gripper_3d_pos,
                sor_nb_neighbors=int(getattr(self.args, "fly_sor_k", 24)),
                sor_std_ratio=float(getattr(self.args, "fly_sor_std", 1.5)),
                dbscan_eps=dbscan_eps,
                dbscan_min_points=int(getattr(self.args, "fly_dbscan_min_points", 12)),
                min_cluster_size=int(getattr(self.args, "fly_min_cluster_size", 24)),
                keep_largest_k=int(getattr(self.args, "fly_keep_largest_k", 2)),
                keep_near_gripper=float(getattr(self.args, "fly_keep_near_gripper", 0.20)),
            )
            if bool(getattr(self.args, "verbose_clean_points", False)):
                print(f"[clean] voxel points: {n_before} -> {coord.shape[0]}")

        self.unit_crop_r = 0.8
        if self.unit_crop_r is not None and coord is not None and coord.shape[0] > 0:
            keep = (
                (coord[:, 0] > gripper_3d_pos[0] - self.unit_crop_r)
                & (coord[:, 0] < gripper_3d_pos[0] + self.unit_crop_r)
                & (coord[:, 1] > gripper_3d_pos[1] - self.unit_crop_r)
                & (coord[:, 1] < gripper_3d_pos[1] + self.unit_crop_r)
                & (coord[:, 2] > gripper_3d_pos[2] - self.unit_crop_r)
                & (coord[:, 2] < gripper_3d_pos[2] + self.unit_crop_r)
            )
            coord = coord[keep]
            if feat is not None and feat.shape[0] == keep.shape[0]:
                feat = feat[keep]

        voxel_down_pcd = o3d.geometry.PointCloud()
        if coord is not None and coord.shape[0] > 0:
            voxel_down_pcd.points = o3d.utility.Vector3dVector(coord.astype(np.float32))
            if feat is not None and feat.shape[0] == coord.shape[0]:
                voxel_down_pcd.colors = o3d.utility.Vector3dVector(np.clip(feat, 0.0, 1.0))
        return voxel_down_pcd, gripper_3d_pos, pcd_scene

    def get_kps_3d(self, pcd, gripper_3d_pos, radius=0.03, kps_max=512):
        kps = np.array(pcd.points)
        dist = np.linalg.norm(kps - gripper_3d_pos, axis=1)
        idx = dist < radius
        kps = kps[idx]
        dist = dist[idx]
        if kps.shape[0] > kps_max:
            keep = nearest_indices(dist, kps_max)
            kps = kps[keep]
            dist = dist[keep]
        if kps.shape[0] == 0:
            raise ValueError("No keypoints found near gripper.")
        weights = 1 / (dist + self.args.weight_beta)
        if kps.shape[0] < kps_max:
            repeat_idx = np.random.choice(kps.shape[0], size=kps_max - kps.shape[0], replace=True)
            kps = np.concatenate([kps, kps[repeat_idx]], axis=0)
            weights = np.concatenate([weights, weights[repeat_idx]], axis=0)
        return kps, weights

    def get_kps_3d_by_centers(self, pcd, centers_3d, counts, radius=0.03):
        pts = np.asarray(pcd.points, dtype=np.float32)
        if pts.shape[0] == 0:
            raise ValueError("Point cloud is empty, cannot sample keypoints.")

        centers = [np.asarray(center, dtype=np.float32).reshape(3) for center in centers_3d]
        counts = [int(c) for c in counts]
        if len(centers) != len(counts):
            raise ValueError("centers_3d and counts must have the same length.")

        kps_parts = []
        weights_parts = []
        for center, count in zip(centers, counts):
            if count <= 0:
                continue
            dist = np.linalg.norm(pts - center[None, :], axis=1)
            idx = dist < float(radius)
            local_pts = pts[idx]
            local_dist = dist[idx]

            if local_pts.shape[0] == 0:
                nearest_idx = nearest_indices(dist, max(1, count))
                local_pts = pts[nearest_idx]
                local_dist = dist[nearest_idx]

            if local_pts.shape[0] > count:
                keep = nearest_indices(local_dist, count)
                local_pts = local_pts[keep]
                local_dist = local_dist[keep]

            local_weights = 1.0 / (local_dist + self.args.weight_beta)
            if local_pts.shape[0] < count:
                repeat_idx = np.random.choice(local_pts.shape[0], size=count - local_pts.shape[0], replace=True)
                local_pts = np.concatenate([local_pts, local_pts[repeat_idx]], axis=0)
                local_weights = np.concatenate([local_weights, local_weights[repeat_idx]], axis=0)

            kps_parts.append(local_pts.astype(np.float32))
            weights_parts.append(local_weights.astype(np.float32))

        if len(kps_parts) == 0:
            raise ValueError("No keypoints sampled from manual tool/target centers.")

        kps_3d = np.concatenate(kps_parts, axis=0)
        weights = np.concatenate(weights_parts, axis=0)
        return kps_3d, weights

    def get_kpst_model_prediction(self, data, return_np=False, inference_num=5):
        pos, feat = data["pos"], data["x"]
        normal = data.get("normal", None)
        if normal is not None:
            feat = torch.concat([feat, normal], axis=-1)
        else:
            feat = torch.concat([feat, pos], axis=-1)
        dtraj, text_feat = data["dtraj"], data["text_feat"]
        query_np = dtraj[:, 0, :]

        pos = pos.unsqueeze(0).to(self.device).float()
        feat = feat.unsqueeze(0).to(self.device).float()
        query = query_np.unsqueeze(0).to(self.device).float()
        text_feat = text_feat.unsqueeze(0).to(self.device).float()

        with cuda_autocast(self.cfg.get("use_amp", True), self.device):
            traj_prediction = self.kpst_model.inference(
                pos,
                feat,
                text_feat,
                query,
                num_sample=inference_num,
            ).squeeze(0)
        traj_prediction = traj_prediction.transpose(0, 1)
        qry = query.unsqueeze(-2).expand(traj_prediction.shape[0], -1, -1, -1)
        kpst = torch.cat([qry, traj_prediction], -2)

        dist = torch.mean(torch.sum(torch.norm(kpst[:, :, :-1] - kpst[:, :, 1:], dim=-1), dim=-1), dim=-1)
        uid = torch.argmax(dist, dim=0)
        kpst = kpst[uid : uid + 1]
        print(f"kpst_average_length = {dist[uid]}")

        if return_np:
            kpst = kpst.detach().cpu().numpy()
        return kpst

    def get_kpst_prediction(self, pcd, kps_3d, return_np=False):
        qry_pos = kps_3d[:, np.newaxis, :]
        pcd_coord = np.array(pcd.points)
        pcd_feat = np.array(pcd.colors)
        coord, feat, _ = crop_pc(
            pcd_coord,
            pcd_feat,
            None,
            "test",
            self.args.voxel_size,
            self.args.voxel_max,
            variable=False,
            voxel_downsample_bar=0.02,
            mask=None,
            mask_ratio=None,
        )
        normal = estimate_normals_o3d(coord, k_est=30)
        data = {
            "pos": coord,
            "x": feat,
            "normal": normal,
            "dtraj": qry_pos,
            "text_feat": self.desc_feat,
        }
        data = self.data_transform(data)
        norm_coord = qry_pos.mean(0).mean(0)
        kpst = self.get_kpst_model_prediction(data, return_np=return_np)

        if return_np:
            kpst = kpst + norm_coord[np.newaxis, np.newaxis, np.newaxis, :]
        else:
            kpst = kpst + torch.from_numpy(norm_coord).to(self.device)
            kpst = kpst.float()
        return kpst

    def rigid_transform_3d(self, A, B, weights=None, weight_threshold=0):
        bs = A.shape[0]
        if weights is None:
            weights = torch.ones_like(A[:, :, 0])
        weights = weights.clone()
        weights[weights < weight_threshold] = 0

        centroid_A = torch.sum(A * weights[:, :, None], dim=1, keepdim=True) / (
            torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-6
        )
        centroid_B = torch.sum(B * weights[:, :, None], dim=1, keepdim=True) / (
            torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-6
        )

        Am = A - centroid_A
        Bm = B - centroid_B
        Weight = torch.diag_embed(weights)
        H = Am.permute(0, 2, 1) @ Weight @ Bm
        try:
            U, _, Vh = torch.linalg.svd(H)
            Vt = Vh.transpose(-2, -1)
            delta_UV = torch.det(Vt @ U.permute(0, 2, 1))
            eye = torch.eye(3, device=A.device, dtype=A.dtype)[None, :, :].expand(bs, -1, -1).clone()
            eye[:, -1, -1] = delta_UV
            R = Vt @ eye @ U.permute(0, 2, 1)
            t = centroid_B.permute(0, 2, 1) - R @ centroid_A.permute(0, 2, 1)
            return R, t, True
        except Exception:
            print("Fail to Generation.")
            eye = torch.eye(3, device=self.device)[None, :, :].expand(bs, -1, -1).clone()
            zero = torch.zeros(bs, 3, 1, device=self.device)
            return eye, zero, False

    def get_motion_planning(self, kpst, weights, plan_step=1):
        if plan_step > kpst.shape[2]:
            raise ValueError(f"plan_step={plan_step} should be smaller than KPST.Length={kpst.shape[2]}")
        if weights.ndim == 1:
            weights = weights[None, :].expand(kpst.shape[0], -1)
        if plan_step == 0:
            return []
        n_plan = int(plan_step)
        n_sample, n_query = kpst.shape[:2]
        pcd_A = kpst[:, :, :n_plan].permute(2, 0, 1, 3).reshape(n_plan * n_sample, n_query, 3)
        pcd_B = kpst[:, :, 1:n_plan + 1].permute(2, 0, 1, 3).reshape(n_plan * n_sample, n_query, 3)
        weights_b = weights.unsqueeze(0).expand(n_plan, -1, -1).reshape(n_plan * n_sample, n_query).clone()
        R, t, success = self.rigid_transform_3d(pcd_A, pcd_B, weights=weights_b)
        R_np = R.view(n_plan, n_sample, 3, 3).detach().cpu().numpy()
        t_np = t.view(n_plan, n_sample, 3, 1).detach().cpu().numpy()
        return [(R_np[i], t_np[i], success) for i in range(n_plan)]

    def kpst_motion_execution(
        self,
        rgb_image,
        depth_image,
        gripper_pos,
        area_bound=None,
        policy_radius=0.08,
        policy_env="voxel",
        policy_kps_max=256,
        plan_step=1,
        commit="",
        round_id=0,
        vis_dir=None,
        query_2d=None,
        tool_2d=None,
        target_2d=None,
    ):
        print(f"KPST-MOTION EXECUTION, Description=[{self.desc}].")
        self.gripper_2d_pos = gripper_pos
        robot_mask = self.segment_robot_body(rgb_image, vis_dir=vis_dir, commit=f"{commit}_round{round_id}")
        pcd, gripper_3d_pos, pcd_org = self.geometric_generation(
            rgb_image,
            depth_image,
            gripper_pos,
            mask=robot_mask,
            area_bound=area_bound,
        )

        if tool_2d is not None and target_2d is not None:
            src_pcd = pcd if policy_env == "voxel" else pcd_org
            tool_3d = self.resolve_click_to_3d_point(
                np.asarray(tool_2d, dtype=np.float32).reshape(2),
                pcd_scene=pcd_org,
                depth_image=depth_image,
                label="tool",
            )
            target_3d = self.resolve_click_to_3d_point(
                np.asarray(target_2d, dtype=np.float32).reshape(2),
                pcd_scene=pcd_org,
                depth_image=depth_image,
                label="target",
            )
            if tool_3d is None:
                raise ValueError("Manual tool point failed to backproject/snap to 3D.")
            if target_3d is None:
                raise ValueError("Manual target point failed to backproject/snap to 3D.")

            tool_count = int(round(policy_kps_max * 0.75))
            target_count = int(policy_kps_max - tool_count)
            kps_3d, weights = self.get_kps_3d_by_centers(
                src_pcd,
                centers_3d=[tool_3d, target_3d],
                counts=[tool_count, target_count],
                radius=policy_radius,
            )
            print(
                f"[manual_kps] tool_count={tool_count} target_count={target_count} "
                f"tool_3d={np.round(tool_3d, 6)} target_3d={np.round(target_3d, 6)}"
            )
        elif query_2d is not None and len(query_2d) > 0:
            query_2d = np.asarray(query_2d, dtype=np.float32).reshape(-1, 2)
            kps_list = []
            for hw in query_2d:
                p3 = self.find_corresponding_3d_point(hw, pcd_scene=pcd_org, depth_image=depth_image)
                if p3 is not None:
                    kps_list.append(np.asarray(p3, dtype=np.float32).reshape(3))
            if len(kps_list) == 0:
                raise ValueError("All manual query points failed to backproject/snap to 3D.")
            kps_3d = np.stack(kps_list, axis=0)
            weights = np.ones((kps_3d.shape[0],), dtype=np.float32)
        else:
            # src_pcd = pcd if policy_env == "voxel" else pcd_org
            # kps_3d, weights = self.get_kps_3d(src_pcd, gripper_3d_pos, radius=policy_radius, kps_max=policy_kps_max)
            src_pcd = pcd if policy_env == "voxel" else pcd_org
            kps_3d, weights = self.get_kps_3d(src_pcd, gripper_3d_pos, radius=policy_radius, kps_max=policy_kps_max)

            # kps_3d, _ = self.get_kps_3d(
            #     src_pcd,
            #     gripper_3d_pos,
            #     radius=policy_radius,
            #     kps_max=policy_kps_max,
            # )

            # # 用“第二次点击的 query 点”对应的 3D 点作为倒水参考点
            # weights = self.reweight_kps_for_pour(
            #     kps_3d,
            #     gripper_3d_pos,
            #     sigma=0.02,
            #     top_scale=100.0,
            #     bottom_scale=0.02,
            #     up_axis="camera_y_negative",
            #     slope_alpha=6.0,
            # )

            


        kpst = self.get_kpst_prediction(pcd, kps_3d, return_np=False)
        weights = torch.Tensor(weights / np.sum(weights)).to(self.device)
        motion_plan = self.get_motion_planning(kpst, weights, plan_step=plan_step)

        vis_result = None
        if vis_dir is not None:
            vis_result = self.save_exec_data_to_dir(
                kpst.detach().cpu().numpy(),
                gripper_3d_pos,
                motion_plan,
                pcd,
                vis_dir=vis_dir,
                round_id=round_id,
                commit=commit,
            )
        return motion_plan, vis_result

    def save_exec_data_to_dir(self, vis_kpst, gripper_3d_pos, motion_plan, pcd_org, vis_dir, round_id=0, commit=""):
        _ensure_dir(vis_dir)
        pcd_numpy = np.concatenate([np.asarray(pcd_org.points), np.asarray(pcd_org.colors)], axis=-1)
        result = {
            "description": self.desc,
            "model": self.args.pretrained_path,
            "inference_num": 1,
            "traj_prediction": vis_kpst,
            "pcd": pcd_numpy,
            "gripper_3d_pos": gripper_3d_pos,
            "motion_plan": motion_plan,
        }
        suffix = f"_{commit}" if commit else ""
        save_path = os.path.join(vis_dir, f"robot_exec_round_{round_id:02d}{suffix}.pkl")
        print(f"Saved to {save_path}")
        save_pickle(save_path, result)
        return result


def run_rollout(exec_model, args):
    exec_model.set_desc(args.desc)

    use_local_frame = bool(args.rgb_path and args.depth_path and args.K_path)

    if not use_local_frame:
        if args.remote_host:
            camera_client.REMOTE_HOST = args.remote_host
        if args.remote_port:
            camera_client.PORT = args.remote_port

    if args.t_base_cam_path:
        T_cam_base = np.load(args.t_base_cam_path).astype(np.float64)
    else:
        T_cam_base = np.array(
            [
                [ 0.78725515, -0.38178179,  0.48422308, 0.3601234 ],
                [-0.61547739, -0.43857907,  0.65485569, -0.57696624],
                [-0.03764187, -0.81356688, -0.58025169,  0.52996063],
                [ 0.0,          0.0,          0.0,        1.0        ]
            ],
            dtype=np.float64,
        )

    gripper_2d_pos = None
    tool_2d_pos = None
    target_2d_pos = None

    num_rounds = 1 if use_local_frame else int(args.rollout_rounds)

    for round_id in range(num_rounds):
        if use_local_frame:
            print(f"[ROUND {round_id}] loading local rgb/depth/K...")
            frame = _load_local_frame(
                args.rgb_path,
                args.depth_path,
                args.K_path,
                depth_scale_local=args.depth_scale_local,
            )
            print(f"[ROUND {round_id}] local frame loaded.")
        else:
            print(f"[ROUND {round_id}] requesting frame...")
            frame = camera_client.get_frame_from_server()
            if frame is None:
                raise RuntimeError("Failed to get frame from camera server.")
            print(f"[ROUND {round_id}] frame received.")
        rgb_bgr, depth_u16, K, depth_scale = frame
        rgb_image = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        depth_image = depth_u16.astype(np.float32) * float(depth_scale)
        cv2.imwrite(os.path.join(args.save_dir, f"rgb_{round_id:06d}.png"), rgb_bgr)
        if depth_u16.dtype == np.float32 or depth_u16.dtype == np.float64:
            np.save(os.path.join(args.save_dir, f"depth_{round_id:06d}.npy"), depth_u16.astype(np.float32))
        else:
            cv2.imwrite(os.path.join(args.save_dir, f"depth_{round_id:06d}.png"), depth_u16.astype(np.uint16))
        np.save(os.path.join(args.save_dir, f"K_{round_id:06d}.npy"), K.astype(np.float32))

        exec_model.set_camera(K, H=rgb_image.shape[0], W=rgb_image.shape[1])

        print(f"[ROUND {round_id}] waiting for gripper reference click...")
        gripper_wh = KPSTExecutor.display_and_capture_points(
            rgb_image,
            title=f"round {round_id} gripper ref (click ONE, close window)",
        )
        if gripper_wh is None or len(gripper_wh) < 1:
            raise ValueError("You must click one gripper point.")
        gripper_2d_pos = np.array([gripper_wh[0, 1], gripper_wh[0, 0]], dtype=np.float32)

        print(f"[ROUND {round_id}] waiting for tool click...")
        tool_wh = KPSTExecutor.display_and_capture_points(
            rgb_image,
            title=f"round {round_id} tool point (click ONE, close window)",
        )
        if tool_wh is None or len(tool_wh) < 1:
            raise ValueError("You must click one tool point.")
        tool_2d_pos = np.array([tool_wh[0, 1], tool_wh[0, 0]], dtype=np.float32)

        print(f"[ROUND {round_id}] waiting for target click...")
        target_wh = KPSTExecutor.display_and_capture_points(
            rgb_image,
            title=f"round {round_id} target point (click ONE, close window)",
        )
        if target_wh is None or len(target_wh) < 1:
            raise ValueError("You must click one target point.")
        target_2d_pos = np.array([target_wh[0, 1], target_wh[0, 0]], dtype=np.float32)

        # if round_id == 0 or query_2d is None:
        #     query_wh = KPSTExecutor.display_and_capture_points(
        #         rgb_image,
        #         title="query points (click MANY, close window)",
        #     )
        #     if query_wh is None or len(query_wh) < 1:
        #         raise ValueError("You must click at least one query point.")
        #     query_2d = np.stack([query_wh[:, 1], query_wh[:, 0]], axis=1).astype(np.float32)

        round_tag = f"{args.commit}_round{round_id:02d}" if args.commit else f"round{round_id:02d}"
        motion_plan, _ = exec_model.kpst_motion_execution(
            rgb_image,
            depth_image,
            gripper_pos=gripper_2d_pos,
            area_bound=None,
            policy_radius=args.policy_radius,
            policy_env=args.policy_env,
            policy_kps_max=args.policy_kps_max,
            plan_step=args.plan_step,
            commit=round_tag,
            round_id=round_id,
            vis_dir=args.save_dir,
            query_2d=None,
            tool_2d=tool_2d_pos,
            target_2d=target_2d_pos,
        )


        gripper_ref_3d_cam = pixel_to_cam_3d(
            gripper_2d_pos,
            depth_image,
            K,
            depth_search_radius=2,
        )
        print(f"[ROUND {round_id}] gripper_ref_3d_cam = {np.round(gripper_ref_3d_cam, 6)}")

        # print(f"[ROUND {round_id}] Motion Plan len={len(motion_plan)}")

        # actions = motion_plan_to_actions(motion_plan, T_cam_base)

        actions = motion_plan_cam_to_base_via_ref_point(
            motion_plan=motion_plan,
            T_cam_base=T_cam_base,
            ref_point_cam=gripper_ref_3d_cam,
        )

        for action_idx, action in enumerate(actions):
            # print("action: ", action)
            # action["translation"][2] -= 0.005
            # action["translation"][0] -= 0.01

            print(f"[ROUND {round_id}] action[{action_idx}] = {action}")
            if args.send_actions and not use_local_frame:
                ack = camera_client.send_action_to_server(action)
                print(f"[ROUND {round_id}] ack[{action_idx}] = {ack}")



        # 可以离线执行，直接 break掉，或者每次只执行一次
        # gripper_2d_pos = _rollout_points_hw(
        #     K,
        #     depth_image,
        #     np.asarray([gripper_2d_pos], dtype=np.float32),
        #     motion_plan,
        #     rgb_image.shape,
        # )[0]
        # query_2d = _rollout_points_hw(
        #     K,
        #     depth_image,
        #     np.asarray(query_2d, dtype=np.float32),
        #     motion_plan,
        #     rgb_image.shape,
        # )
        # print(f"[ROUND {round_id}] next gripper_hw = {gripper_2d_pos}")


def build_parser():
    parser = argparse.ArgumentParser("KPST rollout executor with roboEngine")
    parser.add_argument("--desc", type=str, required=True)
    parser.add_argument("--voxel_size", type=float, default=0.01)
    parser.add_argument("--voxel_max", type=int, default=2048)
    parser.add_argument("--weight_beta", type=float, default=0.1)
    parser.add_argument("--seg_downsample_ratio", type=int, default=1)
    parser.add_argument("--policy_radius", type=float, default=0.08)
    parser.add_argument("--policy_env", type=str, default="voxel", choices=["voxel", "origin"])
    parser.add_argument("--policy_kps_max", type=int, default=512)
    parser.add_argument("--depth_trunc", type=float, default=1.5, help="depth truncation in meters when building RGBD point cloud")
    parser.add_argument("--mask_dilate_px", type=int, default=4, help="robot mask dilation pixels")
    parser.add_argument(
        "--mask_dilate_mode",
        type=str,
        default="all",
        choices=["all", "no_down"],
        help="mask dilation mode: all directions or left/right/up only (no downward)",
    )
    parser.add_argument("--plan_step", type=int, default=3)
    parser.add_argument("--remove_fly_points", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fly_sor_k", type=int, default=24, help="SOR nb_neighbors")
    parser.add_argument("--fly_sor_std", type=float, default=1.5, help="SOR std_ratio")
    parser.add_argument("--fly_dbscan_eps", type=float, default=0.03, help="DBSCAN eps in meters")
    parser.add_argument("--fly_dbscan_min_points", type=int, default=12, help="DBSCAN min_points")
    parser.add_argument("--fly_min_cluster_size", type=int, default=24, help="minimum kept cluster size")
    parser.add_argument("--fly_keep_largest_k", type=int, default=2, help="always keep top-K largest clusters")
    parser.add_argument("--fly_keep_near_gripper", type=float, default=0.20, help="also keep clusters near gripper (meters)")
    parser.add_argument("--verbose_clean_points", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--rollout_rounds", type=int, default=1)
    parser.add_argument("--remote_host", type=str, default=getattr(camera_client, "REMOTE_HOST", None))
    parser.add_argument("--remote_port", type=int, default=getattr(camera_client, "PORT", 65432))
    parser.add_argument("--send_actions", action="store_true")
    parser.add_argument("--rgb_path", type=str, default=None, help="local RGB image path for offline execution")
    parser.add_argument("--depth_path", type=str, default=None, help="local depth image path for offline execution")
    parser.add_argument("--K_path", type=str, default=None, help="local camera intrinsic .npy path for offline execution")
    parser.add_argument(
        "--depth_scale_local",
        type=float,
        default=1000.0,
        help="local integer depth unit denominator, e.g. 1000 means depth_meter = depth_raw / 1000",
    )
    parser.add_argument("--t_base_cam_path", type=str, default=None)
    parser.add_argument("--commit", type=str, default="")
    parser.add_argument("--save_dir", type=str, default="/home/ljx/文档/work/general_flow/script/demo_real_4")
    parser.add_argument(
        "-p",
        "--pretrained_path",
        type=str,
        default="log/kpst_hoi4d/ScaleGFlow-B/checkpoint/ckpt_best_train_scalegflow_b.pth",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args, opts = parser.parse_known_args()
    args.cfg = "/".join(args.pretrained_path.split("/")[:-2] + ["cfg.yaml"])

    print(args.cfg)
    cfg = load_easyconfig_from_yaml(args.cfg)
    cfg.update(opts)
    if cfg.seed is None:
        cfg.seed = 0

    _ensure_dir(args.save_dir)
    exec_model = KPSTExecutor(args, cfg)

    try:
        run_rollout(exec_model, args)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        traceback.print_exc()
        raise


# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout.py \
#   --desc "knife cut fruit" \
#   --pretrained_path /home/ljx/文档/work/general_flow_2/log/kpst_hoi4d/train-EarlyRegPNX-b-20260301013839--Y3nEb7LNfJBitmwkQfV6G7/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260301013839--Y3nEb7LNfJBitmwkQfV6G7.pth \
#   --rollout_rounds 1 \
#   --send_actions


# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout.py \
#   --desc "hand pickup cup" \
#   --pretrained_path /home/ljx/文档/work/general_flow_2/log/kpst_hoi4d/train-EarlyRegPNX-b-20260301013839--Y3nEb7LNfJBitmwkQfV6G7/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260301013839--Y3nEb7LNfJBitmwkQfV6G7.pth \
#   --rollout_rounds 1 



# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout.py   --desc "cup dump blue-cup"  \
# --pretrained_path /home/ljx/文档/work/general_flow_2/log/kpst_hoi4d/train-EarlyRegPNX-b-20260301013839--Y3nEb7LNfJBitmwkQfV6G7/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260301013839--Y3nEb7LNfJBitmwkQfV6G7.pth   \
# --rollout_rounds 1 --send_actions




# 


# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout.py   --desc "knife cut fruit"  --pretrained_path /home/ljx/文档/work/general_flow/results/ckpt/sota_1/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260306141730--fLNq7fSNDFmZexkyCrvMb8.pth   --rollout_rounds 1 --send_actions

# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout.py   --desc "hand open oven"  --pretrained_path /home/ljx/文档/work/general_flow/results/ckpt/sota_1/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260306141730--fLNq7fSNDFmZexkyCrvMb8.pth   --rollout_rounds 1 --send_actions

# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout.py   --desc "hand close oven"  --pretrained_path /home/ljx/文档/work/general_flow/results/ckpt/sota_1/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260306141730--fLNq7fSNDFmZexkyCrvMb8.pth   --rollout_rounds 1 --send_actions

# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout.py   --desc "hand pickup basket"  --pretrained_path /home/ljx/文档/work/general_flow/results/ckpt/sota_1/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260306141730--fLNq7fSNDFmZexkyCrvMb8.pth   --rollout_rounds 1 --send_actions
# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout.py   --desc "hand putdown cup"  --pretrained_path /home/ljx/文档/work/general_flow/results/ckpt/sota_1/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260306141730--fLNq7fSNDFmZexkyCrvMb8.pth   --rollout_rounds 1 --send_actions
# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout.py   --desc "hand press the-bottle"  --pretrained_path /home/ljx/文档/work/general_flow/results/ckpt/sota_1/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260306141730--fLNq7fSNDFmZexkyCrvMb8.pth   --rollout_rounds 1 --send_actions




# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout.py   --desc "cup dump blue-cup"  --pretrained_path /home/ljx/文档/work/general_flow/results/ckpt/sota_1/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260306141730--fLNq7fSNDFmZexkyCrvMb8.pth   --rollout_rounds 1 --send_actions


# [ROUND 0] action[0] = {'mode': 'cart_delta_se3', 'success': True, 'rotation': array([[ 0.99946283,  0.02982911, -0.01358774],
#        [-0.02944371,  0.99918183,  0.02773078],
#        [ 0.0144037 , -0.027316  ,  0.99952321]]), 'translation': array([0.00124624, 0.00025807, 0.00862317])}
# [ROUND 0] ack[0] = {'ok': True}
# [ROUND 0] action[1] = {'mode': 'cart_delta_se3', 'success': True, 'rotation': array([[ 0.99957497,  0.02317911, -0.01768763],
#        [-0.02270155,  0.9993845 ,  0.026748  ],
#        [ 0.01829665, -0.02633519,  0.99948574]]), 'translation': array([ 0.00325822, -0.00177338,  0.00981965])}
# [ROUND 0] ack[1] = {'ok': True}
# [ROUND 0] action[2] = {'mode': 'cart_delta_se3', 'success': True, 'rotation': array([[ 0.99985683,  0.00866401, -0.01455217],
#        [-0.00853704,  0.99992522,  0.00877924],
#        [ 0.0146269 , -0.00865403,  0.99985572]]), 'translation': array([ 0.00436856, -0.00269381,  0.00692634])}




# [ROUND 1] action[0] = {'mode': 'cart_delta_se3', 'success': True, 'rotation': array([[ 0.99979274,  0.01971055,  0.00509787],
#        [-0.01992577,  0.99872805,  0.04631691],
#        [-0.00417848, -0.04640886,  0.99891376]]), 'translation': array([0.00471819, 0.0015216 , 0.01255724])}
# [ROUND 1] ack[0] = {'ok': True}
# [ROUND 1] action[1] = {'mode': 'cart_delta_se3', 'success': True, 'rotation': array([[ 9.99705416e-01,  1.64509999e-03, -2.42245596e-02],
#        [-4.65341033e-06,  9.97715636e-01,  6.75574886e-02],
#        [ 2.42804023e-02, -6.75375863e-02,  9.97421709e-01]]), 'translation': array([0.00181519, 0.00062336, 0.01176539])}
# [ROUND 1] ack[1] = {'ok': True}
# [ROUND 1] action[2] = {'mode': 'cart_delta_se3', 'success': True, 'rotation': array([[ 0.9986444 , -0.05181641,  0.00495168],
#        [ 0.05182516,  0.99865483, -0.00168448],
#        [-0.00485793,  0.0019384 ,  0.99998666]]), 'translation': array([-0.00138105, -0.00038399,  0.0088102 ])}
# [ROUND 1] ack[2] = {'ok': True}



# [ROUND 2] action[0] = {'mode': 'cart_delta_se3', 'success': True, 'rotation': array([[ 0.99818661,  0.00905253,  0.05951079],
#        [-0.01041832,  0.99968838,  0.02267917],
#        [-0.05928696, -0.02325814,  0.99796991]]), 'translation': array([0.00364631, 0.00241169, 0.01331735])}
# [ROUND 2] ack[0] = {'ok': True}
# [ROUND 2] action[1] = {'mode': 'cart_delta_se3', 'success': True, 'rotation': array([[ 0.99831939, -0.02057344,  0.05417801],
#        [ 0.02236075,  0.99921845, -0.03259852],
#        [-0.0534652 ,  0.03375501,  0.99799908]]), 'translation': array([0.00390787, 0.00060334, 0.01173843])}
# [ROUND 2] ack[1] = {'ok': True}
# [ROUND 2] action[2] = {'mode': 'cart_delta_se3', 'success': True, 'rotation': array([[ 0.99943543, -0.01942629,  0.02740661],
#        [ 0.02051623,  0.99898649, -0.04005888],
#        [-0.02660043,  0.04059881,  0.99882124]]), 'translation': array([ 0.00316058, -0.00057235,  0.00635454])}
# [ROUND 2] ack[2] = {'ok': True}


# python /home/ljx/文档/work/general_flow/aff_exec_robo_rollout_OO_human.py \
#   --desc "cup dump blue-cup" \
#   --pretrained_path /home/ljx/文档/work/general_flow/results/ckpt/sota_1/checkpoint/ckpt_best_train-EarlyRegPNX-b-20260306141730--fLNq7fSNDFmZexkyCrvMb8.pth \
#   --rgb_path /home/ljx/文档/work/general_flow/script/demo_real/rgb_000001.png \
#   --depth_path /home/ljx/文档/work/general_flow/script/demo_real/depth_000001.png \
#   --K_path /home/ljx/文档/work/general_flow/script/demo_real/K_000001.npy \
#   --depth_scale_local 1000.0 \
#   --save_dir /home/ljx/文档/work/general_flow/script/demo_offline
