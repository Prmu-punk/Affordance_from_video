import numpy as np
import open3d as o3d



def filter_kpst_long_trajectories(
    kpst_3d: np.ndarray,
    max_total_len: float = 0.60,   # 轨迹总长度上限（米）
    max_step: float = 0.12,        # 任意相邻帧最大步长（米）
    max_disp: float = 0.35,        # 起点到终点位移上限（米）
    max_outlier_step_ratio: float = 0.35,  # 允许“很大步长”的比例上限（比如 <=35%）
    outlier_step_thr: float = 0.08,        # 认为“大步长”的阈值（米）
):
    """
    过滤“非常长/非常跳”的轨迹：
      - total_len 太长 -> 丢
      - 任意 step 太大 -> 丢
      - 起终点位移太大 -> 丢
      - 大步长比例太高 -> 丢
    返回: kpst_3d_filtered, keep_mask
    """
    if kpst_3d is None or kpst_3d.shape[0] == 0:
        return kpst_3d, np.zeros((0,), dtype=bool)

    # steps: (N, T-1)
    steps = np.linalg.norm(kpst_3d[:, 1:] - kpst_3d[:, :-1], axis=-1)
    total_len = steps.sum(axis=1)                   # (N,)
    max_step_each = steps.max(axis=1)               # (N,)
    disp = np.linalg.norm(kpst_3d[:, -1] - kpst_3d[:, 0], axis=-1)  # (N,)

    # 大步长比例
    big_ratio = (steps > float(outlier_step_thr)).mean(axis=1)

    keep = (
        (total_len <= float(max_total_len)) &
        (max_step_each <= float(max_step)) &
        (disp <= float(max_disp)) &
        (big_ratio <= float(max_outlier_step_ratio))
    )
    return kpst_3d[keep], keep

def filter_bg_remove_islands(
    bg_xyz: np.ndarray,
    bg_rgb: np.ndarray,
    fg_xyz: np.ndarray,              # = tool_xyz + other_xyz
    max_fg_dist: float = 0.6,       # bg 点到前景最近距离阈值（米），越小越“贴近物体”
    dbscan_eps: float = 0.03,        # DBSCAN eps（米）
    dbscan_min_points: int = 30,     # DBSCAN 最小点数
    keep_largest_cluster: bool = True
):
    """
    目标：去掉离前景很远的 bg 孤岛（你图里红框两坨）
    """
    if bg_xyz is None or bg_xyz.shape[0] == 0:
        return bg_xyz, bg_rgb
    if fg_xyz is None or fg_xyz.shape[0] == 0:
        return bg_xyz, bg_rgb

    # --- Step1: 距离前景门限（最有效，专治“离老远的背景块”）---
    p_bg = o3d.geometry.PointCloud()
    p_bg.points = o3d.utility.Vector3dVector(bg_xyz.astype(np.float32))
    p_fg = o3d.geometry.PointCloud()
    p_fg.points = o3d.utility.Vector3dVector(fg_xyz.astype(np.float32))

    # 每个 bg 点到 fg 的最近距离
    d = np.asarray(p_bg.compute_point_cloud_distance(p_fg), dtype=np.float32)  # (Nb,)
    keep = d <= float(max_fg_dist)

    bg_xyz2 = bg_xyz[keep]
    bg_rgb2 = bg_rgb[keep] if bg_rgb is not None and bg_rgb.shape[0] == bg_xyz.shape[0] else bg_rgb

    if bg_xyz2.shape[0] == 0:
        return bg_xyz2, bg_rgb2

    # --- Step2: DBSCAN 聚类，只保留最大簇（去残留孤岛）---
    if keep_largest_cluster:
        p2 = o3d.geometry.PointCloud()
        p2.points = o3d.utility.Vector3dVector(bg_xyz2.astype(np.float32))
        labels = np.array(
            p2.cluster_dbscan(eps=float(dbscan_eps), min_points=int(dbscan_min_points), print_progress=False),
            dtype=np.int32
        )
        # -1 是噪声
        valid = labels >= 0
        if valid.any():
            labels_v = labels[valid]
            counts = np.bincount(labels_v)
            best = int(np.argmax(counts))
            keep2 = (labels == best)
            bg_xyz2 = bg_xyz2[keep2]
            if bg_rgb2 is not None and bg_rgb2.shape[0] == keep2.shape[0]:
                bg_rgb2 = bg_rgb2[keep2]

    return bg_xyz2, bg_rgb2


def remove_fly_points_xyzrgb(
    xyz: np.ndarray,
    rgb: np.ndarray,
    z_min: float = 0.05,
    z_max: float = 2.0,
    # 统计离群
    use_statistical: bool = True,
    nb_neighbors: int = 30,
    std_ratio: float = 2.0,
    # 半径离群
    use_radius: bool = True,
    radius: float = 0.03,
    min_neighbors: int = 6,
):
    """
    三段式去飞点：
    (1) 硬阈值：去 NaN/Inf，去 Z 不合理
    (2) StatisticalOutlierRemoval
    (3) RadiusOutlierRemoval
    """
    if xyz is None or xyz.shape[0] == 0:
        return xyz, rgb

    # --- (1) hard filters ---
    xyz = xyz.astype(np.float32, copy=False)
    rgb = rgb.astype(np.float32, copy=False) if rgb is not None else None

    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    if rgb is not None: rgb = rgb[finite]

    z = xyz[:, 2]
    keep_z = (z > float(z_min)) & (z < float(z_max))
    xyz = xyz[keep_z]
    if rgb is not None: rgb = rgb[keep_z]

    if xyz.shape[0] == 0:
        return xyz, rgb

    # --- open3d outlier removal ---
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    if rgb is not None and rgb.shape[0] == xyz.shape[0]:
        pcd.colors = o3d.utility.Vector3dVector(np.clip(rgb, 0.0, 1.0))

    # (2) statistical
    if use_statistical and len(pcd.points) >= max(nb_neighbors, 10):
        pcd, ind = pcd.remove_statistical_outlier(
            nb_neighbors=int(nb_neighbors),
            std_ratio=float(std_ratio),
        )

    # (3) radius
    if use_radius and len(pcd.points) >= max(min_neighbors + 1, 10):
        pcd, ind = pcd.remove_radius_outlier(
            nb_points=int(min_neighbors),
            radius=float(radius),
        )

    xyz2 = np.asarray(pcd.points).astype(np.float32)
    rgb2 = np.asarray(pcd.colors).astype(np.float32) if pcd.has_colors() else None

    if rgb is None:
        return xyz2, rgb
    return xyz2, rgb2


def filter_kpst_trajectory_flypoints(
    kpst_3d: np.ndarray,
    max_step: float = 0.15,      # 每帧最大位移（米），按你数据调
    max_total_jump: float = 1.0  # 总体跳变阈值（米），保险用
):
    """
    过滤轨迹里的“飞点”：某一帧深度异常导致轨迹瞬间跳很远。
    规则：
      - 任意相邻帧位移 > max_step -> 丢该轨迹
      - 或者整体最大帧间位移/总位移异常 -> 丢
    """
    if kpst_3d is None or kpst_3d.shape[0] == 0:
        return kpst_3d, np.zeros((0,), dtype=bool)

    d = np.linalg.norm(kpst_3d[:, 1:] - kpst_3d[:, :-1], axis=-1)  # (N, T-1)
    ok_step = (d <= float(max_step)).all(axis=1)

    # 额外保险：极端跳变
    ok_jump = (np.max(d, axis=1) <= float(max_total_jump))

    keep = ok_step & ok_jump
    return kpst_3d[keep], keep
