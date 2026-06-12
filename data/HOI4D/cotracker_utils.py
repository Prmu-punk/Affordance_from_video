import os
import cv2
import numpy as np
import torch
from dataclasses import dataclass
from typing import Optional, Tuple, Sequence, List

# ----------------------------
# Utils
# ----------------------------




def _union_masks_by_ids(masks, labels, target_ids):
    """masks: list of (H,W) ; labels: list of int"""
    if masks is None or labels is None or len(masks) == 0:
        return None, None
    H, W = masks[0].shape
    id2mask = {int(labels[i]): (masks[i] > 0).astype(np.uint8) for i in range(len(labels))}
    union = np.zeros((H, W), np.uint8)
    used = []
    for tid in target_ids:
        tid = int(tid)
        if tid in id2mask and id2mask[tid].sum() > 0:
            union |= id2mask[tid]
            used.append(tid)
    return union, id2mask

def _sample_uv_from_mask(mask, n, seed=0):
    """Return (N,2) uv, u=x, v=y."""
    if mask is None or mask.size == 0:
        return np.zeros((0, 2), dtype=np.int32)
    ys, xs = np.where(mask > 0)
    if xs.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int32)
    rng = np.random.RandomState(seed)
    idx = np.arange(xs.shape[0])
    if xs.shape[0] > n:
        idx = rng.choice(idx, size=n, replace=False)
    xs = xs[idx]
    ys = ys[idx]
    return np.stack([xs, ys], axis=1).astype(np.int32)

def _sample_uv_per_id(id2mask, target_ids, n_total, seed=0):
    """
    Sample queries separately from each id mask so we keep pid correspondence.
    Return uv0 (N,2) and pid0 (N,1) float.
    """
    target_ids = [int(x) for x in target_ids if int(x) in id2mask and id2mask[int(x)].sum() > 0]
    if len(target_ids) == 0:
        return np.zeros((0,2), np.int32), np.zeros((0,1), np.float32)

    rng = np.random.RandomState(seed)
    # allocate roughly evenly, but proportional is okay too
    base = max(1, n_total // len(target_ids))
    uv_list = []
    pid_list = []
    for i, hid in enumerate(target_ids):
        n_i = base
        # last id takes remaining
        if i == len(target_ids) - 1:
            n_i = max(1, n_total - sum([u.shape[0] for u in uv_list]))
        uv_i = _sample_uv_from_mask(id2mask[hid], n_i, seed=rng.randint(0, 10**9))
        if uv_i.shape[0] == 0:
            continue
        uv_list.append(uv_i)
        pid_list.append(np.ones((uv_i.shape[0], 1), np.float32) * float(hid))

    if len(uv_list) == 0:
        return np.zeros((0,2), np.int32), np.zeros((0,1), np.float32)

    uv0 = np.concatenate(uv_list, axis=0)
    pid0 = np.concatenate(pid_list, axis=0)
    return uv0, pid0

def _query_tensor_from_uv(uv0, device):
    """
    CoTracker query format: (N,3) = [t0, x(u), y(v)]
    """
    if uv0 is None or uv0.shape[0] == 0:
        return torch.zeros((0, 3), dtype=torch.float32, device=device)
    t0 = np.zeros((uv0.shape[0], 1), dtype=np.float32)
    q = np.concatenate([t0, uv0[:, 0:1].astype(np.float32), uv0[:, 1:2].astype(np.float32)], axis=1)
    return torch.from_numpy(q).to(device)

def _sample_depth_at_uv(depth_img, uv, win=2):
    """
    depth_img: (H,W) uint16
    uv: (N,2) float32
    return depth: (N,) uint16
    """
    H, W = depth_img.shape[:2]
    out = np.zeros((uv.shape[0],), dtype=depth_img.dtype)
    for i in range(uv.shape[0]):
        u = int(round(float(uv[i, 0])))
        v = int(round(float(uv[i, 1])))
        if u < 0 or u >= W or v < 0 or v >= H:
            out[i] = 0
            continue
        d0 = depth_img[v, u]
        if d0 != 0:
            out[i] = d0
            continue
        u0, u1 = max(0, u - win), min(W - 1, u + win)
        v0, v1 = max(0, v - win), min(H - 1, v + win)
        patch = depth_img[v0:v1 + 1, u0:u1 + 1]
        nz = patch[patch > 0]
        out[i] = nz.min() if nz.size > 0 else 0
    return out

def _backproject_uvd_to_xyz(uv, d, K_inv, depth_metric):
    """
    uv: (N,2) float32
    d:  (N,) uint16
    """
    if uv is None or uv.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = (d.astype(np.float32) / float(depth_metric)).reshape(-1, 1)
    uvz = np.concatenate([uv.astype(np.float32) * z, z], axis=1)  # (u*z, v*z, z)
    xyz = (K_inv @ uvz.T).T
    return xyz.astype(np.float32)

def _to_base_camera(xyz_cam_t, ex_base, ex_t):
    """
    camera_t -> camera_base:
        p_base = ex_base @ inv(ex_t) @ p_t
    """
    if xyz_cam_t is None or xyz_cam_t.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    ones = np.ones((xyz_cam_t.shape[0], 1), dtype=np.float32)
    pts_h = np.concatenate([xyz_cam_t, ones], axis=1)
    T = ex_base @ np.linalg.inv(ex_t)
    out = (T @ pts_h.T).T
    return out[:, :3].astype(np.float32)

def _maybe_gripperify_pid_by_uv(uv0, pid0, hand_ids):
    """
    Make it 'gripper-like': split points into two groups by u median.
    Assign pid to hand_ids[0] and hand_ids[1] if available.
    """
    if uv0 is None or uv0.shape[0] == 0:
        return pid0
    if hand_ids is None or len(hand_ids) == 0:
        return pid0
    if len(hand_ids) < 2:
        return np.ones_like(pid0, dtype=np.float32) * float(hand_ids[0])

    u = uv0[:, 0].astype(np.float32)
    med = np.median(u)
    left = (u <= med)
    pid_new = np.empty_like(pid0, dtype=np.float32)
    pid_new[left] = float(hand_ids[0])
    pid_new[~left] = float(hand_ids[1])
    return pid_new



# ==============

def _as_TN2(tracks_uv, T):
    """Accept (T,N,2) or (N,T,2) and return (T,N,2)."""
    tracks = np.asarray(tracks_uv)
    if tracks.ndim != 3 or tracks.shape[-1] != 2:
        raise ValueError(f"tracks_uv must be (T,N,2) or (N,T,2), got {tracks.shape}")
    if tracks.shape[0] == T:
        return tracks
    if tracks.shape[1] == T:
        return np.transpose(tracks, (1, 0, 2))
    raise ValueError(f"tracks_uv time dim mismatch: tracks={tracks.shape}, T={T}")

def _erode_mask(mask_u8, erode_iter):
    if mask_u8 is None:
        return None
    m = (mask_u8.astype(np.uint8) > 0).astype(np.uint8)
    if erode_iter is None or int(erode_iter) <= 0:
        return m
    k = np.ones((3, 3), np.uint8)
    return cv2.erode(m, k, iterations=int(erode_iter))

def _in_mask_with_window(mask_u8, u, v, win):
    """mask_u8: (H,W) uint8 {0,1}; u,v float; win>=0"""
    if mask_u8 is None:
        return True
    H, W = mask_u8.shape[:2]
    uu = int(np.round(u))
    vv = int(np.round(v))
    if win is None or int(win) <= 0:
        if uu < 0 or uu >= W or vv < 0 or vv >= H:
            return False
        return mask_u8[vv, uu] > 0

    r = int(win)
    x0, x1 = max(0, uu - r), min(W - 1, uu + r)
    y0, y1 = max(0, vv - r), min(H - 1, vv + r)
    if x0 > x1 or y0 > y1:
        return False
    return (mask_u8[y0:y1 + 1, x0:x1 + 1] > 0).any()

def _sample_depth(depth_img, u, v, depth_win=0):
    """Return depth value at (u,v) with window fallback. 0/invalid returns 0."""
    if depth_img is None:
        return 0.0
    d = depth_img
    H, W = d.shape[:2]
    uu = int(np.round(u))
    vv = int(np.round(v))
    if uu < 0 or uu >= W or vv < 0 or vv >= H:
        return 0.0

    val = float(d[vv, uu])
    if val > 0:
        return val

    r = int(depth_win) if depth_win is not None else 0
    if r <= 0:
        return 0.0

    x0, x1 = max(0, uu - r), min(W - 1, uu + r)
    y0, y1 = max(0, vv - r), min(H - 1, vv + r)
    patch = d[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
    patch = patch[patch > 0]
    if patch.size == 0:
        return 0.0
    # 用中位数更稳
    return float(np.median(patch))

def _backproject_uvd(u, v, depth_val, K_inv, depth_metric):
    """Backproject (u,v,depth) to camera xyz in meters using K_inv."""
    z = float(depth_val) / float(depth_metric)
    if not np.isfinite(z) or z <= 0:
        return None
    uv1 = np.array([u, v, 1.0], dtype=np.float32)
    xyz = (K_inv.astype(np.float32) @ uv1) * z
    return xyz  # (3,)

def _project_xyz(xyz_cam, K):
    """Project camera xyz -> (u,v) with K."""
    x, y, z = float(xyz_cam[0]), float(xyz_cam[1]), float(xyz_cam[2])
    if not np.isfinite(z) or z <= 1e-8:
        return None
    uvw = K.astype(np.float32) @ np.array([x, y, z], dtype=np.float32)
    u = float(uvw[0] / uvw[2])
    v = float(uvw[1] / uvw[2])
    return u, v



def _parse_int_list(s: str) -> List[int]:
    if s is None:
        return []
    s = str(s).strip()
    if len(s) == 0:
        return []
    out = []
    for p in s.split(','):
        p = p.strip()
        if len(p) == 0:
            continue
        out.append(int(p))
    return out


def sample_uv_from_mask(mask: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """
    mask: (H,W) uint8/bool where 1 means hand.
    return: (N,2) in (u,v) pixel coords (u=x, v=y)
    """
    if mask is None or mask.size == 0:
        return np.zeros((0, 2), dtype=np.int32)
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.where(m > 0)
    if xs.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int32)
    rng = np.random.RandomState(seed)
    idx = np.arange(xs.shape[0])
    if xs.shape[0] > n:
        idx = rng.choice(idx, size=n, replace=False)
    xs = xs[idx]
    ys = ys[idx]
    uv = np.stack([xs, ys], axis=1).astype(np.int32)  # (u,v)
    return uv


def uv_to_query_tensor(uv: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    CoTracker queries: (N,3) [t0, x, y] where x=u, y=v in pixel coordinates.
    """
    if uv is None or uv.shape[0] == 0:
        return torch.zeros((0, 3), dtype=torch.float32, device=device)
    t0 = np.zeros((uv.shape[0], 1), dtype=np.float32)
    q = np.concatenate([t0, uv[:, 0:1].astype(np.float32), uv[:, 1:2].astype(np.float32)], axis=1)
    return torch.from_numpy(q).to(device)


def project_xyz_to_uv(xyz: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    xyz: (N,3) in camera coords of that frame.
    returns (N,2) uv float32
    """
    if xyz is None or xyz.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    pts = xyz.astype(np.float32)
    z = pts[:, 2:3]
    z = np.maximum(z, 1e-6)
    uvw = (K @ pts.T).T
    uv = uvw[:, :2] / z
    return uv.astype(np.float32)


def backproject_uvd_to_xyz(uv: np.ndarray, d: np.ndarray, K_inv: np.ndarray, depth_metric: float) -> np.ndarray:
    """
    uv: (N,2) float32, d: (N,) uint16/float depth image values at those pixels
    output xyz in camera coord: (N,3)
    """
    if uv is None or uv.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = (d.astype(np.float32) / float(depth_metric)).reshape(-1, 1)  # meters
    # u*z, v*z, z
    uvz = np.concatenate([uv.astype(np.float32) * z, z], axis=1)      # (N,3)
    xyz = (K_inv @ uvz.T).T
    return xyz.astype(np.float32)


def sample_depth_at_uv(depth_img: np.ndarray, uv: np.ndarray, win: int = 2) -> np.ndarray:
    """
    depth_img: (H,W) uint16
    uv: (N,2) float32 or int
    returns: (N,) uint16 depth, 0 if not found
    Strategy: take center pixel; if 0 then search small window for nearest non-zero.
    """
    H, W = depth_img.shape[:2]
    out = np.zeros((uv.shape[0],), dtype=depth_img.dtype)
    for i in range(uv.shape[0]):
        u = int(round(float(uv[i, 0])))
        v = int(round(float(uv[i, 1])))
        if u < 0 or u >= W or v < 0 or v >= H:
            out[i] = 0
            continue
        d0 = depth_img[v, u]
        if d0 != 0:
            out[i] = d0
            continue
        # window search
        u0, u1 = max(0, u - win), min(W - 1, u + win)
        v0, v1 = max(0, v - win), min(H - 1, v + win)
        patch = depth_img[v0:v1 + 1, u0:u1 + 1]
        nz = patch[patch > 0]
        out[i] = nz.min() if nz.size > 0 else 0
    return out


def to_base_camera(xyz_cam_t: np.ndarray, ex_base: np.ndarray, ex_t: np.ndarray) -> np.ndarray:
    """
    Transform points from camera_t coord -> camera_base coord.
    This matches your original: base_ex @ inv(ex_t) @ [x,1]
    """
    if xyz_cam_t is None or xyz_cam_t.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    ones = np.ones((xyz_cam_t.shape[0], 1), dtype=np.float32)
    pts_h = np.concatenate([xyz_cam_t.astype(np.float32), ones], axis=1)   # (N,4)
    T = ex_base @ np.linalg.inv(ex_t)
    out = (T @ pts_h.T).T
    return out[:, :3].astype(np.float32)


# ----------------------------
# CoTracker wrapper
# ----------------------------

@dataclass
class CoTrackerConfig:
    device: str = "cuda"
    depth_win: int = 2  # depth fallback window
    min_visible_ratio: float = 0.0  # optional filter


class HandCoTracker:
    """
    Decoupled hand tracker:
      - sample queries on t0 (mask or projected gripper points)
      - run CoTracker -> 2D tracks
      - lift to 3D via depth+intrinsics, optionally transform to base camera coord via extrinsics
    """
    def __init__(self, cotracker_model, cfg: CoTrackerConfig):
        self.kps_tracker = cotracker_model
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.last_keep_idx = None


    @torch.no_grad()
    def track_2d(self, video: np.ndarray, uv0: np.ndarray, vis_dir=None):
        if uv0 is None or uv0.shape[0] == 0:
            return np.zeros((video.shape[0], 0, 2), np.float32), np.zeros((video.shape[0], 0), np.float32)

        self.kps_tracker.eval()

        # ---- model input: follow demo (float 0~255, NO /255) ----
        v = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float().to(self.device)  # (1,T,3,H,W)
        # print("[DBG v]", v.dtype, float(v.min()), float(v.max()), "shape", tuple(v.shape))

        # ---- query: (N,3) [t0, x(u), y(v)] ----
        uv0 = uv0.astype(np.float32)
        t0 = np.zeros((uv0.shape[0], 1), dtype=np.float32)
        query = np.concatenate([t0, uv0[:, 0:1], uv0[:, 1:2]], axis=1)
        query = torch.from_numpy(query).to(self.device)

        pred_tracks, pred_visibility = self.kps_tracker(v, queries=query[None].float())
        # print("pred_tracks.shape:", tuple(pred_tracks.shape), "pred_visibility.shape:", tuple(pred_visibility.shape))

        tracks = pred_tracks[0].detach().cpu().numpy()      # (T,N,2)
        vis = pred_visibility[0].detach().cpu().numpy()     # (T,N)

        # ---- DEBUG: range + step displacement ----
        # T, N = tracks.shape[0], tracks.shape[1]
        # H, W = video.shape[1], video.shape[2]
        # for t in range(T):
        #     mn = tracks[t].min(axis=0)
        #     mx = tracks[t].max(axis=0)
        #     print(f"[DBG tracks range] t={t} u:[{mn[0]:.1f},{mx[0]:.1f}] v:[{mn[1]:.1f},{mx[1]:.1f}] (W,H)=({W},{H})")
        # for t in range(1, T):
        #     disp = np.linalg.norm(tracks[t] - tracks[t-1], axis=1)
        #     print(f"[DBG step disp] {t-1}->{t} mean={disp.mean():.2f} p50={np.median(disp):.2f} max={disp.max():.2f}")

        # if vis_dir is not None:
        #     os.makedirs(vis_dir, exist_ok=True)

            # save raw video (cv2)
            # out0 = os.path.join(vis_dir, "raw_video_cv2.mp4")
            # wri = cv2.VideoWriter(out0, cv2.VideoWriter_fourcc(*"mp4v"), 3, (W, H))
            # for t in range(video.shape[0]):
            #     wri.write(video[t][:, :, ::-1])  # RGB->BGR
            # wri.release()
            # print("Saved raw video to", out0)

            # pass
            # Visualizer expects torch video, better uint8
            # from cotracker.utils.visualizer import Visualizer
            # vd = torch.from_numpy(video).permute(0, 3, 1, 2)[None]  # (1,T,3,H,W) uint8 if video is uint8
            # if vd.dtype != torch.uint8:
                # vd = vd.clamp(0, 255).to(torch.uint8)

            # visz = Visualizer(save_dir=vis_dir, linewidth=3, mode='cool', tracks_leave_trace=-1, fps=3)
            # visz.visualize(video=vd, tracks=pred_tracks, visibility=pred_visibility, filename='queries')

        return tracks.astype(np.float32), vis.astype(np.float32)


    def lift_tracks_to_3d(
        self,
        tracks_uv,
        depths,
        K_inv,
        K,
        depth_metric,
        ex_base,
        ex_list,
        visibility=None,
        hand_masks=None,
        erode_iter=0,
        mask_uv_win=0,
        jump_th=0.10,
    ):
        """
        Args:
            tracks_uv: (T,N,2) or (N,T,2), float/int, pixel coords in each frame
            depths: list/array length T, each (H,W) depth (uint16 / float)
            K_inv: (3,3)
            K: (3,3)
            depth_metric: e.g. 1000.0 (mm->m)
            ex_base: (4,4) world->cam_base
            ex_list: list length T, each (4,4) world->cam_t
            hand_masks: list length T, each (H,W) {0,1} or {0,255}
            erode_iter: erosion iterations
            mask_uv_win: 0 = strict; >0 allows window check
            jump_th: in meters, if consecutive jump > th => drop entire point track
        Returns:
            xyz_base: (N_keep, T, 3) in base camera coordinates (meters)
        """
        # --- normalize inputs ---
        T = len(depths)
        tracks = _as_TN2(tracks_uv, T).astype(np.float32)  # (T,N,2)
        N = tracks.shape[1]

        if len(ex_list) != T:
            raise ValueError(f"ex_list length mismatch: {len(ex_list)} vs T={T}")

        # depth win fallback (optional from cfg)
        depth_win = int(getattr(self.cfg, "depth_win", 0))

        # --- erode masks per frame ---
        masks_eroded = None
        if hand_masks is not None:
            if len(hand_masks) != T:
                raise ValueError(f"hand_masks length mismatch: {len(hand_masks)} vs T={T}")
            masks_eroded = [_erode_mask(hand_masks[t], erode_iter) for t in range(T)]

        ex_base = np.asarray(ex_base, dtype=np.float32)
        ex_base_inv = np.linalg.inv(ex_base).astype(np.float32)

        ex_list = [np.asarray(e, dtype=np.float32) for e in ex_list]
        ex_inv_list = [np.linalg.inv(e).astype(np.float32) for e in ex_list]

        # --- lift ---
        xyz_base = np.zeros((N, T, 3), dtype=np.float32)
        valid = np.ones((N, T), dtype=bool)

        for t in range(T):
            dimg = depths[t]
            if dimg is None:
                valid[:, t] = False
                continue

            for n in range(N):
                u, v = float(tracks[t, n, 0]), float(tracks[t, n, 1])

                # 1) mask gate (eroded)
                if masks_eroded is not None:
                    if not _in_mask_with_window(masks_eroded[t], u, v, mask_uv_win):
                        valid[n, t] = False
                        continue

                # 2) sample depth
                dval = _sample_depth(dimg, u, v, depth_win=depth_win)
                if dval <= 0:
                    valid[n, t] = False
                    continue

                # 3) backproject to cam_t
                xyz_t = _backproject_uvd(u, v, dval, K_inv, depth_metric)
                if xyz_t is None:
                    valid[n, t] = False
                    continue

                # 4) cam_t -> world -> cam_base
                p_cam_t = np.array([xyz_t[0], xyz_t[1], xyz_t[2], 1.0], dtype=np.float32)
                p_world = ex_inv_list[t] @ p_cam_t
                p_base = ex_base @ p_world
                xyz_base[n, t, :] = p_base[:3]

                # 5) forward-project check: base->world->cam_t->uv, must be inside eroded mask
                if masks_eroded is not None:
                    p_world2 = ex_base_inv @ np.array([p_base[0], p_base[1], p_base[2], 1.0], dtype=np.float32)
                    p_cam_t2 = ex_list[t] @ p_world2
                    uv2 = _project_xyz(p_cam_t2[:3], K)
                    if uv2 is None:
                        valid[n, t] = False
                        continue
                    u2, v2 = uv2
                    if not _in_mask_with_window(masks_eroded[t], u2, v2, mask_uv_win):
                        valid[n, t] = False
                        continue

        # --- jump filter (drop entire point track) ---
        if jump_th is not None and float(jump_th) > 0:
            th = float(jump_th)
            for n in range(N):
                ok = valid[n, :]
                if ok.sum() < 2:
                    continue
                # check consecutive valid segments
                for t in range(1, T):
                    if not (ok[t - 1] and ok[t]):
                        continue
                    dist = float(np.linalg.norm(xyz_base[n, t, :] - xyz_base[n, t - 1, :]))
                    if dist > th:
                        # drop whole trajectory for this point
                        valid[n, :] = False
                        break

        # --- keep only points valid for ALL frames (你要求“否则这个点就不要了”) ---
        keep = valid.all(axis=1)  # (N,)
        self.last_keep_idx = keep

        xyz_keep = xyz_base[keep, :, :]  # (N_keep,T,3)
        return xyz_keep
