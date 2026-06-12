import os
import torch
import pdb
import numpy as np 
import pandas as pd
from tqdm import tqdm

from PIL import Image
import cv2
import json
import time
import open3d as o3d
import argparse
import scipy.ndimage
from base64 import b64encode

from plyfile import PlyData
import sys
sys.path.append('/home/ljx/文档/work/general_flow/')
sys.path.append('/home/ljx/文档/work/general_flow/data/RVideo')

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from cotracker.utils.visualizer import Visualizer, read_video_from_path
from cotracker.predictor import CoTrackerPredictor


from sam2.sam2_image_predictor import SAM2ImagePredictor 
from sam2.build_sam import build_sam2_video_predictor, build_sam2

# from tool_repos.FastSAM.fastsam import FastSAM
# from fastsam_prompt import FastSAMPrompt
from dino_hoi_detector import GroundingDINODetector
from ego_hoi_detector import EgoHOIDetector  # legacy
import traceback
import matplotlib.pyplot as plt

# FPS = 15

import numpy as np
import cv2

from utils import remove_fly_points_xyzrgb, filter_bg_remove_islands, filter_kpst_long_trajectories

def keep_top_ratio(mask: np.ndarray, keep_ratio: float = 0.4) -> np.ndarray:
    """
    仅保留 mask 在自身 bbox 中的上 keep_ratio 部分。
    keep_ratio=0.30 => 过滤掉下面 70%
    """
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        return m

    ys, xs = np.where(m > 0)
    y0, y1 = int(ys.min()), int(ys.max())
    h = y1 - y0 + 1
    cut_y = y0 + int(h * keep_ratio)  # cut_y 以下全删

    out = m.copy()
    out[cut_y:, :] = 0
    return out





def get_camera(camera_in, W, H):
    """Build Open3D intrinsic that matches the actual image resolution (W,H)."""
    camera = o3d.camera.PinholeCameraIntrinsic()
    camera.set_intrinsics(
        int(W), int(H),
        float(camera_in[0, 0]), float(camera_in[1, 1]),
        float(camera_in[0, 2]), float(camera_in[1, 2]),
    )
    return camera



def save_video(video_save_fp, video):
    video_np = video.squeeze(0).permute(0, 2, 3, 1).numpy()
    # pdb.set_trace()
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(video_save_fp, fourcc, 30, (1920, 1080))
    for frame in video_np:
        frame_bgr = cv2.cvtColor(np.uint8(frame), cv2.COLOR_RGB2BGR) 
        video_writer.write(frame_bgr)
    video_writer.release()


class EgoHOIAnalysts(object):

    def __init__(self, 
                 fastsam_fp='/home/ljx/文档/work/general_flow/tool_repos/FastSAM/weights/FastSAM-x.pt', 
                 tracker_pth = '/home/ljx/文档/work/general_flow/tool_repos/co-tracker/checkpoints/cotracker_stride_8_wind_16.pth',
                 downsample_ratio=1,     # for faster inference
                 device='cuda',
                 # --- GroundingDINO for HOI detection (bbox) ---
                 use_dino=True,
                 dino_cfg='/home/ljx/文档/work/general_flow/data/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py',
                 dino_ckpt='/home/ljx/文档/work/general_flow/data/GroundingDINO/checkpoint/groundingdino_swint_ogc.pth',
                 dino_box_thresh=0.30,
                 dino_text_thresh=0.30,
                 # --- legacy FasterRCNN detector (optional) ---
                 ego_hoi_det_cfg='/home/ljx/文档/work/general_flow/tool_repos/hand_object_detector/cfgs/res101.yml',
                 ego_hoi_det_pth='/home/ljx/文档/work/general_flow/tool_repos/hand_object_detector/models/faster_rcnn_1_8_132028.pth',
                 ):

        
        self.device = device
        self.fastsam_fp = fastsam_fp
        self.downsample_ratio = downsample_ratio

        # sam2 init
        sam2_checkpoint = "/home/ljx/文档/work/general_flow/data/sam2/checkpoints/sam2.1_hiera_large.pt"
        model_cfg = "./configs/sam2.1/sam2.1_hiera_l.yaml"

        sam2_image_model = build_sam2(model_cfg, sam2_checkpoint)
        self.sam2_image_predictor = SAM2ImagePredictor(sam2_image_model)


        # --- segmentation (FastSAM) ---
        # self.sam_model = FastSAM(self.fastsam_fp)
        # self.sam_prompt_model = FastSAMPrompt(device=device)

        # --- HOI detection (bbox) ---
        self.use_dino = use_dino
        self.dino_box_thresh = float(dino_box_thresh)
        self.dino_text_thresh = float(dino_text_thresh)

        if self.use_dino:
            self.dino_det = GroundingDINODetector(
                config_path=dino_cfg,
                checkpoint_path=dino_ckpt,
                device=device,
                box_threshold=self.dino_box_thresh,
                text_threshold=self.dino_text_thresh,
            )
            self.hoi_det_model = None
        else:
            # legacy FasterRCNN detector
            self.ego_hoi_det_cfg = ego_hoi_det_cfg
            self.ego_hoi_det_pth = ego_hoi_det_pth
            self.hoi_det_model = EgoHOIDetector(cfg_file=self.ego_hoi_det_cfg,
                                                pretrained_path=self.ego_hoi_det_pth)
            self.dino_det = None

        kps_tracker = CoTrackerPredictor(checkpoint=os.path.join(tracker_pth))
        self.kps_tracker = kps_tracker.to(device)
        

    def segment_hoi_pair(self, image, tool_name: str, object_name: str, image_path=None, vis_dir=None):
        """Segment a *pair* of interacting entities (tool, object) using:
        - GroundingDINO for bbox (tool + object)
        - SAM2 (SAM2ImagePredictor) for mask from bbox prompt

        Returns:
            mask_tool: (1,H,W) uint8 {0,1} or None
            mask_obj:  (1,H,W) uint8 {0,1} or None
        """
        start_time = time.time()
        vis = vis_dir is not None 

        H0, W0 = image.shape[:2]

        # --- helper: SAM2 mask from XYXY box on ORIGINAL image ---
        def _sam2_mask_from_xyxy(image_rgb, box_xyxy):
            # SAM2 expects RGB uint8
            if image_rgb.dtype != np.uint8:
                img_u8 = image_rgb.astype(np.uint8)
            else:
                img_u8 = image_rgb
            img_u8 = np.ascontiguousarray(img_u8)

            self.sam2_image_predictor.set_image(img_u8)

            box = np.array(box_xyxy, dtype=np.float32)  # [x1,y1,x2,y2] in pixels
            # Some SAM2 versions require shape (1,4). Make it robust:
            if box.ndim == 1:
                box_in = box[None, :]
            else:
                box_in = box

            masks, scores, logits, *_ = self.sam2_image_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box_in,
                multimask_output=False,
            )

            # Normalize masks shape to (1,H,W)
            masks = np.array(masks)
            if masks.ndim == 4:
                # (B,1,H,W) -> (B,H,W)
                masks = masks.squeeze(1)
            if masks.ndim == 3:
                # (B,H,W) -> take first
                m = masks[0]
            elif masks.ndim == 2:
                m = masks
            else:
                return None

            m = (m > 0).astype(np.uint8)  # binarize
            if m.sum() == 0:
                return None
            return m[None]  # (1,H,W)

        # --- downsample image only for legacy FasterRCNN branch / (optional) speed ---
        # (SAM2 uses ORIGINAL image; DINO boxes are in ORIGINAL coords; do NOT rescale for SAM2)
        img_pil = Image.fromarray(image)
        new_height = img_pil.height // self.downsample_ratio
        new_width = img_pil.width // self.downsample_ratio
        resized_img_pil = img_pil.resize((new_width, new_height))
        resized_img = np.asarray(resized_img_pil)
        Hr, Wr = resized_img.shape[:2]

        bboxes_tool_xyxy = []
        bboxes_obj_xyxy = []

        # --- 1) bbox detection ---
        if self.use_dino:
            if tool_name is None or object_name is None:
                raise ValueError("segment_hoi_pair: tool_name and object_name are required when use_dino=True")

            det = self.dino_det.detect(
                tool_name=tool_name,
                object_name=object_name,
                image_rgb=image,          # fallback if image_path is None
                image_path=image_path,
                max_tools=1,
            )

            tool_boxes = det.get("tool_boxes_xyxy", [])
            obj_boxes = det.get("obj_boxes_xyxy", [])

            # boxes already in ORIGINAL image XYXY
            if len(tool_boxes) > 0:
                bboxes_tool_xyxy = [tool_boxes[0]]
            if len(obj_boxes) > 0:
                bboxes_obj_xyxy = [obj_boxes[0]]

        else:
            # legacy FasterRCNN (expects resized image). It returns boxes in resized coords.
            obj_det, hand_det = self.hoi_det_model.detect(resized_img, vis=vis)  # <x1, y1, x2, y2>
            if hand_det is not None and hand_det.shape[0] >= 1 and hand_det[0, 4] > 0.5:
                # scale boxes from resized -> ORIGINAL
                sx = float(W0) / float(Wr)
                sy = float(H0) / float(Hr)

                def _scale_up_xyxy(bb):
                    x1, y1, x2, y2 = [float(v) for v in bb]
                    x1 *= sx; x2 *= sx
                    y1 *= sy; y2 *= sy
                    x1 = max(0.0, min(x1, W0 - 1.0))
                    x2 = max(0.0, min(x2, W0 - 1.0))
                    y1 = max(0.0, min(y1, H0 - 1.0))
                    y2 = max(0.0, min(y2, H0 - 1.0))
                    if x2 <= x1 + 1 or y2 <= y1 + 1:
                        return None
                    return [x1, y1, x2, y2]

                ob = _scale_up_xyxy(obj_det[0, :4].tolist())
                tb = _scale_up_xyxy(hand_det[0, :4].tolist())
                if ob is not None and tb is not None:
                    bboxes_obj_xyxy = [ob]
                    bboxes_tool_xyxy = [tb]

        # If no valid boxes -> drop
        if (bboxes_tool_xyxy is None or bboxes_obj_xyxy is None or
            len(bboxes_tool_xyxy) == 0 or len(bboxes_obj_xyxy) == 0):
            return None, None

        # --- 2) SAM2 segmentation with bbox prompts on ORIGINAL image ---
        try:
            mask_tool = _sam2_mask_from_xyxy(image, bboxes_tool_xyxy[0])
            mask_obj = _sam2_mask_from_xyxy(image, bboxes_obj_xyxy[0])
        except Exception as e:
            print("[SAM2] predict exception:", repr(e))
            traceback.print_exc()

            # optional visualize bboxes on failure
            try:
                fig, ax = plt.subplots(1, 1, figsize=(10, 7))
                ax.imshow(image)
                # tool bbox（绿色）
                for bb in bboxes_tool_xyxy:
                    x1, y1, x2, y2 = [float(v) for v in bb]
                    rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=2)
                    rect.set_edgecolor("lime")
                    ax.add_patch(rect)
                    ax.text(x1, max(0, y1 - 3), "tool", color="lime",
                            fontsize=12, bbox=dict(facecolor="black", alpha=0.3, pad=1))
                # obj bbox（红色）
                for bb in bboxes_obj_xyxy:
                    x1, y1, x2, y2 = [float(v) for v in bb]
                    rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=2)
                    rect.set_edgecolor("red")
                    ax.add_patch(rect)
                    ax.text(x1, max(0, y1 - 3), "obj", color="red",
                            fontsize=12, bbox=dict(facecolor="black", alpha=0.3, pad=1))
                ax.set_title(f"SAM2 inference failed: {repr(e)}")
                ax.axis("off")
                plt.tight_layout()
                plt.show(block=True)
            except Exception as _e_vis:
                print("[SAM2] failed to visualize with plt:", repr(_e_vis))

            return None, None

        if mask_tool is None or mask_obj is None:
            return None, None

        if vis:
            os.makedirs(vis_dir, exist_ok=True)
            # 简单保存 mask 可视化（白色为1）
            cv2.imwrite(os.path.join(vis_dir, "mask_tool.png"), (mask_tool[0] * 255).astype(np.uint8))
            cv2.imwrite(os.path.join(vis_dir, "mask_obj.png"), (mask_obj[0] * 255).astype(np.uint8))

        return mask_tool, mask_obj



    # --- backward-compatible wrapper ---
    def segment_hoi_object(self, image, object_name=None, image_path=None, vis_dir=None):
        """Deprecated: kept for older callers.

        Old behavior was prompting "hand . {object}" and returning (mask_obj, mask_hand).
        We now call segment_hoi_pair(tool_name='hand', object_name=object_name) and
        return (mask_obj, mask_hand==mask_tool).
        """
        if object_name is None:
            raise ValueError("segment_hoi_object: object_name is required")
        mask_tool, mask_obj = self.segment_hoi_pair(
            image=image,
            tool_name="hand",
            object_name=object_name,
            image_path=image_path,
            vis_dir=vis_dir,
        )
        return mask_obj, mask_tool

    def get_kps(self, mask, n_sample_max=1024):
        if mask.ndim == 2:
            mask = mask[None]
        H, W = mask.shape[1], mask.shape[2]  
        mask_flattened = mask.reshape(-1) 
        ones_indices = np.where(mask_flattened == 1)[0]
        if len(ones_indices) > n_sample_max:
            selected_indices = np.random.choice(ones_indices, size=n_sample_max, replace=False)
        else:
            selected_indices = ones_indices
        selected_2d_indices = np.array([np.unravel_index(idx, (H, W)) for idx in selected_indices])
        return selected_2d_indices
    
    def get_kpst_track(self, video, kps_2d, vis_dir=None):
        # kps_2d: (h, w) --> (w, h) format
        query = np.concatenate([np.zeros((kps_2d.shape[0], 1)), kps_2d[:, 1:2], kps_2d[:, 0:1]], axis=1)
        query = torch.tensor(query).cuda()

        video = torch.from_numpy(video).permute(0, 3, 1, 2)[None].float()  # torch.Size([1, 113, 3, 1080, 1920])
        video = video.to(self.device)
        pred_tracks, pred_visibility = self.kps_tracker(video.float(), queries=query[None].float())

        if vis_dir is not None:
            vis = Visualizer(save_dir=vis_dir, linewidth=3, mode='cool', tracks_leave_trace=-1)
            vis.visualize(video=video, tracks=pred_tracks, visibility=pred_visibility, filename='queries')
        
        pred_tracks = pred_tracks[0].cpu().numpy()
        pred_visibility = pred_visibility[0].cpu().numpy()   # (w, h) - format
        return pred_tracks, pred_visibility

# HEIGHT = 720
# WIDTH = 1280


def get_video(base_fp, prefix='none'):
    n_file = len(os.listdir(base_fp))
    n_file = (n_file - 1) // 3
    video = []
    for fl_id in range(n_file):
        image = Image.open(os.path.join(base_fp, f'{prefix}_{fl_id}.png'))
        image = np.asarray(image)
        video.append(image)
    video = np.stack(video, axis=0)          # (T, H, W, C)
    return video


def get_mark_image(image, mark_coordinates):
    im = image.copy()
    for x, y in mark_coordinates:
        cv2.circle(im, (y, x), radius=5, color=(0, 255, 0), thickness=-1)
    return im


# =========================
# NEW helpers: task parsing + balanced sampling + simple augmentations
# =========================
def parse_task_description(task_desc: str):
    """
    Examples:
      pickup_cup -> action=pickup, tool=hand, other=cup
      hangon_cup_to_branch -> action=hangon, tool=cup, other=branch
    """
    parts = task_desc.split('_')
    action = parts[0]
    tool = None
    other = None
    if "to" in parts:
        to_idx = parts.index("to")
        if to_idx >= 2:
            tool = parts[1]
            other = parts[to_idx + 1] if (to_idx + 1) < len(parts) else None
    else:
        # single object task: tool is hand, other is the object
        tool = "hand"
        other = "_".join(parts[1:]) if len(parts) > 1 else None
    return action, tool, other

def sample_indices_from_mask(mask_2d: np.ndarray, n: int):
    """
    mask_2d: (H,W) bool/0-1
    return: (n,2) indices in (row, col) = (h, w)
    """
    mask = (mask_2d > 0)
    ys, xs = np.where(mask)
    if ys.size == 0:
        return np.zeros((0,2), dtype=np.int64)
    if ys.size <= n:
        sel = np.arange(ys.size)
    else:
        sel = np.random.choice(ys.size, size=n, replace=False)
    return np.stack([ys[sel], xs[sel]], axis=1)

def sample_kps_two_masks(mask_tool: np.ndarray, mask_other: np.ndarray, n_total: int, tool_ratio: float = 0.7):
    """
    Return 2D keypoints in (h,w) format.
    """
    n_tool = int(round(n_total * tool_ratio))
    n_other = n_total - n_tool
    k_tool = sample_indices_from_mask(mask_tool, n_tool)
    k_other = sample_indices_from_mask(mask_other, n_other)
    if k_tool.shape[0] == 0 and k_other.shape[0] == 0:
        return np.zeros((0,2), dtype=np.int64)
    return np.concatenate([k_tool, k_other], axis=0)

def _rand_choice_rows(arr: np.ndarray, n: int, replace: bool):
    if arr.shape[0] == 0:
        return arr
    if arr.shape[0] <= n and not replace:
        return arr
    idx = np.random.choice(arr.shape[0], size=n, replace=replace)
    return arr[idx]

def balanced_sample_points(xyz, rgb, label, total_points: int, bg_ratio: float = 0.015, tool_ratio: float = 0.7):
    """
    label: 0=bg, 1=tool, 2=other
    Keep a tiny bit background, then split remaining between tool/other by tool_ratio.
    """
    # total_points = int(total_points)
    # n_bg = max(1, int(round(total_points * bg_ratio)))
    # n_rem = max(1, total_points - n_bg)
    # n_tool = int(round(n_rem * tool_ratio))
    # n_other = max(1, n_rem - n_tool)

    # out_xyz, out_rgb, out_label = [], [], []

    # for lab, n in [(0, n_bg), (1, n_tool), (2, n_other)]:
    #     m = (label.reshape(-1) == lab)
    #     xyz_l = xyz[m]
    #     rgb_l = rgb[m]
    #     replace = xyz_l.shape[0] < n
    #     xyz_s = _rand_choice_rows(xyz_l, n, replace)
    #     rgb_s = _rand_choice_rows(rgb_l, n, replace)
    #     out_xyz.append(xyz_s)
    #     out_rgb.append(rgb_s)
    #     out_label.append(np.full((xyz_s.shape[0], 1), lab, dtype=np.float32))

    # xyz_o = np.concatenate(out_xyz, axis=0)
    # rgb_o = np.concatenate(out_rgb, axis=0)
    # label_o = np.concatenate(out_label, axis=0)
    # return xyz_o, rgb_o, label_o
    # ==========================================

    if label.ndim == 1:
        label_o = label.astype(np.float32).reshape(-1, 1)
    else:
        label_o = label.astype(np.float32)
    return xyz.astype(np.float32), rgb.astype(np.float32), label_o    

def augment_points_xyz(xyz: np.ndarray, rot_deg: float = 10.0, jitter_std: float = 0.002, dropout: float = 0.0):
    """
    Simple augmentation: small random Z-rotation + jitter + random dropout (handled by caller via sampling).
    Units in meters for jitter_std.
    """
    if xyz.shape[0] == 0:
        return xyz
    # rotation about Z axis
    theta = (np.random.rand() * 2 - 1) * np.deg2rad(rot_deg)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0.0],
                  [s,  c, 0.0],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    xyz2 = (xyz @ R.T)
    # jitter
    xyz2 = xyz2 + np.random.randn(*xyz2.shape).astype(np.float32) * float(jitter_std)
    return xyz2


def gripperify_hand_contact_shell(
    tool_xyz: np.ndarray,
    tool_rgb: np.ndarray,
    obj_xyz: np.ndarray,
    q_contact: float = 0.04,
    min_pts: int = 80,
    relax: float = 0.1, 
    q_max: float = 0.3,
    return_idx: bool = False
):
    """
    Keep near-contact shell points on hand: for each hand point, compute NN distance to object,
    keep those with d <= quantile(d, q). If too few, relax q -> min(q_max, q+relax) iteratively.
    """
    if tool_xyz is None or obj_xyz is None or tool_xyz.shape[0] == 0 or obj_xyz.shape[0] == 0:
        return tool_xyz, tool_rgb

    # sanitize
    tool_xyz = tool_xyz.astype(np.float32, copy=False)
    obj_xyz  = obj_xyz.astype(np.float32, copy=False)
    tool_rgb = tool_rgb.astype(np.float32, copy=False) if tool_rgb is not None else tool_rgb

    # remove non-finite rows just in case
    m_tool = np.isfinite(tool_xyz).all(axis=1)
    m_obj  = np.isfinite(obj_xyz).all(axis=1)
    tool_xyz2 = tool_xyz[m_tool]
    tool_rgb2 = tool_rgb[m_tool] if tool_rgb is not None else None
    obj_xyz2  = obj_xyz[m_obj]

    if tool_xyz2.shape[0] == 0 or obj_xyz2.shape[0] == 0:
        return tool_xyz, tool_rgb

    try:
        from scipy.spatial import cKDTree

        d, _ = cKDTree(obj_xyz2).query(tool_xyz2, k=1, workers=-1)

        # drop any inf (can happen if obj empty, but we already checked)
        d = d[np.isfinite(d)]
        if d.size == 0:
            return tool_xyz, tool_rgb

        q = float(np.clip(q_contact, 0.0, 1.0))
        q_cur = q

        idx = np.array([], dtype=np.int64)
        while True:
            thr = float(np.quantile(d, q_cur))
            # 注意：这里要对 tool_xyz2 的距离做阈值，而不是对 d(已过滤) 做阈值
            d_full, _ = cKDTree(obj_xyz2).query(tool_xyz2, k=1, workers=-1)
            idx = np.where(np.isfinite(d_full) & (d_full <= thr))[0]

            if idx.shape[0] >= int(min_pts) or q_cur >= float(q_max):
                break
            q_cur = min(float(q_max), q_cur + float(relax))

        if idx.shape[0] == 0:
            return tool_xyz, tool_rgb

        # return tool_xyz2[idx], (tool_rgb2[idx] if tool_rgb2 is not None else tool_rgb2)
        out_xyz = tool_xyz2[idx]
        out_rgb = tool_rgb2[idx] if tool_rgb2 is not None else tool_rgb2
        if return_idx:
            return out_xyz, out_rgb, idx, tool_xyz2, tool_rgb2  # 把 tool_xyz2 也回传，方便做补集
        return out_xyz, out_rgb


    except Exception:
        # scipy missing or any error -> don't destroy the hand
        return tool_xyz, tool_rgb



def kpst_label_gen_demo_2d(analysts, args):
    """
    Modified:
      - Parse task_description to decide (tool, other)
      - Generate TWO object masks per clip: mask_tool, mask_other (+ optional mask_hand debug)
      - Sample 2D keypoints only on the TWO objects with ratio:
            tool: args.tool_point_ratio (default 0.7)
            other: 1 - tool_ratio
      - Save masks into step1_2d/<clip_id>/ :
            mask_tool.npy, mask_other.npy, mask_hand.npy (optional)
    """
    task_list = os.listdir(args.raw_data_root)
    clip_list = []
    fps = 15
    base_root = args.save_root

    for task_desc in task_list:
        if task_desc.startswith('.'):
            continue

        action, tool_name, other_name = parse_task_description(task_desc)


        if action != "close": continue
        if other_name != "oven": continue
        # if other_name is None:
        #     continue
        print("action:", action)
        print("tool_name:", tool_name)
        print("other_name:", other_name)



        # keep original folder structure under save_root
        args.save_root = os.path.join(base_root, task_desc)
        os.makedirs(os.path.join(args.save_root), exist_ok=True)
        os.makedirs(os.path.join(args.save_root, 'step1_2d'), exist_ok=True)

        base_task_read_fp = os.path.join(args.raw_data_root, task_desc)
        exec_fp_list = os.listdir(base_task_read_fp)

        for exec_fp in tqdm(exec_fp_list):
            base_fp = os.path.join(base_task_read_fp, exec_fp)
            video_rgb = get_video(base_fp, 'rgb')  # (T,H,W,3)
            n_frame = (len(os.listdir(base_fp)) - 1) // 3
            traj_st, traj_ed = 0, n_frame - 1

            clip_duration = int(args.clip_duration * fps)
            clip_interval = int(args.aft_clip_interval * fps)

            traj_clip_idx = []
            if traj_ed - traj_st < clip_duration:
                traj_clip_idx.append((traj_st, traj_ed))
            else:
                current = traj_st
                while current + clip_duration <= traj_ed:
                    traj_clip_idx.append((current, current + clip_duration))
                    current = current + clip_interval
            if traj_clip_idx and (traj_clip_idx[-1][0] + clip_duration != traj_ed):
                last_st = traj_ed - clip_duration
                traj_clip_idx.append((last_st, traj_ed))

            for traj_idx in traj_clip_idx:
                traj_st_real, traj_ed_real = traj_idx
                if traj_ed_real - traj_st_real < args.traj_len:
                    continue

                # sample traj_len+1 frames indices
                traj_idx_list = np.linspace(traj_st_real, traj_ed_real-1, args.traj_len + 1).tolist()
                traj_idx_list = [int(idx) for idx in traj_idx_list]
                if tool_name == "hand":
                    object_name = other_name
                else:
                    object_name = f'{tool_name}+{other_name}'
                clip = {
                    'id': len(clip_list),
                    'index': base_fp,
                    'st': traj_st_real,
                    'ed': traj_ed_real,
                    'task_description': task_desc,
                    'action': action,
                    'object': object_name,
                    # 'tool': tool_name,
                    # 'other': other_name,
                    'seq_index': traj_idx_list
                }

                save_fp = os.path.join(args.save_root, 'step1_2d', str(len(clip_list)))
                os.makedirs(save_fp, exist_ok=True)

                rgb_video_clip = video_rgb[traj_st_real: traj_ed_real]
                rgb_image = rgb_video_clip[0]
                rgb0_path = os.path.join(base_fp, f"rgb_{traj_st_real}.png")

                from pathlib import Path

                last_dir = Path(base_fp).name

                # --- get masks (tool + other) ---
                # GroundingDINO prompt now uses TWO entities: "{tool} . {other} ."
                if tool_name is None or other_name is None:
                    continue


                tool_prompt = tool_name.replace('_', ' ')

                other_prompt = other_name.replace('_', ' ')
                other_prompt = other_name.replace('-', ' ')
                # other_prompt = 'a '+ f'{other_prompt}'


                # other_prompt = "blue container"

                # if int(last_dir.split('_')[-1]) in [0,1,2,3,4,5,6,7,8,9,10,27,28,29,30,31,32,33,34,35,50,51,52,53,54,59,60,61]:
                #     tool_prompt = f'dark green {tool_prompt}'
                # else:
                #     tool_prompt = f'red {tool_prompt}'

                # print("Tool name:", tool_prompt)
                # print("Other_name:", other_prompt)
                mask_tool, mask_other = analysts.segment_hoi_pair(
                    rgb_image,
                    tool_name=tool_prompt,
                    object_name=other_prompt,
                    image_path=rgb0_path,
                    vis_dir=save_fp,
                )
                if mask_tool is None or mask_other is None:
                    print("Segment Fail, Continue.")
                    continue

                # masks: (1,H,W) -> (H,W)
                m_tool = mask_tool[0].astype(np.uint8)
                m_other = mask_other[0].astype(np.uint8)

                # m_other = keep_top_ratio(m_other)
                # keep legacy debug output: mask_hand.npy
                # - if tool is actually hand -> mask_hand == mask_tool
                # - else -> all zeros
                if tool_name == "hand":
                    m_hand = m_tool.copy()
                else:
                    # 改变逻辑，不论如何都去检测。提示词可以给一个hand 和tool_name
                    # pass
                    mask_hand, _ = analysts.segment_hoi_pair(
                        rgb_image,
                        tool_name="hand",
                        object_name=tool_prompt,          # 用工具当 pairing 目标更稳
                        image_path=rgb0_path,
                        vis_dir=None,
                    )

                    if mask_hand is None:
                        m_hand = np.zeros_like(m_tool, dtype=np.uint8)
                    else:
                        m_hand = mask_hand[0].astype(np.uint8)

                        # 可选：去掉手和工具重叠部分，避免把工具也算进 hand
                        # （你如果希望“手+工具”一起当 hand 也可以删掉这行）
                        m_hand = (m_hand > 0).astype(np.uint8)
                        m_hand = (m_hand & (1 - (m_tool > 0).astype(np.uint8))).astype(np.uint8)

                    # m_hand = np.zeros_like(m_tool)

                # --- sample 2D keypoints with ratio tool/other ---
                kps = sample_kps_two_masks(m_tool, m_other, n_total=args.n_sample_max, tool_ratio=float(args.tool_point_ratio))
                if kps.shape[0] == 0:
                    print("Empty kps, Continue.")
                    continue

                mark_image = get_mark_image(rgb_image, kps)
                pred_tracks, pred_visibility = analysts.get_kpst_track(rgb_video_clip, kps, vis_dir=save_fp)

                cv2.imwrite(os.path.join(save_fp, 'mark.jpg'), cv2.cvtColor(mark_image, cv2.COLOR_RGB2BGR))
                np.save(os.path.join(save_fp, 'mask_tool.npy'), m_tool)
                np.save(os.path.join(save_fp, 'mask_other.npy'), m_other)
                np.save(os.path.join(save_fp, 'mask_hand.npy'), m_hand)

                np.save(os.path.join(save_fp, 'kps_tracks.npy'), pred_tracks)            # (T, N, 2) (w,h)
                np.save(os.path.join(save_fp, 'kps_visibility.npy'), pred_visibility)    # (T, N)

                clip_list.append(clip)

            # break
    fp = os.path.join(args.save_root, 'step1_kpst_2d_info.json')
    with open(fp, 'w') as f:
        json.dump(clip_list, f, indent=4)


# def get_camera(camera_in):
#     camera = o3d.camera.PinholeCameraIntrinsic()
#     camera.set_intrinsics(WIDTH, HEIGHT, camera_in[0,0], camera_in[1,1], camera_in[0,2], camera_in[1,2])
#     return camera

def get_intrinsic_parameter(camera_in):
    cx = camera_in[0, 2]
    cy = camera_in[1, 2]
    fx = camera_in[0, 0]
    fy = camera_in[1, 1]
    return cx, cy, fx, fy


def remove_mask_border(mask: np.ndarray, border_px: int = 1) -> np.ndarray:
    """
    Remove only the boundary band of a binary mask, keeping the interior.
    border_px controls boundary thickness in pixels.
    """
    if border_px <= 0:
        return (mask > 0).astype(np.uint8)

    m = (mask > 0).astype(np.uint8)
    k = 2 * int(border_px) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    inner = cv2.erode(m, kernel, iterations=1)  # interior after removing border band
    return inner
# [0, 1, 2,3,4,5,6,7,8,9,10,27,28,29,30,31,32,33,34,35,50,51,52,53,54,59,60,61]
# [11-26]

def kpst_label_gen_demo_3d(args):
    """
    Modified 3D generation:

    - Use masks from step1_2d/<clip_id>/ :
        mask_tool.npy, mask_other.npy (+ mask_hand.npy for debug)
    - Build point clouds ONLY from masked regions:
        tool (label=1), other (label=2)
      plus a tiny fraction of background (label=0) for augmentation
    - Final sampling ratios (per-clip):
        bg: args.bg_point_ratio (default 0.015)
        remaining: tool/other = args.tool_point_ratio (default 0.7) / (1-tool_ratio)
    - Tool == hand: convert hand points to gripper-like (near-contact shell) before sampling.
    - Apply light augmentation to tool/other points (global SE(3) + jitter).
    """
    with open(os.path.join(args.save_root, 'step1_kpst_2d_info.json')) as fp:
        org_clip_list = json.load(fp)

    print("Total number of step1_kpst_label_gen_2d clips: ", len(org_clip_list))
    os.makedirs(os.path.join(args.save_root, 'data'), exist_ok=True)

    clip_list = []
    for _, clip_org in tqdm(enumerate(org_clip_list)):
        base_fp = clip_org['index']
        step_fp = os.path.join(args.save_root, 'step1_2d', str(clip_org['id']))
        save_fp = os.path.join(args.save_root, 'data', str(clip_org['id']))
        os.makedirs(save_fp, exist_ok=True)

        # camera_in = np.load(os.path.join(base_fp, f"camera_in.npy"))
        # camera = get_camera(camera_in)

        camera_in = np.load(os.path.join(base_fp, f"camera_in.npy"))

        # use REAL image size from depth (or rgb) to build intrinsic
        st = int(clip_org['st'])
        dep0 = np.asarray(Image.open(os.path.join(base_fp, f"depth_{st}.png")))
        H0, W0 = dep0.shape[:2]

        print("dep dtype:", dep0.dtype, "min:", dep0.min(), "max:", dep0.max(),
            "nonzero:", np.count_nonzero(dep0))
        
        camera = get_camera(camera_in, W0, H0)


        # ---- 2D keypoint tracks -> 3D keypoint tracks ----
        seq_idx_list = clip_org['seq_index']
        kps_track = np.load(os.path.join(step_fp, 'kps_tracks.npy'))                # (T, N, 2)
        kps_visibility = np.load(os.path.join(step_fp, 'kps_visibility.npy'))       # (T, N)
        kps_pos, kps_vis = [], []
        st = int(clip_org['st'])

        for sidx in seq_idx_list:
            kps_pos.append(kps_track[sidx-st])
            kps_vis.append(kps_visibility[sidx-st])
        kps_pos, kps_vis = np.stack(kps_pos, axis=1), np.stack(kps_vis, axis=1)  # (N, T, 2), (N, T)

        kps_vis_sum = np.sum(kps_vis, axis=1)
        is_available = (kps_vis_sum == kps_vis.shape[1])
        if np.sum(is_available) == 0:
            continue
        kps_pos = kps_pos[is_available]
        kps_vis = kps_vis[is_available]

        # ---- only keep queries on (tool OR object) at t=0 ----
        pos0 = kps_pos[:, 0]  # (N,2) in (x,y) = (w,h)
        pos0_ij = np.round(pos0).astype(np.int32)

        mask_tool = np.load(os.path.join(step_fp, "mask_tool.npy")).astype(np.uint8)
        mask_other = np.load(os.path.join(step_fp, "mask_other.npy")).astype(np.uint8)
        if mask_tool.ndim == 3:  mask_tool = mask_tool[0]
        if mask_other.ndim == 3: mask_other = mask_other[0]

        # --- erode mask edges a bit (remove boundary pixels) ---
        # erode_ksize = int(getattr(args, "mask_erode_ksize", 3))   # 3 or 5 typical
        # erode_iter  = int(getattr(args, "mask_erode_iter", 1))    # 1~2 typical
        # if erode_ksize > 1 and erode_iter > 0:
        #     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_ksize, erode_ksize))
        #     mask_tool  = cv2.erode((mask_tool  > 0).astype(np.uint8), kernel, iterations=erode_iter)
        #     mask_other = cv2.erode((mask_other > 0).astype(np.uint8), kernel, iterations=erode_iter)

        border_px = int(getattr(args, "mask_border_px", 5))
        mask_tool  = remove_mask_border(mask_tool, border_px=border_px)
        mask_other = remove_mask_border(mask_other, border_px=border_px)


        pos0_ij[:, 0] = np.clip(pos0_ij[:, 0], 0, mask_tool.shape[1]-1)
        pos0_ij[:, 1] = np.clip(pos0_ij[:, 1], 0, mask_tool.shape[0]-1)

        on_tool0 = mask_tool[pos0_ij[:, 1], pos0_ij[:, 0]] > 0
        on_obj0  = mask_other[pos0_ij[:, 1], pos0_ij[:, 0]] > 0
        keep0 = on_tool0 | on_obj0
        if np.sum(keep0) == 0:
            continue

        kps_pos = kps_pos[keep0]
        kps_vis = kps_vis[keep0]
        on_tool0 = on_tool0[keep0]
        on_obj0  = on_obj0[keep0]
        pos0_ij  = pos0_ij[keep0]



        point_3d_list = []
        cx, cy, fx, fy = get_intrinsic_parameter(camera_in)

        for img_idx, t in zip(seq_idx_list, range(kps_vis.shape[1])):
            pos = kps_pos[:, t]  # (N,2) in (w,h)
            dep = np.asarray(Image.open(os.path.join(base_fp, f"depth_{img_idx}.png")))
            Hd, Wd = dep.shape[:2]

            # IMPORTANT: int32 (avoid uint16 wrap if negative)
            pos_ij = np.round(pos).astype(np.int32)
            pos_ij[:, 0] = np.clip(pos_ij[:, 0], 0, Wd - 1)  # x in [0, Wd)
            pos_ij[:, 1] = np.clip(pos_ij[:, 1], 0, Hd - 1)  # y in [0, Hd)

            pos_dep = dep[pos_ij[:, 1], pos_ij[:, 0]].astype(np.float32)

            # print("pos_dep:", pos_dep)
            z = pos_dep / 1000.0  # meters

            x = (pos_ij[:, 0].astype(np.float32) - float(cx)) * z / float(fx)
            y = (pos_ij[:, 1].astype(np.float32) - float(cy)) * z / float(fy)

            point_3d = np.stack([x, y, z], axis=-1)
            point_3d_list.append(point_3d)


        # kpst_3d = np.stack(point_3d_list, axis=1)  # (N, T, 3)
        # is_available = (kpst_3d[:, :, -1] > 0).sum(axis=1) == kpst_3d.shape[1]
        # if np.sum(is_available) == 0:
        #     continue
        # kpst_3d = kpst_3d[is_available]
        # kpst_dist = np.sum(np.linalg.norm(kpst_3d[:, 1:] - kpst_3d[:, :-1], axis=-1), axis=-1)
        # is_available = kpst_dist > args.static_threshold
        # if np.sum(is_available) == 0:
        #     continue
        kpst_3d = np.stack(point_3d_list, axis=1)  # (N,T,3)

        # ---- filter 1: valid depth for all frames ----
        keep_z = (kpst_3d[:, :, 2] > 0).all(axis=1)  # (N,)
        if np.sum(keep_z) == 0:
            continue
        kpst_3d  = kpst_3d[keep_z]
        kps_pos  = kps_pos[keep_z]
        kps_vis  = kps_vis[keep_z]
        pos0_ij  = pos0_ij[keep_z]
        on_tool0 = on_tool0[keep_z]
        on_obj0  = on_obj0[keep_z]

        # ---- filter 2: moving enough (not static) ----
        # kpst_dist = np.sum(np.linalg.norm(kpst_3d[:, 1:] - kpst_3d[:, :-1], axis=-1), axis=-1)
        # keep_move = kpst_dist > args.static_threshold
        # if np.sum(keep_move) == 0:
        #     continue
        # kpst_3d  = kpst_3d[keep_move]
        # kps_pos  = kps_pos[keep_move]
        # kps_vis  = kps_vis[keep_move]
        # pos0_ij  = pos0_ij[keep_move]
        # on_tool0 = on_tool0[keep_move]
        # on_obj0  = on_obj0[keep_move]
        kpst_3d, keep_long = filter_kpst_long_trajectories(
            kpst_3d,
            max_total_len=float(getattr(args, "kpst_max_total_len", 0.60)),
            max_step=float(getattr(args, "kpst_max_step", 0.12)),
            max_disp=float(getattr(args, "kpst_max_disp", 0.35)),
            max_outlier_step_ratio=float(getattr(args, "kpst_max_outlier_step_ratio", 0.35)),
            outlier_step_thr=float(getattr(args, "kpst_outlier_step_thr", 0.08)),
        )
        if kpst_3d.shape[0] == 0:
            continue

        kps_pos  = kps_pos[keep_long]
        kps_vis  = kps_vis[keep_long]
        pos0_ij  = pos0_ij[keep_long]
        on_tool0 = on_tool0[keep_long]
        on_obj0  = on_obj0[keep_long]




        # ---- build 3D scene pcd for first frame only ----
        dep = np.asarray(Image.open(os.path.join(base_fp, f"depth_{st}.png")))
        color_raw = o3d.io.read_image(os.path.join(base_fp, f"rgb_{st}.png"))


        # mask_tool = np.load(os.path.join(step_fp, "mask_tool.npy")).astype(np.uint8)
        # mask_other = np.load(os.path.join(step_fp, "mask_other.npy")).astype(np.uint8)

        # background = not (tool or other)
        mask_bg = (mask_tool == 0) & (mask_other == 0)

        def _pcd_from_mask(mask_2d_uint8):
            depth_t = dep.copy()
            mk = (mask_2d_uint8 > 0)
            depth_t[~mk] = 0
            # Open3D wants an image; write temp in-memory via numpy->Image is annoying, easiest is cv2 tmp
            tmp_fp = os.path.join(step_fp, "_tmp_depth_mask.png")
            cv2.imwrite(tmp_fp, depth_t.astype(np.uint16))
            depth_img = o3d.io.read_image(tmp_fp)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_raw, depth_img, convert_rgb_to_intensity=False, 
                depth_trunc=1.6,
            )
            pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, camera, extrinsic=np.eye(4))
            if args.voxel_size is not None and float(args.voxel_size) > 0:
                pcd = pcd.voxel_down_sample(voxel_size=float(args.voxel_size))
            xyz = np.asarray(pcd.points).astype(np.float32)
            rgb = np.asarray(pcd.colors).astype(np.float32)
            return xyz, rgb

        tool_xyz, tool_rgb = _pcd_from_mask(mask_tool)
        other_xyz, other_rgb = _pcd_from_mask(mask_other)
        bg_xyz, bg_rgb = _pcd_from_mask(mask_bg.astype(np.uint8))

        z_min = float(getattr(args, "pcd_z_min", 0.05))
        z_max = float(getattr(args, "pcd_z_max", 1.6))

        bg_xyz, bg_rgb = remove_fly_points_xyzrgb(
            bg_xyz, bg_rgb,
            z_min=z_min, z_max=z_max,
            use_statistical=True,
            nb_neighbors=int(getattr(args, "bg_sor_k", 20)),
            std_ratio=float(getattr(args, "bg_sor_std", 2.5)),
            use_radius=True,
            radius=float(getattr(args, "bg_ror_radius", 0.04)),
            min_neighbors=int(getattr(args, "bg_ror_min_nb", 4)),
        )

        # 前景 = tool + other
        fg_xyz = np.concatenate([tool_xyz, other_xyz], axis=0)

        bg_xyz, bg_rgb = filter_bg_remove_islands(
            bg_xyz=bg_xyz,
            bg_rgb=bg_rgb,
            fg_xyz=fg_xyz,
            max_fg_dist=float(getattr(args, "bg_max_fg_dist", 0.6)),
            dbscan_eps=float(getattr(args, "bg_dbscan_eps", 0.03)),
            dbscan_min_points=int(getattr(args, "bg_dbscan_min_points", 30)),
            keep_largest_cluster=True,
        )



        if tool_xyz.shape[0] == 0 or other_xyz.shape[0] == 0:
            continue

        # ---- tool == hand -> gripper-like ----
        tool_name = clip_org.get("tool", None)

        # print("tool_name:", tool_name)
        if tool_name is None:
            # backward compatibility (older json)
            task_desc = clip_org.get("task_description", f"{clip_org.get('action','')}_{clip_org.get('object','')}")
            _, tool_name, _ = parse_task_description(task_desc)

        tool_xyz_filt = tool_xyz
        tool_rgb_filt = tool_rgb

        if tool_name == "hand":
            tool_xyz_filt, tool_rgb_filt = gripperify_hand_contact_shell(
                tool_xyz=tool_xyz,
                tool_rgb=tool_rgb,
                obj_xyz=other_xyz,
                q_contact=0.10,
                min_pts=400,
                relax=0.4,
                q_max=0.80,
            )
            # 后续 pcd 也用过滤后的 hand
            tool_xyz, tool_rgb = tool_xyz_filt, tool_rgb_filt

        else:
            hand_mask_fp = os.path.join(step_fp, "mask_hand.npy")
            if os.path.exists(hand_mask_fp):
                mask_hand = np.load(hand_mask_fp).astype(np.uint8)
                if mask_hand.ndim == 3:
                    mask_hand = mask_hand[0]

                # hand 点云（来自 hand mask，不是 tool）
                hand_xyz, hand_rgb = _pcd_from_mask(mask_hand)

                if hand_xyz.shape[0] > 0 and tool_xyz.shape[0] > 0:
                    # 3D 上夹爪化：hand 中保留靠近 tool 的壳层
                    hand_grip_xyz, hand_grip_rgb, idx_keep, hand_xyz2, hand_rgb2 = gripperify_hand_contact_shell(
                        tool_xyz=hand_xyz,
                        tool_rgb=hand_rgb,
                        obj_xyz=tool_xyz,   # 参考 = tool（你之前要求“离 tool 最近”）
                        q_contact=float(getattr(args, "hand_q_contact", 0.10)),
                        min_pts=int(getattr(args, "hand_min_pts", 80)),
                        relax=float(getattr(args, "hand_relax", 0.15)),
                        q_max=float(getattr(args, "hand_q_max", 0.90)),
                        return_idx=True,
                    )

                    # rest = hand - grip（严格补集）
                    keep_mask = np.zeros((hand_xyz2.shape[0],), dtype=bool)
                    if idx_keep is not None and idx_keep.size > 0:
                        keep_mask[idx_keep] = True
                    hand_rest_xyz = hand_xyz2[~keep_mask]

                    # 把 hand_rest 投影回 2D，生成 rest mask
                    if hand_rest_xyz.shape[0] > 0:
                        cx, cy, fx, fy = get_intrinsic_parameter(camera_in)

                        X = hand_rest_xyz[:, 0]
                        Y = hand_rest_xyz[:, 1]
                        Z = hand_rest_xyz[:, 2]
                        valid = Z > 1e-6
                        X, Y, Z = X[valid], Y[valid], Z[valid]

                        u = np.round(fx * (X / Z) + cx).astype(np.int32)
                        v = np.round(fy * (Y / Z) + cy).astype(np.int32)

                        Hm, Wm = mask_tool.shape[:2]   # mask 分辨率
                        u = np.clip(u, 0, Wm - 1)
                        v = np.clip(v, 0, Hm - 1)

                        mask_hand_rest2d = np.zeros((Hm, Wm), dtype=np.uint8)
                        mask_hand_rest2d[v, u] = 1

                        # bg = bg - hand_rest（严格 2D 集合差）
                        mask_bg_clean = (mask_bg & (mask_hand_rest2d == 0))
                        bg_xyz, bg_rgb = _pcd_from_mask(mask_bg_clean.astype(np.uint8))

            # 再调用一次GroundingDINO，检测一次hand，然后依然将手类夹爪化



        # ---- remove trajectories whose initial point is NOT in gripperified-hand region ----
        if tool_name == "hand" and tool_xyz_filt is not None and tool_xyz_filt.shape[0] > 0:
            cx, cy, fx, fy = get_intrinsic_parameter(camera_in)

            X = tool_xyz_filt[:, 0]; Y = tool_xyz_filt[:, 1]; Z = tool_xyz_filt[:, 2]
            valid = Z > 1e-6
            X, Y, Z = X[valid], Y[valid], Z[valid]

            u = np.round(fx * (X / Z) + cx).astype(np.int32)
            v = np.round(fy * (Y / Z) + cy).astype(np.int32)
            u = np.clip(u, 0, mask_tool.shape[1]-1)
            v = np.clip(v, 0, mask_tool.shape[0]-1)

            mask_tool_grip2d = np.zeros_like(mask_tool, dtype=np.uint8)
            mask_tool_grip2d[v, u] = 1

            keep_tool_traj = mask_tool_grip2d[pos0_ij[:, 1], pos0_ij[:, 0]] > 0
            keep = on_obj0 | (on_tool0 & keep_tool_traj)

            if np.sum(keep) == 0:
                continue

            kpst_3d  = kpst_3d[keep]
            kps_pos  = kps_pos[keep]
            kps_vis  = kps_vis[keep]
            pos0_ij  = pos0_ij[keep]
            on_tool0 = on_tool0[keep]
            on_obj0  = on_obj0[keep]

        fg_xyz = np.concatenate([tool_xyz, other_xyz], axis=0)

        bg_xyz, bg_rgb = filter_bg_remove_islands(
            bg_xyz=bg_xyz,
            bg_rgb=bg_rgb,
            fg_xyz=fg_xyz,
            max_fg_dist=float(getattr(args, "bg_max_fg_dist", 0.6)),
            dbscan_eps=float(getattr(args, "bg_dbscan_eps", 0.03)),
            dbscan_min_points=int(getattr(args, "bg_dbscan_min_points", 30)),
            keep_largest_cluster=True,
        )

        # ---- simple augmentation (preserve relative pose) ----
        # global small Z-rot + jitter
        theta = (np.random.rand() * 2 - 1) * np.deg2rad(float(args.aug_rot_deg))
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s, 0.0],
                      [s,  c, 0.0],
                      [0.0, 0.0, 1.0]], dtype=np.float32)
        t = (np.random.randn(3).astype(np.float32) * float(args.aug_trans_std))

        tool_xyz = (tool_xyz @ R.T) + t
        other_xyz = (other_xyz @ R.T) + t
        bg_xyz = (bg_xyz @ R.T) + t

        tool_xyz = tool_xyz + np.random.randn(*tool_xyz.shape).astype(np.float32) * float(args.aug_jitter_std)
        other_xyz = other_xyz + np.random.randn(*other_xyz.shape).astype(np.float32) * float(args.aug_jitter_std)

        # ---- compose labels ----
        xyz = np.concatenate([bg_xyz, tool_xyz, other_xyz], axis=0)
        rgb = np.concatenate([bg_rgb, tool_rgb, other_rgb], axis=0)
        label = np.concatenate([
            np.zeros((bg_xyz.shape[0], 1), dtype=np.float32),
            np.ones((tool_xyz.shape[0], 1), dtype=np.float32),
            np.ones((other_xyz.shape[0], 1), dtype=np.float32) * 2.0
        ], axis=0)

        # ---- final balanced sampling ----
        xyz_s, rgb_s, label_s = balanced_sample_points(
            xyz, rgb, label,
            total_points=int(args.n_pcd_points),
            bg_ratio=float(args.bg_point_ratio),
            tool_ratio=float(args.tool_point_ratio)
        )

        spcd = np.concatenate([xyz_s, rgb_s, label_s], axis=1)  # (N, 7)
        np.save(os.path.join(save_fp, 'pcd.npy'), spcd)

        np.save(os.path.join(save_fp, 'kpst_traj.npy'), kpst_3d)   # (N, T, 3)
        np.save(os.path.join(save_fp, 'kpst_part_id'), np.ones((kpst_3d.shape[0], 1)))


        clip_list.append(clip_org)



    fp = os.path.join(args.save_root, 'metadata_egosoft_demo.json')
    with open(fp, 'w') as f:
        json.dump(clip_list, f, indent=4)


if __name__ == "__main__":

    parser = argparse.ArgumentParser('TAP-KPST Label Extraction')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--downsample_ratio', type=int, default=1)
    parser.add_argument('--n_sample_max', type=int, default=1024)

    parser.add_argument('--aft_clip_interval', type=float, default=0.15)    
    parser.add_argument('--clip_duration', type=float, default=1.5)
    parser.add_argument('--traj_len', type=int, default=3)
    parser.add_argument('--voxel_size', default=0.01, type=float)
    parser.add_argument('--static_threshold', default=0.0000, type=float)

    parser.add_argument('--n_pcd_points', type=int, default=4096)
    parser.add_argument('--bg_point_ratio', type=float, default=0.015)   # 1~2%
    parser.add_argument('--tool_point_ratio', type=float, default=0.7)   # tool vs other
    parser.add_argument('--aug_rot_deg', type=float, default=10.0)
    parser.add_argument('--aug_trans_std', type=float, default=0.0)
    parser.add_argument('--aug_jitter_std', type=float, default=0.002)

    parser.add_argument('--raw_data_root', type=str, default='/media/ljx/UBU/data/Record')
    parser.add_argument('--save_root', type=str, default='/home/ljx/文档/work/general_flow/process_data/full_bg_RV_2')
    args = parser.parse_args()

    os.makedirs(args.save_root, exist_ok=True)

    # args.save_root = "/home/ljx/文档/work/general_flow/process_data/full_bg_RV_2/push_drawer"
    analysts = EgoHOIAnalysts(downsample_ratio=args.downsample_ratio, device=args.device)
    kpst_label_gen_demo_2d(analysts, args)
    kpst_label_gen_demo_3d(args)