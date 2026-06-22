
import numpy as np
import torch
import glob
import json
import pdb
import sys
import os
import pickle
import logging
import random
import open3d as o3d
from tqdm import tqdm
from sklearn.cluster import KMeans
from scipy.spatial import distance
from util import save_pickle, load_pickle
from torch.utils.data import Dataset
from transformers import CLIPTokenizer, CLIPModel


from ..data_util import crop_pc
from ..build import DATASETS
from ...transforms.point_transform_cpu import PointsToTensor


def preprocess_scale_trajectory(traj, scale_method='NULL', eps=1e-6):
    # traj: (Q, T, 3), pos[t], numpy.array
    traj = traj[:, 1:, :] - traj[:, :-1, :]  # (Q, T-1, 3), pos[t] - pos[t-1]
    n_q = traj.shape[0]
    if scale_method == 'TLN':       # total length normalization 
        scale = np.sum(np.linalg.norm(traj, axis=-1), axis=-1, keepdims=True)           # (Q, 1)
        div_scale = scale[..., np.newaxis]
    elif scale_method == 'TDN':     # total distance normalization
        scale = np.linalg.norm(traj.cumsum(axis=-2)[:, -1, :], axis=-1, keepdims=True)  # (Q, 1)
        div_scale = scale[..., np.newaxis]
    elif scale_method == 'SDN':
        scale = np.linalg.norm(traj, axis=-1)                                           # (Q, length)
        div_scale = scale[..., np.newaxis]
    else:
        raise ValueError(f"scale_method need to be in ['TLN', 'TDN', 'SDN'],"
                         f"but get scale_method={scale_method}")
    static_idx = div_scale < eps                                  # (Q, length, 1)
    
    # 对于小于eps的值来说，分母设1,分子设0
    div_scale[static_idx] = 1             
    static_idx = np.repeat(static_idx, traj.shape[1] // static_idx.shape[1], axis=1)
    static_idx = np.repeat(static_idx, traj.shape[2] // static_idx.shape[2], axis=2)                                                             
    traj[static_idx] = 0                                          # (Q, length, 3), we set traj < esp to 0 directly. 
    sstep = (traj / div_scale).reshape(n_q, -1)                   # (Q, length*3)
    return sstep, scale


# datasets/HOI4D_KPST/               # 你的 data_root
# ├── metadata.json
# └── data/
#     ├── 0/
#     │   ├── pcd.npy
#     │   ├── kpst_traj.npy
#     │   └── kpst_part_id.npy
#     ├── 1/
#     │   ├── pcd.npy
#     │   ├── kpst_traj.npy
#     │   └── kpst_part_id.npy
#     └── ...


# def estimate_normals_o3d(xyz: np.ndarray, k: int = 30, orient_up: bool = False) -> np.ndarray:
#     """
#     xyz: (N,3) float32
#     return: normals (N,3) float32
#     """
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
#     pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k))
#     if orient_up:
#         # 让法向方向尽量一致（z 轴朝上；如果你坐标系不是这个，可关掉）
#         pcd.orient_normals_to_align_with_direction(np.array([0., 0., 1.], dtype=np.float64))
#     normals = np.asarray(pcd.normals).astype(np.float32)
#     return normals


import numpy as np
import open3d as o3d
from typing import Optional, Literal


def estimate_normals_o3d(
    xyz: np.ndarray,
    *,
    # 搜索参数（二选一：优先 hybrid）
    method: Literal["hybrid", "knn"] = "hybrid",
    k_est: int = 30,
    radius: Optional[float] = None,      # hybrid 模式下建议传；不传则自动估计
    max_nn: int = 64,                    # hybrid 模式最大邻居数

    # 法向方向统一
    orient_mode: Literal["consistent", "camera", "center_outward", "z+", "none"] = "consistent",
    k_orient: int = 50,
    camera_location: Optional[np.ndarray] = None,  # orient_mode="camera" 时使用

    # 其他
    normalize: bool = True,
    fallback_normal = (0.0, 0.0, 1.0),
    force_float32: bool = True,
) -> np.ndarray:
    """
    更稳的 Open3D 法向估计函数（适合中大点云）

    Args:
        xyz: (N, 3), float32/float64
        method: "hybrid" 或 "knn"
        k_est: knn 模式的邻居数；hybrid 模式下仅用于半径自动估计的参考
        radius: hybrid 搜索半径；None 时自动按点云尺度估计
        max_nn: hybrid 搜索最多邻居数
        orient_mode:
            - "consistent": 邻域传播方向一致化（默认，几何上最稳）
            - "camera": 朝相机方向（需要 camera_location）
            - "center_outward": 相对点云中心向外
            - "z+": 全局尽量朝 +Z
            - "none": 不做方向统一
        k_orient: consistent 模式的传播邻居数
        normalize: 最后做数值归一化
        fallback_normal: 异常法向回退值
        force_float32: 输出 float32（训练里通常更合适）

    Returns:
        normals: (N, 3)
    """
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz shape must be (N,3), got {xyz.shape}")

    n = xyz.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32 if force_float32 else np.float64)

    # 你的场景不是小点云，但仍保留安全处理
    if n < 3:
        out = np.tile(np.asarray(fallback_normal, dtype=np.float64), (n, 1))
        if normalize:
            out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)
        return out.astype(np.float32) if force_float32 else out

    # 去掉非有限点（避免 Open3D 隐式炸掉）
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

    # ---- Open3D 点云 ----
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz_valid.astype(np.float64, copy=False))

    # ---- 邻域搜索参数 ----
    if method == "knn":
        # KNN 更简单，但在密度不均匀时不如 hybrid 稳
        k_est_eff = int(np.clip(k_est, 3, n_valid - 1))
        search_param = o3d.geometry.KDTreeSearchParamKNN(knn=k_est_eff)
    elif method == "hybrid":
        # Hybrid 一般更稳：限制半径 + 限制最大邻居数
        max_nn_eff = int(np.clip(max_nn, 3, n_valid - 1))

        if radius is None:
            # 自动估计一个“够用”的半径（按点云尺度）
            # 经验做法：用 bbox 对角线的一小部分；你可按数据密度再调
            bbox_min = xyz_valid.min(axis=0)
            bbox_max = xyz_valid.max(axis=0)
            diag = float(np.linalg.norm(bbox_max - bbox_min))
            # 给一个偏保守默认；如果点数大且密，可再减小
            radius_eff = max(diag * 0.01, 1e-6)
        else:
            radius_eff = float(radius)

        search_param = o3d.geometry.KDTreeSearchParamHybrid(radius=radius_eff, max_nn=max_nn_eff)
    else:
        raise ValueError(f"Unknown method: {method}")

    # ---- 1) PCA 法向估计 ----
    pcd.estimate_normals(search_param=search_param)
    pcd.normalize_normals()

    # ---- 2) 方向统一 ----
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
            # Open3D 没有直接“朝外”接口，手动做：法向与 (p-center) 点积 < 0 则翻转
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
        # 不中断主流程；若你有 logger，建议在这里打 debug
        pass

    # ---- 3) 数值安全处理 ----
    normals_valid = np.asarray(pcd.normals).copy()

    # 修复 NaN/Inf
    bad = ~np.isfinite(normals_valid).all(axis=1)
    if np.any(bad):
        normals_valid[bad] = np.asarray(fallback_normal, dtype=np.float64)

    # 修复近零向量
    lens = np.linalg.norm(normals_valid, axis=1, keepdims=True)
    tiny = lens[:, 0] < 1e-12
    if np.any(tiny):
        normals_valid[tiny] = np.asarray(fallback_normal, dtype=np.float64)
        lens = np.linalg.norm(normals_valid, axis=1, keepdims=True)

    if normalize:
        normals_valid = normals_valid / (lens + 1e-12)

    # ---- 4) 映射回原始点数（如果存在非有限点） ----
    normals_full = np.tile(np.asarray(fallback_normal, dtype=np.float64), (n, 1))
    normals_full[finite_mask] = normals_valid

    if normalize:
        normals_full /= (np.linalg.norm(normals_full, axis=1, keepdims=True) + 1e-12)

    return normals_full.astype(np.float32) if force_float32 else normals_full



@DATASETS.register_module()
class KPST_HOI4D_Unit(Dataset):

    category_class = ["Toy Car", "Mug", "Laptop", "Storage Furniture", "Bottle", "Safe",
                      "Bowl", "Bucket", "Scissors", "Pliers", "Kettle", "Knife", "Trash Can",
                      "Lamp", "Stapler", "Chair", "Cup"]
    
    color_mean = [0.46259782, 0.46253258, 0.46253258]
    color_std =  [0.693565  , 0.6852543 , 0.68061745]
    voxel_downsample_bar = 0.02
   
    def __init__(self,
                 data_root='datasets/HOI4D_KPST',
                 processed_root='datasets/HOI4D_KPST_processed',
                 split='train',
                 choose_class=None,
                 n_query=64, 
                 voxel_size=0.02,
                 voxel_max=None,
                 transform=None,
                 variable=False,  
                 scale_method=None,
                 unit_r=0.4,
                 aug_cluster=[1.0, 0, 0],               # random, nearest, not used.
                 aug_hand_mask_probe=[1.0, 0.0, 0.0],   # without, full, random-mask (with hand_radius)
                 aug_hand_mask_radius=0.1,
                 eval_with_hand=False,
                 balance_n_cluster=0,
                 balance_temperature=1.0,
                 ):
        # We load all data before experiment since 512G CPU Mem is large enough.

        super().__init__()
        print(f"Eval_MODE: WITH_HAND={eval_with_hand}")
        self.data_root = data_root
        self.processed_root = processed_root
        self.split = split
        self.voxel_size = voxel_size
        self.voxel_max = voxel_max
        self.transform = transform
        self.variable = variable
        self.pipe_transform = PointsToTensor() 
        self.eval_with_hand = eval_with_hand

        if np.abs(sum(aug_hand_mask_probe)-1.0) > 1e-5:
            raise ValueError(f"aug_cluster must sum to 1.0, but get {aug_hand_mask_probe}, sum={sum(aug_hand_mask_probe)}")
        if np.abs(sum(aug_cluster)-1.0) > 1e-5:
            raise ValueError(f"aug_cluster must sum to 1.0, but get {aug_cluster}, sum={sum(aug_cluster)}")
        self.aug_cluster = []
        self.aug_hand_mask_probe = []
        self.n_aug = 0 
        aug_acc, aug_mask_acc = 0, 0 
        for i in range(len(aug_cluster)):
            aug_acc = aug_acc + aug_cluster[i]
            aug_mask_acc = aug_mask_acc + aug_hand_mask_probe[i]
            self.aug_cluster.append(aug_acc)
            self.aug_hand_mask_probe.append(aug_mask_acc)
            if aug_acc == 1.0 and aug_mask_acc == 1.0:
                break 
        self.n_aug = len(self.aug_cluster)
        self.aug_cluster = [0] + self.aug_cluster
        self.aug_hand_mask_probe = [0] + self.aug_hand_mask_probe
        self.aug_hand_mask_radius = aug_hand_mask_radius

        if not os.path.exists(processed_root):
            os.makedirs(processed_root)
        self.choose_class = choose_class

        if split not in ['train', 'val', 'test']:
            raise ValueError(f"split must be in ['train', 'val', 'test'], but split = {split}")

        with open(os.path.join(data_root, 'metadata.json'), "r") as fp:
            self.metadata = json.load(fp)[split]
    
        self.n_data = len(self.metadata)
        logging.info("Totally {} samples in {} set.".format(self.n_data, split))

        self.dtraj_list = []
        self.part_list = []
        self.n_query = n_query
        n_less_query = 0
        print(f"N-Query={self.n_query} for {self.split}")

        ############################################# Original Trajectory Label #########################################
        # pdb.set_trace()
        # filename_traj = os.path.join(processed_root, f'kpst_hoi4d_{split}_traj.pkl')

        # if not os.path.exists(filename_traj):
        #     for meta in tqdm(self.metadata, desc=f'Loading HOI4D_KPST {split} split - Trajectory Label'):
        #         data_fp = os.path.join(data_root, 'data', str(meta['id']))
        #         if os.path.exists(os.path.join(data_fp, 'kpst_traj.npy')) and os.path.exists(os.path.join(data_fp, 'kpst_part_id.npy')):
        #             traj = np.load(os.path.join(data_fp, 'kpst_traj.npy'))                  # (N, T=5, 3)
        #             part = np.load(os.path.join(data_fp, 'kpst_part_id.npy')).reshape(-1)   # (N, )
        #             self.dtraj_list.append(traj)                                            # (N, T=5, 3)
        #             self.part_list.append(part)
        #         else:
        #             self.dtraj_list.append([])
        #             self.part_list.append([])                                             # (N, )
        #         # pdb.set_trace()
            
        #     traj_pkl = {"dtraj": self.dtraj_list, "part": self.part_list}
        #     save_pickle(filename_traj, traj_pkl)
        # else:
        #     traj_pkl = load_pickle(filename_traj)
        #     self.dtraj_list = traj_pkl['dtraj']
        #     self.part_list = traj_pkl['part']
        #     logging.info(f"Load HOI4D_KPST {split} split trajectory successfully.")

        # assert self.n_data == len(self.dtraj_list)
        # assert len(self.dtraj_list) == len(self.part_list)

        ############################################# Original Trajectory Label #########################################
        filename_traj = os.path.join(processed_root, f'kpst_hoi4d_{split}_traj.pkl')


        # print("os.path.exists(filename_traj):-------------------->>>>>", os.path.exists(filename_traj))
        if not os.path.exists(filename_traj):
            valid_metadata = []
            self.dtraj_list = []
            self.part_list = []
            missing = 0

            for meta in tqdm(self.metadata, desc=f'Loading HOI4D_KPST {split} split - Trajectory Label'):
                data_fp = os.path.join(data_root, 'data', str(meta['id']))
                traj_fp = os.path.join(data_fp, 'kpst_traj.npy')
                part_fp = os.path.join(data_fp, 'kpst_part_id.npy')

                if os.path.exists(traj_fp) and os.path.exists(part_fp):
                    traj = np.load(traj_fp)                    # (Q, T, 3)
                    part = np.load(part_fp).reshape(-1)        # (Q,)

                    # 保险：过滤空轨迹 / 维度异常 / Q不一致
                    ok = (isinstance(traj, np.ndarray) and traj.ndim == 3 and traj.shape[0] > 0 and
                        isinstance(part, np.ndarray) and part.ndim == 1 and part.shape[0] == traj.shape[0] and
                        np.isfinite(traj).all())
                    if ok:
                        valid_metadata.append(meta)
                        self.dtraj_list.append(traj)
                        self.part_list.append(part)
                    else:
                        missing += 1
                else:
                    missing += 1

            # ✅ 关键：同步更新 metadata / n_data
            self.metadata = valid_metadata
            self.n_data = len(self.metadata)

            traj_pkl = {"metadata": self.metadata, "dtraj": self.dtraj_list, "part": self.part_list}
            save_pickle(filename_traj, traj_pkl)
            logging.warning(f"[{split}] drop {missing} samples due to missing/invalid traj/part.")
        else:
            # print("11111111111111111111111111111")
            traj_pkl = load_pickle(filename_traj)
            # ✅ 同样从缓存里恢复 metadata，保证对齐
            if "metadata" in traj_pkl:
                self.metadata = traj_pkl["metadata"]
                self.n_data = len(self.metadata)
            self.dtraj_list = traj_pkl['dtraj']
            self.part_list = traj_pkl['part']
            logging.info(f"Load HOI4D_KPST {split} split trajectory successfully.")

        # ✅ 现在这三个一定长度一致
        assert self.n_data == len(self.dtraj_list)
        assert len(self.dtraj_list) == len(self.part_list)




        for part in self.part_list:
            if part.shape[0] < self.n_query:
                n_less_query = n_less_query + 1

        logging.warning(f"[Total: {self.n_data} samples], [Less-n_query: {n_less_query} samples]")
        
        self.balance_n_cluster = balance_n_cluster
        self.balance_temperature = balance_temperature

        # print("balance_n_cluster:=======>", balance_n_cluster)
        # print("balance_temperature======>", balance_temperature)

        filename_traj_balance = os.path.join(processed_root, f'kpst_hoi4d_{split}_traj_balance_{balance_n_cluster}_{balance_temperature}.pkl')
        self.balance_idx_list = []
        if not os.path.exists(filename_traj_balance):
            for i in tqdm(range(len(self.dtraj_list))):
                if balance_n_cluster > 0:
                    dtraj, part = self.dtraj_list[i], self.part_list[i]  # (Q, T, 3)
                    dist = np.sum(np.linalg.norm(dtraj[:, 1:] - dtraj[:, :-1], axis=-1), axis=-1)   # (Q, )
                    balance_idx = self._balance_via_clustering(dist, n_cluster=balance_n_cluster)
                else:
                    balance_idx = np.arange(self.dtraj_list[i].shape[0])
                self.balance_idx_list.append(balance_idx)
            save_pickle(filename_traj_balance, self.balance_idx_list)
            logging.info(f"Save HOI4D_KPST {split} split balance_idx_list successfully.")
        else: 
            # print("here here here here!")
            self.balance_idx_list = load_pickle(filename_traj_balance)
            logging.info(f"Load HOI4D_KPST {split} split balance_idx_list successfully.")

        ############################################# Input PointCloud #########################################
        self.unit_r = unit_r
        data_fp_name = f'kpst_hoi4d_{split}_data_unit_{self.unit_r}_{voxel_size}_{voxel_max}.pkl'
        filename_data = os.path.join(processed_root, data_fp_name)
        self.kps_center = []
        if not os.path.exists(filename_data):
            np.random.seed(0)
            self.data = []
            for idx, meta in tqdm(enumerate(self.metadata), desc=f'Loading HOI4D_KPST {split} split for unit_r={unit_r}, voxel_size={voxel_size}, voxel_max={voxel_max}'):
                data_fp = os.path.join(data_root, 'data', str(meta['id']))
                spcd = np.load(os.path.join(data_fp, 'pcd.npy'))   
                coord = spcd[:, :3]   # (N, 3)  XYZ
                feat = spcd[:, 3:6]   # (N, 3)  RGB
                label = spcd[:, 6]    # (N, 1)  Mask-ID
                dtraj = self.dtraj_list[idx]
                coord, feat, label = self.kps_center_crop(coord, feat, label, dtraj) 
                cdata = np.hstack((coord, feat, np.expand_dims(label, -1))).astype(np.float32)
                self.data.append(cdata)
                
            npoints = np.array([len(data) for data in self.data])
            logging.info('split: %s, median npoints %.1f, avg num points %.1f, std %.1f' % (
                self.split, np.median(npoints), np.average(npoints), np.std(npoints)))
            os.makedirs(processed_root, exist_ok=True)
            with open(filename_data, 'wb') as f:
                pickle.dump(self.data, f)
                logging.info(f"{filename_data} saved successfully")
        else:
            with open(filename_data, 'rb') as f:
                self.data = pickle.load(f)
                logging.info(f"{filename_data} load successfully")

        # print("self.traj_len: ", self.traj_len)
        self.traj_len = self.dtraj_list[0].shape[1]
        self.num_points = self.data[0].shape[0]

        #####
        #  Normal Information
        ####    
        normal_cache_name = f'kpst_hoi4d_{split}_data_unit_{self.unit_r}_{voxel_size}_{voxel_max}_normal_k30.pkl'
        normal_cache_path = os.path.join(processed_root, normal_cache_name)

        self.normal_list = None
        if os.path.exists(normal_cache_path):
            with open(normal_cache_path, 'rb') as f:
                self.normal_list = pickle.load(f)
            logging.info(f"{normal_cache_path} load successfully")
        else:
            logging.info(f"Normal cache not found, computing and saving to {normal_cache_path} ...")
            normal_list = []
            for i in tqdm(range(len(self.data)), desc="Estimating normals"):
                arr = self.data[i].astype(np.float32)  # (N,7) = xyz rgb label
                coord = arr[:, 0:3]
                normal = estimate_normals_o3d(coord)  # (N,3)
                normal_list.append(normal)
            with open(normal_cache_path, 'wb') as f:
                pickle.dump(normal_list, f)
            self.normal_list = normal_list
            logging.info(f"{normal_cache_path} saved successfully")

        # sanity
        assert len(self.normal_list) == len(self.data), "normal_list length mismatch with data"



        ############################################# CLIP Text Features #########################################
        text_filename_data = os.path.join(processed_root, f'kpst_hoi4d_{split}_text.npy')

        if not os.path.exists(text_filename_data):
            clip_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
            clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            clip_feats = []

            for meta in tqdm(self.metadata, desc=f'Get HOI4D_KPST CLIP-Features {split} split'):
                
                object_meta = meta['object']
                object_list = object_meta.split('+')
                if len(object_list) == 2:
                    tool, other = object_list
                    text = f"{tool} {meta['action']} {other}"
                elif len(object_list) == 1:
                    other = object_list[0]
                    text = f"hand {meta['action']} {other}"
                else:
                    raise ValueError(f"unexpected object_list length: {len(object_list)}")

                texts = [text.lower()]
                print(texts)
                inputs = clip_tokenizer(texts, padding=True, return_tensors="pt")
                text_features = clip_model.get_text_features(**inputs)              # (1, 512)
                text_features = text_features.detach().numpy().reshape(-1)

                clip_feats.append(text_features)

            self.clip_feats = np.concatenate(clip_feats, axis=0)
            np.save(text_filename_data, clip_feats)
        else:
            self.clip_feats = np.load(text_filename_data, allow_pickle=True)
            logging.info(f"{text_filename_data} load successfully")

        ############################################# Scaled Trajectory Label #########################################
        self.scale_method = scale_method
        if (scale_method is not None) and (scale_method not in ['TLN', 'TDN', 'SDN']):
            raise ValueError(f"scale_method need to be in ['TLN', 'TDN', 'SDN'],"
                             f"but get scale_method={scale_method}")
        if self.scale_method is not None:
            logging.info(f"Scale Trajectory with {scale_method}")
            scale_fp = os.path.join(processed_root, f'kpst_hoi4d_{split}_{scale_method}_ScaleTraj.pkl')
            self.sstep_list = []
            self.scale_list = []
            if not os.path.exists(scale_fp):
                for dtraj in tqdm(self.dtraj_list, desc=f'Get HOI4D_KPST Scale Trajectory {split} split'):
                    sstep, scale = preprocess_scale_trajectory(dtraj, scale_method=scale_method)
                    # pos[t] - pos[t-1], (Q, 3*(T-1)), (Q, F_scale)
                    self.sstep_list.append(sstep)
                    self.scale_list.append(scale)
                scale_info = {
                    'sstep': self.sstep_list,
                    'scale': self.scale_list
                }
                save_pickle(scale_fp, scale_info)
            else:
                scale_info = pickle.load(open(scale_fp, 'rb'))
                self.sstep_list = scale_info['sstep']
                self.scale_list = scale_info['scale']
                logging.info(f"{scale_fp} load successfully")

        ############################## Choose Specific Class ################################
        if self.choose_class is not None:
            cc_list = self.choose_class
            cc_list = ''.join(cc_list).split(',')
            self.choose_class = [' '.join(c.split('_')) for c in cc_list]
    
        pick_idx_list = []
        class_idx_info = dict()
        for i in range(len(self.metadata)):
            meta = self.metadata[i]
            object_ = meta['object']
            action_ = meta['action']
            if (self.choose_class is None) or (object_ in self.choose_class):
                if object_ not in class_idx_info.keys():
                    class_idx_info[object_] = {'idx': list(), 'action_idx': dict()}
                if action_ not in class_idx_info[object_]['action_idx'].keys():
                    class_idx_info[object_]['action_idx'][action_] = list()
                        
                picked_idx = len(pick_idx_list)
                class_idx_info[object_]['idx'].append(picked_idx)
                class_idx_info[object_]['action_idx'][action_].append(picked_idx)

                # 表示在原本的样本中，哪些样本被选中保留
                pick_idx_list.append(i)
        self.class_idx_info = class_idx_info

        def get_list_idx(l, idxs):
            return [l[i] for i in idxs]
        

        # 过滤一下
        self.metadata = get_list_idx(self.metadata, pick_idx_list)
        self.n_data = len(self.metadata)
        self.data = get_list_idx(self.data, pick_idx_list)
        self.part_list = get_list_idx(self.part_list, pick_idx_list)
        self.dtraj_list = get_list_idx(self.dtraj_list, pick_idx_list)
        self.clip_feats = get_list_idx(self.clip_feats, pick_idx_list)
        self.balance_idx_list = get_list_idx(self.balance_idx_list, pick_idx_list)
        if self.scale_method is not None:
            self.sstep_list = get_list_idx(self.sstep_list, pick_idx_list)
            self.scale_list = get_list_idx(self.scale_list, pick_idx_list)
        print(f"Total n_sample_choose={self.n_data}.")


    def _balance_via_clustering(self, values, n_cluster):   # Scale Rebalance
        if values.shape[0] <= n_cluster:
            return np.arange(values.shape[0])
        
        values = values.reshape(-1, 1)
        kmeans = KMeans(n_clusters=n_cluster, random_state=0).fit(values)
        clusters = kmeans.labels_

        target_per_cluster_list = []
        for cluster in range(n_cluster):
            cnt = len(np.where(clusters == cluster)[0])
            if cnt > 0: target_per_cluster_list.append(cnt)
        tpc = np.array(target_per_cluster_list)
        max_target_per_cluster = tpc.max()
        max_cluster_idx = np.where(tpc == max_target_per_cluster)[0][0]
        max_cluster_size = tpc[max_cluster_idx]
        tpc_ratio = np.exp(tpc/np.sum(tpc)/self.balance_temperature) / np.sum(np.exp(tpc/np.sum(tpc)/self.balance_temperature))
        n_cluster = len(target_per_cluster_list)
        target_per_cluster_list = []
        for i in range(n_cluster):
            tpc_size = (tpc_ratio[i] / tpc_ratio[max_cluster_idx]) * max_cluster_size
            tpc_size = np.max([1, int(tpc_size)])
            target_per_cluster_list.append(tpc_size)

        balanced_idx = []
        for cluster in range(n_cluster):
            cluster_idx = np.where(clusters == cluster)[0]
            target_per_cluster = target_per_cluster_list[cluster]
            
            try:
                if len(cluster_idx) < target_per_cluster:
                    balanced_idx.extend(np.random.choice(cluster_idx, size=target_per_cluster, replace=True))
                else:
                    balanced_idx.extend(np.random.choice(cluster_idx, size=target_per_cluster, replace=False))
            except: 
                pdb.set_trace()

        return np.array(balanced_idx)


    def kps_center_crop(self, coord, feat, label, dtraj):       
        # center = dtraj[:, 0, :].mean(0)   # (3, )
        # is_available = (coord[:, 0] > center[0] - self.unit_r) & \
        #                (coord[:, 0] < center[0] + self.unit_r) & \
        #                (coord[:, 1] > center[1] - self.unit_r) & \
        #                (coord[:, 1] < center[1] + self.unit_r) & \
        #                (coord[:, 2] > center[2] - self.unit_r) & \
        #                (coord[:, 2] < center[2] + self.unit_r)
        # coord = coord[is_available]
        # feat = feat[is_available]
        # label = label[is_available]
        
        coord, feat, label = crop_pc(
            coord, feat, label, self.split, self.voxel_size, self.voxel_max, 
            variable=self.variable,
            voxel_downsample_bar=self.voxel_downsample_bar)

        return coord, feat, label


    def __len__(self):
        return self.n_data

    def _sample_query_cluster(self, n_cluster_aug, pos):     # QPS Augmentation
        if n_cluster_aug == 1:
            # Nearest Cluster Mode
            n_points = len(pos)
            if self.n_query > len(pos):
                sampled_indices = np.random.choice(n_points, size=self.n_query, replace=True).tolist()
            else:
                anchor = np.random.randint(0, len(pos))
                dist = np.linalg.norm(pos - pos[anchor], axis=1)
                idx = np.argsort(dist)
                sampled_indices = idx[:self.n_query].tolist()
        elif n_cluster_aug == 2:
            raise ValueError("cluster_aug_idx = 2 is not used.")
        
        return sampled_indices


    def _get_probe_int(self, acc_probe_list):
        p = random.random()
        ps = None
        for i in range(self.n_aug):
            if acc_probe_list[i] <= p and p <= acc_probe_list[i+1]:
                ps = i
                break
        if ps is None:
            raise ValueError(f"p={p}, aug_cluster={acc_probe_list}, but get None.")
        return ps
    

    def _sample_query(self, part_list, balance_idx, balance_pos):   # (Q, )
        sampled_indices = []
        
        if self.split == 'train':
            n_points = len(balance_idx)   
            # For Training, we sample query points randomly.
            aug_n = self._get_probe_int(self.aug_cluster)
            if aug_n == 0:
                if self.n_query >= n_points:
                    sampled_indices = np.random.choice(n_points, size=self.n_query, replace=True)
                else:
                    sampled_indices = np.random.choice(n_points, size=self.n_query, replace=False)
            else:
                sampled_indices = self._sample_query_cluster(aug_n, balance_pos)
            sampled_indices = balance_idx[sampled_indices]

        elif self.split == 'val':
            n_points = len(balance_idx)  
            # For Validation, we sample query points with fixed interval.
            n_loop = self.n_query // n_points
            sampled_indices = np.tile(np.arange(n_points), n_loop).tolist()
            extra_samples = self.n_query - n_points * n_loop
            if extra_samples > 0:
                interval = n_points // extra_samples
                extra_indices = np.arange(n_points)[::interval][:extra_samples]
                sampled_indices.extend(extra_indices)
            sampled_indices = balance_idx[sampled_indices]

        else:
            n_points = len(part_list)  
            # For Testing, we sample query points with interval according to ground truth part label.
            unique_classes, _ = np.unique(part_list, return_counts=True)
            samples_per_class = self.n_query // len(unique_classes)
            for cls_ in unique_classes:
                # pdb.set_trace()
                indices = np.where(part_list == cls_)[0]
                indices_len = len(indices)
                if indices_len < samples_per_class:
                    interval = 1
                else:
                    interval = indices_len // samples_per_class
                sampled_indices.extend(indices[::interval][:samples_per_class])

            extra_samples = self.n_query - len(sampled_indices)

            total_indices = np.arange(len(part_list))
            total_indices_len = len(total_indices)
            n_loop = extra_samples // total_indices_len
            sampled_indices.extend(total_indices.repeat(n_loop))
            extra_samples = extra_samples - total_indices_len * n_loop

            if extra_samples > 0:
                interval = total_indices_len // extra_samples
                extra_indices = total_indices[::interval][:extra_samples]
                sampled_indices.extend(extra_indices)
                
        return np.array(sampled_indices)
    
    
    def kpst_hand_mask_augmentation(self, coord, feat, label):       # HM Augmentation
        hand_idx = (label == 2).reshape(-1)
        n_points = coord.shape[0]
        if np.sum(hand_idx) == 0: return coord, feat, label
        aug_hand_type = 1 
        if aug_hand_type == 0:   # without hand
            coord, feat, label = coord[~hand_idx], feat[~hand_idx], label[~hand_idx]
        elif aug_hand_type == 1:   # with full hand
            pass
        else:
            coord_h, feat_h, label_h = coord[hand_idx], feat[hand_idx], label[hand_idx]
            coord, feat, label = coord[~hand_idx], feat[~hand_idx], label[~hand_idx]
            anchor = np.random.randint(0, len(coord_h))
            dist = np.linalg.norm(coord_h-coord_h[anchor], axis=-1)
            hand_del_idx = dist < self.aug_hand_mask_radius
            if np.sum(hand_del_idx) < coord_h.shape[0]:
                coord_h, feat_h, label_h = coord_h[~hand_del_idx], feat_h[~hand_del_idx], label_h[~hand_del_idx]
                coord, feat = np.concatenate([coord, coord_h], axis=0), np.concatenate([feat, feat_h], axis=0)
                label = np.concatenate([label, label_h], axis=0)
            else:
                pass
        if coord.shape[0] < n_points:
            fill_idx = np.random.choice(coord.shape[0], size=n_points-coord.shape[0], replace=True).tolist()
            coord = np.concatenate([coord, coord[fill_idx]], axis=0)
            feat = np.concatenate([feat, feat[fill_idx]], axis=0)
            label = np.concatenate([label, label[fill_idx]], axis=0)
        return coord, feat, label


    def get_all_query(self, idx, kps_norm=True, origin=False):          # for inference & visualization (all_query_pont together)
        if idx > self.n_data:
            raise ValueError(f"idx must be less than n_data={self.n_data}, but idx = {idx}")
        if origin is False:
            coord, feat, label = np.split(self.data[idx], [3, 6], axis=1)
        else:
            meta = self.metadata[idx]
            data_fp = os.path.join(self.data_root, 'data', str(meta['id']))
            spcd = np.load(os.path.join(data_fp, 'pcd.npy'))                        # (N, 7)
            coord = spcd[:, :3]   # (N, 3)  XYZ 
            feat = spcd[:, 3:6]   # (N, 3)  RGB
            label = spcd[:, 6:7]
        
        dtraj = self.dtraj_list[idx]   # (Q, T=5, 3)
        coord, feat, label = self.kpst_hand_mask_augmentation(coord, feat, label)

        data = {'pos': coord.astype(np.float32),                           # (N, 3)  XYZ
                'x': feat.astype(np.float32),                              # (N, 3)  RGB
                'dtraj': dtraj.astype(np.float32),                         # (Q, T=5, 3)
                'text_feat': self.clip_feats[idx].astype(np.float32)       # (512)
                }
        if kps_norm is True:
            coord_norm = data['dtraj'][:, 0, :].mean(0)
        else:
            coord_norm = data['pos'].mean(0)

        if self.transform is not None:
            data = self.transform(data)

        desc = self.metadata[idx]['action'] + ' ' + self.metadata[idx]['object']
        data_fp = '_'.join(self.metadata[idx]['index'].split(' '))
        img_idx = self.metadata[idx]['img']
        if data_fp.startswith('recorded_rgbd'):
            data_fp = os.path.join('/home/ycb/kpst_aff/datasets/EgoSoft_DEMO', data_fp)
            rgb_fp = os.path.join(data_fp, f'rgb_{img_idx}.png')
            dep_fp = os.path.join(data_fp, f'depth_{img_idx}.png')
            camera_in = np.load(os.path.join(data_fp, 'camera_in.npy'))
            camera = o3d.camera.PinholeCameraIntrinsic()
            camera.set_intrinsics(1280, 720, camera_in[0,0], camera_in[1,1], camera_in[0,2], camera_in[1,2])
        else:
            data_fp = os.path.join('/public/datasets_yl/HOI4D', data_fp)
            rgb_fp = os.path.join(data_fp, 'align_rgb', str(img_idx).zfill(5)+'.jpg')
            dep_fp = os.path.join(data_fp, 'align_depth', str(img_idx).zfill(5)+'.png')
            camera = o3d.camera.PinholeCameraIntrinsic(o3d.camera.PinholeCameraIntrinsicParameters.Kinect2ColorCameraDefault)

        depth = o3d.io.read_image(dep_fp)
        color_raw = o3d.io.read_image(rgb_fp)
        rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(color_raw, depth,convert_rgb_to_intensity=False)
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, camera ,extrinsic=np.eye(4))
        pos = np.asarray(pcd.points)
        col = np.asarray(pcd.colors)
        spcd = np.concatenate([pos-coord_norm, col, np.zeros((pos.shape[0], 1))], axis=1)

        return data, spcd[:, :6], self.part_list[idx], desc


    def __getitem__(self, idx):
        

        data_idx = idx % self.n_data
        coord, feat, label = np.split(self.data[data_idx], [3, 6], axis=1)
        balance_idx = self.balance_idx_list[idx]   # (Q, )
        query_idx = self._sample_query(self.part_list[idx], balance_idx, 
                                       self.dtraj_list[idx][balance_idx, 0, :])
        dtraj = self.dtraj_list[idx][query_idx]   # (Q, T=5, 3)


        normal = self.normal_list[data_idx].astype(np.float32)  # (N,3)
        # feat = np.concatenate([normal], axis=1).astype(np.float32)  # (N,6) = RGB+normal

        coord, feat, label = self.kpst_hand_mask_augmentation(coord, feat, label)
        data = {'pos': coord.astype(np.float32),                           # (N, 3)  XYZ
                'x': feat.astype(np.float32),                              # (N, 3)  RGB
                'normal': normal,                                          # (N, 3)
                'dtraj': dtraj.astype(np.float32),                         # (Q, T=5, 3)
                'text_feat': self.clip_feats[idx].astype(np.float32)       # (512)
                }
        
        if self.transform is not None:
            data = self.transform(data)  

        pack = dict()
        ############################## Scale Trajectory Package ################################
        # if (self.split == 'train') and (self.scale_method is not None):
        if (self.scale_method is not None):
            sstep = self.sstep_list[idx][query_idx]
            scale = self.scale_list[idx][query_idx]
            pack['ScaleTraj_sstep'] = sstep
            pack['ScaleTraj_scale'] = scale

        data['pack'] = pack


        # meta = self.metadata[data_idx]
        # data['meta'] = {
        #     'id': meta.get('id', -1),
        #     'index': meta.get('index', ''),
        #     'img': meta.get('img', -1),
        #     'object': meta.get('object', ''),
        #     'action': meta.get('action', ''),
        #     'split': self.split,
        #     'data_idx': int(data_idx),
        # }
        # # 让 audit 能检查 hand label 分布（你现在 split 后 label 在局部变量 label 里）
        # data['label'] = label.astype(np.int64).reshape(-1)   # 关键：别丢


        return data


MIXED_CACHE_ROOTS = (
    "/root/ljx/unified_flow/full_bg",
    "/mnt/luye/postprocess_GT",
)


def _load_mixed_cache_roots(split, unit_r, voxel_size, voxel_max,
                            balance_n_cluster, balance_temperature,
                            scale_method, load_normals=False):
    metadata = []
    dtraj_list = []
    part_list = []
    balance_idx_list = []
    data = []
    clip_feats = []
    normal_list = []
    sstep_list = []
    scale_list = []

    for root in MIXED_CACHE_ROOTS:
        traj_fp = os.path.join(root, f"kpst_hoi4d_{split}_traj.pkl")
        balance_fp = os.path.join(root, f"kpst_hoi4d_{split}_traj_balance_{balance_n_cluster}_{balance_temperature}.pkl")
        data_fp = os.path.join(root, f"kpst_hoi4d_{split}_data_unit_{unit_r}_{voxel_size}_{voxel_max}.pkl")
        text_fp = os.path.join(root, f"kpst_hoi4d_{split}_text.npy")

        for fp in (traj_fp, balance_fp, data_fp, text_fp):
            if not os.path.exists(fp):
                raise FileNotFoundError(fp)

        traj_pkl = load_pickle(traj_fp)
        root_metadata = traj_pkl.get("metadata")
        if root_metadata is None:
            with open(os.path.join(root, "metadata.json"), "r") as fp:
                root_metadata = json.load(fp)[split]
        root_dtraj = traj_pkl["dtraj"]
        root_part = traj_pkl["part"]
        root_balance = load_pickle(balance_fp)
        with open(data_fp, "rb") as fp:
            root_data = pickle.load(fp)
        root_text = np.load(text_fp, allow_pickle=True)

        expected_len = len(root_metadata)
        lengths = [len(root_dtraj), len(root_part), len(root_balance), len(root_data), len(root_text)]
        if any(length != expected_len for length in lengths):
            raise ValueError(f"Mixed cache length mismatch in {root} split={split}: "
                             f"metadata={expected_len}, lengths={lengths}")

        metadata.extend(root_metadata)
        dtraj_list.extend(root_dtraj)
        part_list.extend(root_part)
        balance_idx_list.extend(root_balance)
        data.extend(root_data)
        clip_feats.append(root_text)

        if load_normals:
            normal_fp = os.path.join(root, f"kpst_hoi4d_{split}_data_unit_{unit_r}_{voxel_size}_{voxel_max}_normal_k30.pkl")
            if not os.path.exists(normal_fp):
                raise FileNotFoundError(normal_fp)
            with open(normal_fp, "rb") as fp:
                root_normals = pickle.load(fp)
            if len(root_normals) != expected_len:
                raise ValueError(f"Normal cache length mismatch in {root} split={split}: "
                                 f"metadata={expected_len}, normals={len(root_normals)}")
            normal_list.extend(root_normals)

        if scale_method is not None:
            scale_fp = os.path.join(root, f"kpst_hoi4d_{split}_{scale_method}_ScaleTraj.pkl")
            if not os.path.exists(scale_fp):
                raise FileNotFoundError(scale_fp)
            with open(scale_fp, "rb") as fp:
                scale_info = pickle.load(fp)
            root_sstep = scale_info["sstep"]
            root_scale = scale_info["scale"]
            if len(root_sstep) != expected_len or len(root_scale) != expected_len:
                raise ValueError(f"ScaleTraj cache length mismatch in {root} split={split}: "
                                 f"metadata={expected_len}, sstep={len(root_sstep)}, scale={len(root_scale)}")
            sstep_list.extend(root_sstep)
            scale_list.extend(root_scale)

    cache = {
        "metadata": metadata,
        "dtraj": dtraj_list,
        "part": part_list,
        "balance": balance_idx_list,
        "data": data,
        "clip_feats": np.concatenate(clip_feats, axis=0),
    }
    if load_normals:
        cache["normal"] = normal_list
    if scale_method is not None:
        cache["sstep"] = sstep_list
        cache["scale"] = scale_list
    return cache


@DATASETS.register_module()
class KPST_HOI4D_MixedCache(KPST_HOI4D_Unit):
    def __init__(self,
                 data_root='datasets/HOI4D_KPST',
                 processed_root='datasets/HOI4D_KPST_processed',
                 split='train',
                 choose_class=None,
                 n_query=64,
                 voxel_size=0.02,
                 voxel_max=None,
                 transform=None,
                 variable=False,
                 scale_method=None,
                 unit_r=0.4,
                 aug_cluster=[1.0, 0, 0],
                 aug_hand_mask_probe=[1.0, 0.0, 0.0],
                 aug_hand_mask_radius=0.1,
                 eval_with_hand=False,
                 balance_n_cluster=0,
                 balance_temperature=1.0,
                 ):
        Dataset.__init__(self)
        print(f"Eval_MODE: WITH_HAND={eval_with_hand}")
        self.data_root = data_root
        self.processed_root = processed_root
        self.split = split
        self.voxel_size = voxel_size
        self.voxel_max = voxel_max
        self.transform = transform
        self.variable = variable
        self.pipe_transform = PointsToTensor()
        self.eval_with_hand = eval_with_hand

        if np.abs(sum(aug_hand_mask_probe) - 1.0) > 1e-5:
            raise ValueError(f"aug_cluster must sum to 1.0, but get {aug_hand_mask_probe}, sum={sum(aug_hand_mask_probe)}")
        if np.abs(sum(aug_cluster) - 1.0) > 1e-5:
            raise ValueError(f"aug_cluster must sum to 1.0, but get {aug_cluster}, sum={sum(aug_cluster)}")
        self.aug_cluster = []
        self.aug_hand_mask_probe = []
        self.n_aug = 0
        aug_acc, aug_mask_acc = 0, 0
        for i in range(len(aug_cluster)):
            aug_acc = aug_acc + aug_cluster[i]
            aug_mask_acc = aug_mask_acc + aug_hand_mask_probe[i]
            self.aug_cluster.append(aug_acc)
            self.aug_hand_mask_probe.append(aug_mask_acc)
            if aug_acc == 1.0 and aug_mask_acc == 1.0:
                break
        self.n_aug = len(self.aug_cluster)
        self.aug_cluster = [0] + self.aug_cluster
        self.aug_hand_mask_probe = [0] + self.aug_hand_mask_probe
        self.aug_hand_mask_radius = aug_hand_mask_radius

        if split not in ['train', 'val', 'test']:
            raise ValueError(f"split must be in ['train', 'val', 'test'], but split = {split}")

        self.choose_class = choose_class
        self.n_query = n_query
        self.balance_n_cluster = balance_n_cluster
        self.balance_temperature = balance_temperature
        self.unit_r = unit_r
        self.scale_method = scale_method
        if (scale_method is not None) and (scale_method not in ['TLN', 'TDN', 'SDN']):
            raise ValueError(f"scale_method need to be in ['TLN', 'TDN', 'SDN'],"
                             f"but get scale_method={scale_method}")

        print(f"N-Query={self.n_query} for {self.split}")
        cache = _load_mixed_cache_roots(
            split, unit_r, voxel_size, voxel_max,
            balance_n_cluster, balance_temperature,
            scale_method, load_normals=True)

        self.metadata = cache["metadata"]
        self.dtraj_list = cache["dtraj"]
        self.part_list = cache["part"]
        self.balance_idx_list = cache["balance"]
        self.data = cache["data"]
        self.clip_feats = cache["clip_feats"]
        self.normal_list = cache["normal"]
        if self.scale_method is not None:
            self.sstep_list = cache["sstep"]
            self.scale_list = cache["scale"]

        self.n_data = len(self.metadata)
        self.traj_len = self.dtraj_list[0].shape[1]
        self.num_points = self.data[0].shape[0]
        logging.info("Loaded mixed cache split=%s with %d samples from %s",
                     split, self.n_data, MIXED_CACHE_ROOTS)

        n_less_query = sum(1 for part in self.part_list if part.shape[0] < self.n_query)
        logging.warning(f"[Total: {self.n_data} samples], [Less-n_query: {n_less_query} samples]")

        if self.choose_class is not None:
            cc_list = self.choose_class
            cc_list = ''.join(cc_list).split(',')
            self.choose_class = [' '.join(c.split('_')) for c in cc_list]

        pick_idx_list = []
        class_idx_info = dict()
        for i, meta in enumerate(self.metadata):
            object_ = meta['object']
            action_ = meta['action']
            if (self.choose_class is None) or (object_ in self.choose_class):
                if object_ not in class_idx_info:
                    class_idx_info[object_] = {'idx': list(), 'action_idx': dict()}
                if action_ not in class_idx_info[object_]['action_idx']:
                    class_idx_info[object_]['action_idx'][action_] = list()
                picked_idx = len(pick_idx_list)
                class_idx_info[object_]['idx'].append(picked_idx)
                class_idx_info[object_]['action_idx'][action_].append(picked_idx)
                pick_idx_list.append(i)
        self.class_idx_info = class_idx_info

        def get_list_idx(l, idxs):
            return [l[i] for i in idxs]

        self.metadata = get_list_idx(self.metadata, pick_idx_list)
        self.n_data = len(self.metadata)
        self.data = get_list_idx(self.data, pick_idx_list)
        self.part_list = get_list_idx(self.part_list, pick_idx_list)
        self.dtraj_list = get_list_idx(self.dtraj_list, pick_idx_list)
        self.clip_feats = get_list_idx(self.clip_feats, pick_idx_list)
        self.balance_idx_list = get_list_idx(self.balance_idx_list, pick_idx_list)
        self.normal_list = get_list_idx(self.normal_list, pick_idx_list)
        if self.scale_method is not None:
            self.sstep_list = get_list_idx(self.sstep_list, pick_idx_list)
            self.scale_list = get_list_idx(self.scale_list, pick_idx_list)
        print(f"Total n_sample_choose={self.n_data}.")
