import os, argparse
import numpy as np
import cv2
import open3d as o3d

def num2d(i): return f"{i:05d}"

def load_rgb(fp):
    img = cv2.imread(fp, cv2.IMREAD_COLOR)
    if img is None: raise FileNotFoundError(fp)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def load_depth(fp):
    dep = cv2.imread(fp, cv2.IMREAD_UNCHANGED)
    if dep is None: raise FileNotFoundError(fp)
    if dep.ndim != 2: raise ValueError(dep.shape)
    return dep

def kinect2_K():
    intr = o3d.camera.PinholeCameraIntrinsic(
        o3d.camera.PinholeCameraIntrinsicParameters.Kinect2ColorCameraDefault
    )
    return intr.intrinsic_matrix.copy()

ap = argparse.ArgumentParser()
ap.add_argument("--data_root", required=True)
ap.add_argument("--seq", required=True)
ap.add_argument("--frame", type=int, required=True)
ap.add_argument("--depth_metric", type=float, default=1000.0)
ap.add_argument("--edge_mm", type=float, default=80.0)
ap.add_argument("--out", default="raw_pc_edge_only.pcd")
args = ap.parse_args()

rgb_fp = os.path.join(args.data_root, args.seq, "align_rgb", f"{num2d(args.frame)}.jpg")
dep_fp = os.path.join(args.data_root, args.seq, "align_depth", f"{num2d(args.frame)}.png")

rgb = load_rgb(rgb_fp)
dep = load_depth(dep_fp)
H, W = dep.shape

K = kinect2_K()
Kinv = np.linalg.inv(K)

zmm = dep.astype(np.float32)
gx = np.abs(np.diff(zmm, axis=1, prepend=zmm[:, :1]))
gy = np.abs(np.diff(zmm, axis=0, prepend=zmm[:1, :]))
edge = (gx > args.edge_mm) | (gy > args.edge_mm)

valid = (dep > 0) & (~edge)
print("valid ratio dep>0:", (dep>0).mean(), "after edge filter:", valid.mean())

v,u = np.where(valid)
z = dep[v,u].astype(np.float32) / args.depth_metric

uvz = np.stack([u*z, v*z, z], axis=0)
XYZ = (Kinv @ uvz).T.astype(np.float64, copy=False)

pc = o3d.geometry.PointCloud()
pc.points = o3d.utility.Vector3dVector(np.ascontiguousarray(XYZ))
pc.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(rgb[v,u].astype(np.float64)/255.0))

o3d.io.write_point_cloud(args.out, pc, write_ascii=False, compressed=False)
print("[OK] wrote", args.out, "points=", len(pc.points))



# python /home/ljx/文档/work/general_flow/data/HOI4D/debug/test_pcd.py --data_root /media/ljx/UBU/data/HOI4D/HOI4D_release --seq ZY20210800004/H4/C20/N50/S301/s03/T2 --frame 123

# python /home/ljx/文档/work/general_flow/data/HOI4D/debug/test_pcd.py \
#   --data_root /media/ljx/UBU/data/HOI4D/HOI4D_release \
#   --anno_root /media/ljx/UBU/data/HOI4D/HOI4D_annotations \
#   --seq ZY20210800004/H4/C20/N50/S301/s03/T2 \
#   --frame 123 \
#   --K kinect2
