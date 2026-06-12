
import open3d as o3d, numpy as np

pc = o3d.io.read_point_cloud("/home/ljx/文档/work/general_flow/process_data_debug/HOI4D_TEST/data/119/pcd.npy")
pts = np.asarray(pc.points)

# 用 DBSCAN 粗聚类看是否存在“主要两大块”
labels = np.array(pc.cluster_dbscan(eps=0.03, min_points=50, print_progress=False))
valid = labels >= 0
labs, cnt = np.unique(labels[valid], return_counts=True)
order = np.argsort(-cnt)

print("num clusters:", len(labs))
for i in range(min(5, len(order))):
    print(f"cluster {i}: label={labs[order[i]]}, size={cnt[order[i]]}")

# 取最大的两簇，算最近距离（采样一点避免太慢）
if len(order) >= 2:
    c0 = pts[labels == labs[order[0]]]
    c1 = pts[labels == labs[order[1]]]
    s0 = c0[np.random.choice(len(c0), min(3000, len(c0)), replace=False)]
    s1 = c1[np.random.choice(len(c1), min(3000, len(c1)), replace=False)]
    # 粗暴最近距离
    dmin = np.min(((s0[:,None,:]-s1[None,:,:])**2).sum(-1))**0.5
    print("approx nearest distance between top2 clusters (m):", dmin)

