"""
统计: 正/负样本在 z_v 特征空间中的最近邻距离
"""
import torch, numpy as np, sys
sys.path.insert(0, '/root/kpath')
from dataset import PathDataset
from models import MyGNN
from sklearn.neighbors import NearestNeighbors

# ===== 配置 =====
k = 4; ratio = 8; q = 4096  # new2_r8
h = int(k * (2**k) * ratio)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"k={k}, d={h}, q={q}")

torch.manual_seed(1110011)
model = MyGNN(k=k, d=k, hidden_dim=h, q=q,
              share_weights=True, use_jk=False, use_mlp=False, use_norm=False)
model.to(device)
model.eval()

val_ds = PathDataset(root=f'./gnn_k4_10k/data/val')
print(f"val set: {len(val_ds)} graphs")

# 提取所有节点的 z_v
all_z, all_y = [], []
with torch.no_grad():
    for idx in range(len(val_ds)):
        batch = val_ds[idx].to(device)
        x = batch.x @ model.embedding.weight
        for gnn in model.gnn_layers:
            x = gnn(x, batch.edge_index)
        aggr = model.final_aggregator(x, batch.edge_index)
        h_v = torch.cat([x, aggr], dim=1)
        z_v = model.rrf_layer(h_v)  # [n_nodes, q]
        all_z.append(z_v.cpu().numpy())
        all_y.append(batch.y.cpu().numpy())

Z = np.concatenate(all_z, axis=0)
Y = np.concatenate(all_y, axis=0)
print(f"total nodes: {len(Y)}  pos={int(Y.sum())}  neg={len(Y)-int(Y.sum())}")

Z_pos = Z[Y == 1]
Z_neg = Z[Y == 0]
print(f"Z_pos: {Z_pos.shape}, Z_neg: {Z_neg.shape}")

# ---- 1. 正→最近负 ----
nn_pos2neg = NearestNeighbors(n_neighbors=1, metric='euclidean', n_jobs=-1)
nn_pos2neg.fit(Z_neg)
dist_pos2neg, idx_pos2neg = nn_pos2neg.kneighbors(Z_pos, n_neighbors=1)
dist_pos2neg = dist_pos2neg.ravel()

# ---- 2. 正→最近正 (排除自身) ----
nn_pos2pos = NearestNeighbors(n_neighbors=2, metric='euclidean', n_jobs=-1)
nn_pos2pos.fit(Z_pos)
dist_pos2pos, _ = nn_pos2pos.kneighbors(Z_pos, n_neighbors=2)
dist_pos2pos = dist_pos2pos[:, 1]  # 最近的非自身

# ---- 3. 负→最近正 ----
nn_neg2pos = NearestNeighbors(n_neighbors=1, metric='euclidean', n_jobs=-1)
nn_neg2pos.fit(Z_pos)
dist_neg2pos, _ = nn_neg2pos.kneighbors(Z_neg, n_neighbors=1)
dist_neg2pos = dist_neg2pos.ravel()

# ---- 4. 负→最近负 ----
nn_neg2neg = NearestNeighbors(n_neighbors=2, metric='euclidean', n_jobs=-1)
nn_neg2neg.fit(Z_neg)
dist_neg2neg, _ = nn_neg2neg.kneighbors(Z_neg, n_neighbors=2)
dist_neg2neg = dist_neg2neg[:, 1]

print(f"\n{'='*60}")
print(f"Nearest Neighbor distances in z_v space (q={q}, d={h})")
print(f"{'='*60}")
print(f"  pos→nearest_neg:  mean={dist_pos2neg.mean():.2f}  std={dist_pos2neg.std():.2f}  "
      f"p10={np.percentile(dist_pos2neg,10):.2f}  p50={np.percentile(dist_pos2neg,50):.2f}  p90={np.percentile(dist_pos2neg,90):.2f}")
print(f"  pos→nearest_pos:  mean={dist_pos2pos.mean():.2f}  std={dist_pos2pos.std():.2f}  "
      f"p10={np.percentile(dist_pos2pos,10):.2f}  p50={np.percentile(dist_pos2pos,50):.2f}  p90={np.percentile(dist_pos2pos,90):.2f}")
print(f"  neg→nearest_pos:  mean={dist_neg2pos.mean():.2f}  std={dist_neg2pos.std():.2f}  "
      f"p10={np.percentile(dist_neg2pos,10):.2f}  p50={np.percentile(dist_neg2pos,50):.2f}  p90={np.percentile(dist_neg2pos,90):.2f}")
print(f"  neg→nearest_neg:  mean={dist_neg2neg.mean():.2f}  std={dist_neg2neg.std():.2f}  "
      f"p10={np.percentile(dist_neg2neg,10):.2f}  p50={np.percentile(dist_neg2neg,50):.2f}  p90={np.percentile(dist_neg2neg,90):.2f}")

# 分离度: 跨类距离 / 类内距离
ratio_pos = dist_pos2neg.mean() / dist_pos2pos.mean()
ratio_neg = dist_neg2pos.mean() / dist_neg2neg.mean()
print(f"\n  Separation ratio (higher = better):")
print(f"    pos: d_cross/d_within = {dist_pos2neg.mean():.1f}/{dist_pos2pos.mean():.1f} = {ratio_pos:.3f}")
print(f"    neg: d_cross/d_within = {dist_neg2pos.mean():.1f}/{dist_neg2neg.mean():.1f} = {ratio_neg:.3f}")
print(f"  (>1.0 means cross-class pairs are farther apart than within-class pairs)")
