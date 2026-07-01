"""
全量扫描: q=20000 下所有 val 样本的 y_pred 分布
"""
import torch, numpy as np, sys
sys.path.insert(0, '/root/kpath')

from dataset import PathDataset
from models import MyGNN

k = 4
q = 20000
h = int(k * (2 ** k) * 8)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

val_dataset = PathDataset(root='./gnn_k4_10k/data/val')

# 用论文标准 seed
torch.manual_seed(1110011)
model = MyGNN(k=k, d=k, hidden_dim=h, q=q,
              share_weights=True, use_jk=False, use_mlp=False, use_norm=False)
model.to(device)
model.eval()

all_preds, all_labels = [], []
all_z_norms = []

with torch.no_grad():
    for idx in range(len(val_dataset)):
        batch = val_dataset[idx].to(device)
        # Manual forward to capture z_v
        x = batch.x @ model.embedding.weight
        for gnn in model.gnn_layers:
            x = gnn(x, batch.edge_index)
        aggr = model.final_aggregator(x, batch.edge_index)
        h_v = torch.cat([x, aggr], dim=1)
        z_v = model.rrf_layer(h_v)
        out = model.readout(z_v).squeeze(-1)

        all_preds.extend(out.cpu().tolist())
        all_labels.extend(batch.y.cpu().tolist())
        all_z_norms.extend(z_v.norm(dim=1).cpu().tolist())

preds = np.array(all_preds)
labels = np.array(all_labels)
z_norms = np.array(all_z_norms)
pos = preds[labels == 1]
neg = preds[labels == 0]

mse = ((preds - labels) ** 2).mean()
print(f"Total nodes: {len(preds)} (pos={len(pos)}, neg={len(neg)})")
print(f"y_pred: mean={preds.mean():.3f} std={preds.std():.3f} min={preds.min():.3f} max={preds.max():.3f}")
print(f"Expected MSE (random init): {mse:.3f}")
print(f"pos mean={pos.mean():.3f} std={pos.std():.3f} range=[{pos.min():.3f}, {pos.max():.3f}]")
print(f"neg mean={neg.mean():.3f} std={neg.std():.3f} range=[{neg.min():.3f}, {neg.max():.3f}]")
print(f"||z_v||: mean={z_norms.mean():.1f} std={z_norms.std():.1f} min={z_norms.min():.1f} max={z_norms.max():.1f}")

# Extreme values: what fraction has |y| > 10, 50, 100?
for threshold in [10, 50, 100, 500]:
    frac = (np.abs(preds) > threshold).mean()
    print(f"  |y_pred| > {threshold:4d}: {frac:.4f} ({frac*len(preds):.0f} nodes)")

# Check readout weight to z alignment
w = model.readout.weight.data.cpu().numpy().squeeze()
w_norm = np.linalg.norm(w)
print(f"\nReadout: ||w|| = {w_norm:.4f}, max |w_i| = {np.abs(w).max():.6f}")
print(f"Max possible |y| from Cauchy-Schwarz: ||w|| * max||z|| = {w_norm:.3f} * {z_norms.max():.1f} = {w_norm * z_norms.max():.1f}")
