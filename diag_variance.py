"""
诊断脚本：打印 MyGNN 每层 embedding 方差 + 正负样本 y_pred 均值
"""
import torch, numpy as np, sys
sys.path.insert(0, '/root/kpath')

from dataset import PathDataset
from models import MyGNN

# ===== 配置: gnn_k4_10k/new2_r8 =====
k = 4
hidden_dim_ratio = 8
q = 4096
h = int(k * (2 ** k) * hidden_dim_ratio)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 先加载模型
ckpt = torch.load('./gnn_k4_10k/model/new2_r8/model.pth', map_location=device, weights_only=False)
trained_model = ckpt['trained'].to(device)
trained_model.eval()

rand_model = MyGNN(k=k, d=k, hidden_dim=h, q=q,
                   share_weights=True, use_jk=False, use_mlp=False, use_norm=False)
rand_model.to(device)
rand_model.eval()

print(f"k={k}, d={h}, q={q}\n")

# 加载数据
val_dataset = PathDataset(root='./gnn_k4_10k/data/val')

# ===== 1. 层方差 (用第一个 batch) =====
batch0 = val_dataset[0].to(device)
y0 = batch0.y
pos0 = (y0 == 1)
neg0 = (y0 == 0)

print("=" * 80)
print(f"  Layer-wise statistics (batch[0], {batch0.x.shape[0]} nodes)")
print("=" * 80)

for label, model in [("Random Init", rand_model), ("Trained (new2_r8)", trained_model)]:
    print(f"\n  [{label}]")
    print(f"  {'Layer':<30} | {'Mean':>10} | {'Std':>10}")
    print(f"  {'-'*54}")

    with torch.no_grad():
        x = batch0.x
        ei = batch0.edge_index

        x_emb = x @ model.embedding.weight
        print(f"  {'embedding':<30} | {x_emb.mean().item():>10.6f} | {x_emb.std().item():>10.6f}")

        for i, gnn in enumerate(model.gnn_layers):
            x_emb = gnn(x_emb, ei)
            print(f"  {'gnn_layer[' + str(i) + ']':<30} | {x_emb.mean().item():>10.6f} | {x_emb.std().item():>10.6f}")

        aggr = model.final_aggregator(x_emb, ei)
        h_v = torch.cat([x_emb, aggr], dim=1)
        rrf_pre = model.rrf_layer.lin(h_v)
        active = (rrf_pre > 0).float().mean().item()

        z_v = model.rrf_layer(h_v)
        dead = (z_v.max(dim=0).values == 0).sum().item()
        out = model.readout(z_v).squeeze(-1)

        print(f"  {'h_v (2d)':<30} | {h_v.mean().item():>10.6f} | {h_v.std().item():>10.6f}")
        print(f"  {'RRF pre-ReLU':<30} | {rrf_pre.mean().item():>10.6f} | {rrf_pre.std().item():>10.6f}  ReLU_active={active:.3f}")
        print(f"  {'z_v (after ReLU)':<30} | {z_v.mean().item():>10.6f} | {z_v.std().item():>10.6f}  dead={dead}/{q}")
        print(f"  {'y_pred':<30} | {out.mean().item():>10.6f} | {out.std().item():>10.6f}")

        pos_mean = out[pos0].mean().item() if pos0.sum() > 0 else float('nan')
        neg_mean = out[neg0].mean().item() if neg0.sum() > 0 else float('nan')
        print(f"  {'  y_pred[y==1].mean()':<30} | {pos_mean:>10.6f}  (n={pos0.sum().item()})")
        print(f"  {'  y_pred[y==0].mean()':<30} | {neg_mean:>10.6f}  (n={neg0.sum().item()})")

# ===== 2. 汇总所有 batch 的正负样本预测 =====
print(f"\n{'='*80}")
print(f"  Aggregate over {len(val_dataset)} val graphs")
print(f"{'='*80}")

all_pos_t, all_neg_t = [], []
all_pos_r, all_neg_r = [], []

for idx in range(len(val_dataset)):
    batch = val_dataset[idx].to(device)
    y = batch.y
    pos_mask = (y == 1)
    neg_mask = (y == 0)

    with torch.no_grad():
        out_t = trained_model(batch.x, batch.edge_index)
        out_r = rand_model(batch.x, batch.edge_index)

    if pos_mask.sum() > 0:
        all_pos_t.extend(out_t[pos_mask].cpu().tolist())
        all_pos_r.extend(out_r[pos_mask].cpu().tolist())
    if neg_mask.sum() > 0:
        all_neg_t.extend(out_t[neg_mask].cpu().tolist())
        all_neg_r.extend(out_r[neg_mask].cpu().tolist())

def report(name, vals):
    if vals:
        arr = np.array(vals)
        print(f"  {name:<38} mean={arr.mean():>10.6f}  std={arr.std():>9.6f}  n={len(arr)}")

report("Random Init  y_pred[y==1]", all_pos_r)
report("Random Init  y_pred[y==0]", all_neg_r)
report("Trained      y_pred[y==1]", all_pos_t)
report("Trained      y_pred[y==0]", all_neg_t)

if all_pos_t and all_neg_t:
    pos_arr = np.array(all_pos_t)
    neg_arr = np.array(all_neg_t)
    var_pos = pos_arr.var()
    var_neg = neg_arr.var()
    separation = (pos_arr.mean() - neg_arr.mean()) / np.sqrt(var_pos + var_neg + 1e-8)
    pos_acc = (pos_arr > 0.5).mean()
    neg_acc = (neg_arr <= 0.5).mean()
    print(f"\n  Trained separation (d'):  {separation:.4f}")
    print(f"  Trained pos acc (>0.5):   {pos_acc:.4f}  ({int(pos_acc*len(pos_arr))}/{len(pos_arr)})")
    print(f"  Trained neg acc (<=0.5):  {neg_acc:.4f}  ({int(neg_acc*len(neg_arr))}/{len(neg_arr)})")
    # 正负预测值分布
    print(f"  y_pred[y==1] range:       [{pos_arr.min():.4f}, {pos_arr.max():.4f}]")
    print(f"  y_pred[y==0] range:       [{neg_arr.min():.4f}, {neg_arr.max():.4f}]")
