"""
探针实验模块：用于探测GNN各层学到的表示
"""
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from torch.utils.data import TensorDataset, DataLoader as TorchDataLoader
from tqdm import tqdm

from dataset import PathDataset, prepare_probe_dataset
from models import MyGNN, LinearProbe


def extract_features_and_labels(train_config, gnn_model, data_path, layer_idx, device):
    """
    提取GNN在指定层的节点嵌入
    输入: 训练好的GNN，原始图数据路径
    输出: (N_total, hidden_dim)的特征矩阵X, (N_total, stotal)的标签矩阵Y
    """
    gnn_model.eval()
    gnn_model.to(device)
    
    dataset = PathDataset(data_path)
    loader = DataLoader(dataset, batch_size=train_config['batch_size'], shuffle=False)
    all_features = []
    all_labels = []
    
    print(f"正在提取第{layer_idx}层(0-index)后的特征...")
    
    with torch.no_grad():
        for batch in tqdm(loader):
            batch = batch.to(device)
            
            # 初始Embedding
            h = gnn_model.embedding_linear(batch.x)
            
            # 前向传播到指定层
            target_layers = layer_idx + 1  # 修复: 应该加1
            
            if gnn_model.share_weights:
                for _ in range(target_layers):
                    h = gnn_model.conv_layer(h, batch.edge_index)
            else:
                for i in range(target_layers):
                    h = gnn_model.gnn_layers[i](h, batch.edge_index)
            
            all_features.append(h.cpu())
            all_labels.append(batch.y.cpu())
    
    X = torch.cat(all_features, dim=0)
    Y = torch.cat(all_labels, dim=0)
    
    print(f"提取完成。特征维度: {X.shape}, 标签维度: {Y.shape}")
    return X, Y


def run_probe_training(gnn_model, config, train_config):
    """运行探针训练"""
    slist, train_path, val_path = prepare_probe_dataset(config)
    stotal = len(slist)
    layer_idx = config['data_generation']['layer_idx']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    exp_path = os.path.join(config['project_path'], 'probe', train_config['id'])
    os.makedirs(exp_path, exist_ok=True)
    
    # 提取特征
    data_root = os.path.join(config['project_path'], 'probe_data')
    train_path = os.path.join(data_root, 'train')
    val_path = os.path.join(data_root, 'val')
    
    print("提取训练集特征...")
    train_X, train_Y = extract_features_and_labels(train_config, gnn_model, train_path, layer_idx, device)
    print("提取验证集特征...")
    val_X, val_Y = extract_features_and_labels(train_config, gnn_model, val_path, layer_idx, device)
    
    # 创建DataLoader
    train_dataset = TensorDataset(train_X, train_Y)
    val_dataset = TensorDataset(val_X, val_Y)
    train_loader = TorchDataLoader(train_dataset, batch_size=train_config['batch_size'], shuffle=True)
    val_loader = TorchDataLoader(val_dataset, batch_size=train_config['batch_size'], shuffle=False)
    
    # 定义Linear Probe
    probe = nn.Linear(gnn_model.hidden_dim, stotal).to(device)
    
    # 训练设置
    optimizer = optim.Adam(probe.parameters(), lr=0.008)
    criterion = nn.BCEWithLogitsLoss()
    
    epochs = train_config['epochs']
    print(f"\n--- 开始训练Linear Probe (Layer {layer_idx}) ---")
    
    for epoch in range(epochs):
        probe.train()
        total_loss = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = probe(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.6f}")
    
    # 测试阶段
    print(f"\n[Step 3] 在验证集上进行最终测试...")
    probe.eval()
    
    val_loss = 0
    correct_bits = 0
    total_bits = 0
    exact_matches = 0
    total_samples = 0
    
    correct_per_s = torch.zeros(stotal, device=device)
    pos_total_per_s = torch.zeros(stotal, device=device)
    tp_per_s = torch.zeros(stotal, device=device)
    
    with torch.no_grad():
        for i, (batch_x, batch_y) in enumerate(val_loader):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            pred_logits = probe(batch_x)
            loss = criterion(pred_logits, batch_y)
            val_loss += loss.item()
            
            pred_binary = (torch.sigmoid(pred_logits) > 0.5).float()
            
            # Bit-wise Accuracy
            correct_bits += (pred_binary == batch_y).sum().item()
            total_bits += batch_y.numel()
            
            # Exact Match Accuracy
            matches = (pred_binary == batch_y).all(dim=1).sum().item()
            exact_matches += matches
            total_samples += batch_y.size(0)
            
            # Per-S统计
            correct_per_s += (pred_binary == batch_y).sum(dim=0)
            pos_total_per_s += (batch_y == 1).sum(dim=0)
            tp_per_s += ((pred_binary == 1) & (batch_y == 1)).sum(dim=0)
    
    # 汇总结果
    avg_val_loss = val_loss / len(val_loader)
    bit_acc = correct_bits / total_bits
    exact_match_acc = exact_matches / total_samples
    
    # 打印每个S的统计信息
    print("\n" + "="*60)
    print(f"[各颜色集合S的独立表现(Per-Subset Metrics)]")
    print(f"{'集合S':<15} | {'准确率(Acc)':<12} | {'召回率(Recall)':<14} | {'正样本数(Pos)'}")
    print("-" * 60)
    
    acc_per_s = (correct_per_s / total_samples).cpu().numpy()
    recall_per_s = (tp_per_s / (pos_total_per_s + 1e-8)).cpu().numpy()
    pos_counts = pos_total_per_s.cpu().numpy()
    
    for i in range(stotal):
        s_name = str(slist[i]) if 'slist' in dir() else f"Bit {i}"
        acc = acc_per_s[i]
        recall = recall_per_s[i]
        pos_n = int(pos_counts[i])
        recall_str = f"{recall:.4f}" if pos_n > 0 else "N/A (无正样本)"
        print(f"{s_name:<15} | {acc:.4f}       | {recall_str:<14} | {pos_n}")
    print("="*60)
    
    results = {
        "avg_val_loss": avg_val_loss,
        "bit_acc": bit_acc,
        "exact_match_acc": exact_match_acc
    }
    
    print("="*40)
    print(f"Final Test Results (Layer {layer_idx}):")
    print(f"Validation Loss:     {avg_val_loss:.6f}")
    print(f"Bit Accuracy:       {bit_acc*100:.2f}%")
    print(f"Exact Match Acc:    {exact_match_acc*100:.2f}%")
    print("="*40)
    
    torch.save(probe, os.path.join(exp_path, f'model_{train_config["id"]}.pth'))
    with open(os.path.join(exp_path, f"results_{train_config['id']}.json"), 'w') as f:
        json.dump(results, f, indent=4)
    
    return probe, slist
