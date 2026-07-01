"""
训练模块：用于GNN模型的训练和测试
"""
import os
import copy
import json
import torch
import time
import shutil
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from sklearn.metrics import accuracy_score, mean_squared_error, precision_score, recall_score, confusion_matrix

from dataset import PathDataset
from models import MyGNN


def train_one_model(config, train_config, model):
    """
    训练单个模型
    支持冻结GNN层参数的对比实验
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = train_config['id']
    print(f"\n--- 开始训练: {model_name} ---")

    # 冻结模式下重新初始化GNN层
    # if train_config.get('frozen_gnn', True):
    #     print("模式: 冻结GNN层。正在使用正交初始化重新初始化GNN层...")
    #     nn.init.orthogonal_(model.embedding_linear.weight, gain=1.0)
        
    #     if hasattr(model, 'gnn_layers'):  # Independent模式
    #         for layer in model.gnn_layers:
    #             nn.init.orthogonal_(layer.lin_rel.weight.data)
    #             nn.init.orthogonal_(layer.lin_root.weight.data)
    #     elif hasattr(model, 'conv_layer'):  # Shared模式
    #         # nn.init.orthogonal_(model.conv_layer.lin.weight.data)
    #         nn.init.orthogonal_(model.conv_layer.lin_rel.weight.data)
    #         nn.init.orthogonal_(model.conv_layer.lin_root.weight.data)

    model.to(device)
    initial_model = copy.deepcopy(model)

    # 冻结参数
    # if train_config.get('frozen_gnn', True):
    #     # for param1 in model.embedding_linear.parameters():
    #     #     param1.requires_grad = False
    #     if hasattr(model, 'gnn_layers'):
    #         for layer in model.gnn_layers:
    #             for param in layer.parameters():
    #                 param.requires_grad = False
    #     elif hasattr(model, 'conv_layer'):
    #         for param in model.conv_layer.parameters():
    #             param.requires_grad = False

    # 数据加载
    train_dataset = PathDataset(root=os.path.join(config['project_path'], 'data', 'train'))
    train_loader = DataLoader(
        train_dataset, batch_size=train_config['batch_size'], 
        shuffle=True, pin_memory=True, num_workers=8, persistent_workers=True
    )

    val_dataset = PathDataset(root=os.path.join(config['project_path'], 'data', 'val'))
    val_loader = DataLoader(
        val_dataset, batch_size=train_config['batch_size'] * 2, 
        shuffle=False, num_workers=4
    )
    print(f"已加载验证集用于早停监控，共 {len(val_dataset)} 样本。")

    # 优化器设置
    # 使用 SGD (momentum) 而非 Adam: 论文要求"ordinary linear regression"，
    # Adam 的 per-parameter adaptive LR 对大 q 会导致参数方向剧变、loss 爆炸
    # 学习率随 q 自动缩放: lr ∝ 1/√q，使不同 q 下的训练动力学一致
    q_val = train_config.get('q', 2048)
    lr = train_config['learning_rate'] * (4096 / q_val) ** 0.5
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    print(f"  q={q_val}, base_lr={train_config['learning_rate']}, scaled_lr={lr:.6f}")
    criterion = nn.MSELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=80
    )
    
    loss_history = []
    lr_history = []
    
    # 早停设置
    best_val_acc = 0.0
    best_model_weights = None
    patience = 200
    counter = 0

    for epoch in range(train_config['epochs']):
        model.train()
        total_loss = 0
        total_nodes = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch.x, batch.edge_index)
            loss = criterion(output, batch.y.float().view_as(output))
            loss.backward()
            # nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * batch.x.size(0)
            total_nodes += batch.x.size(0)
            
        avg_loss = total_loss / total_nodes
        loss_history.append(avg_loss)
        current_lr = optimizer.param_groups[0]['lr']
        lr_history.append(current_lr)
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1} | Loss: {avg_loss:.6f} | LR: {current_lr:.6f}")

        # 验证
        model.eval()
        val_preds = []
        val_labels = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                output = model(batch.x, batch.edge_index).reshape(-1)
                val_preds.extend(output.cpu().tolist())
                val_labels.extend(batch.y.cpu().tolist())
        
        # 计算准确率
        binary_preds = [1 if p > 0.5 else 0 for p in val_preds]
        binary_labels = [1 if l > 0 else 0 for l in val_labels]
        current_val_acc = accuracy_score(binary_labels, binary_preds)
        scheduler.step(current_val_acc)

        # 早停逻辑
        if current_val_acc > best_val_acc:
            best_val_acc = current_val_acc
            best_model_weights = copy.deepcopy(model.state_dict())
            counter = 0
            print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f} | Val Acc: {current_val_acc:.4f} (New Best!)")
        else:
            counter += 1
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f} | Val Acc: {current_val_acc:.4f} | Patience: {counter}/{patience}")

        if counter >= patience or current_val_acc > 0.99:
            print(f"\n早停触发！在 Epoch {epoch+1} 停止训练。")
            print(f"最佳验证集准确率: {best_val_acc:.4f}")
            break

    # 恢复最佳模型
    if best_model_weights is not None:
        print("正在加载验证集表现最好的模型参数...")
        model.load_state_dict(best_model_weights)
    
    print(f"--- {model_name} 训练完成 ---")
    return model, initial_model, loss_history, lr_history


def run_training_phase(config, training_config):
    """执行一个实验的完整训练阶段"""
    root_path = os.path.join(config['project_path'], 'model', training_config['id'])
    checkpoint_path = os.path.join(root_path, 'model.pth')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 尝试加载已保存的检查点
    if os.path.exists(root_path):
        try:
            all_models_data = torch.load(checkpoint_path, map_location=device, weights_only=False)
            required_keys = ['trained', 'initial', 'loss_history']
            if all(key in all_models_data for key in required_keys):
                print("✅ 检查点加载成功且数据完整，跳过训练。")
                return all_models_data
        except Exception as e:
            print(f"⚠️ 警告: 加载检查点时发生错误: {e}。将重新进行训练。")

    os.makedirs(root_path, exist_ok=True)
    try:
        shutil.copy('models.py', os.path.join(root_path, 'models_backup.py'))
        shutil.copy('run_experiment.py', os.path.join(root_path, 'run_experiment_backup.py'))
        print(f"💾 已备份核心模型和运行脚本代码至: {root_path}")
    except Exception as e:
        print(f"⚠️ 备份代码文件失败: {e}")

    print(f"\n--- [阶段] 开始训练: {training_config['id']} ---")

    all_models_data = {}
    k = config['model']['k']
    h = int(k * (2 ** k) * training_config['hidden_dim_ratio'])
    nocolor = config['data_generation']['nocolor']
    input_dim = config['data_generation']['input_dim'] if nocolor else k
    model = MyGNN(
        k=k, d=input_dim, hidden_dim=h,
        q=training_config.get('q', 2048),
        share_weights=training_config['shared'],
        use_jk=training_config['jk'],
        use_mlp=training_config['mlp'],
        use_norm=training_config['norm']
    )

    start_time = time.time()
    trained_model, initial_model, loss_history, lr_history = train_one_model(config, training_config, model)
    end_time = time.time()
    training_duration_sec = end_time - start_time

    minutes, seconds = divmod(int(training_duration_sec), 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        duration_str = f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        duration_str = f"{minutes}m {seconds}s"
    else:
        duration_str = f"{seconds}s"
    print(f"⏱️ 训练完成！总耗时: {duration_str}")

    all_models_data = {
        "trained": trained_model,
        "initial": initial_model,
        "loss_history": loss_history,
        "lr_history": lr_history
    }

    # 保存检查点
    torch.save(all_models_data, checkpoint_path, _use_new_zipfile_serialization=False)
    configs = {
        "basic": config,
        "training": training_config,
        "metadata": {
            "training_duration_sec": training_duration_sec,
            "training_duration_str": duration_str
        }
    }
    with open(os.path.join(root_path, 'config.json'), 'w') as f:
        json.dump(configs, f, indent=4)
    print(f"✅ 训练检查点已保存到: {checkpoint_path}")

    return all_models_data


def test_one_model(config, training_config, model, model_name):
    """对模型进行测试，返回性能指标"""
    print(f"\n--- 开始测试: {model_name} ---")

    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    val_dataset = PathDataset(root=os.path.join(config['project_path'], 'data', 'val'))
    val_loader = DataLoader(val_dataset, batch_size=training_config['batch_size'])
    print(f"  已加载 {len(val_dataset)} 个验证样本。")

    all_predictions, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            output = model(batch.x, batch.edge_index).reshape(-1)
            all_predictions.extend(output.cpu().tolist())
            all_labels.extend(batch.y.cpu().tolist())

    # 计算指标
    mse = mean_squared_error(all_labels, all_predictions)
    threshold = 0.5
    binary_predictions = [1 if p > threshold else 0 for p in all_predictions]
    binary_labels = [1 if l > 0 else 0 for l in all_labels]
    
    accuracy = accuracy_score(binary_labels, binary_predictions)
    precision = precision_score(binary_labels, binary_predictions, zero_division=0)
    recall = recall_score(binary_labels, binary_predictions, zero_division=0)

    # 混淆矩阵分析
    tn, fp, fn, tp = confusion_matrix(binary_labels, binary_predictions, labels=[0, 1]).ravel()
    total_positive = tp + fn
    total_negative = tn + fp
    pos_accuracy = (tp / total_positive) if total_positive > 0 else 0.0
    neg_accuracy = (tn / total_negative) if total_negative > 0 else 0.0

    print(f"\n  均方误差 (MSE): {mse:.6f}")
    print(f"\n  使用阈值 {threshold} 进行分类评估:")
    print(f"    - 整体准确率 (Accuracy): {accuracy:.4f}")
    print(f"    - 精确率 (Precision): {precision:.4f}")
    
    print(f"\n  【深入分析: 样本分布与正确率】")
    print(f"    - 总样本分布: {total_positive} 个正样本，{total_negative} 个负样本")
    print(f"    - 正样本正确率: {pos_accuracy:.4f}  (成功预测 {tp} / 总共 {total_positive})")
    print(f"    - 负样本正确率: {neg_accuracy:.4f}  (成功预测 {tn} / 总共 {total_negative})")

    return {
        "mse": mse,
        "accuracy_at_0.5": accuracy,
        "precision_at_0.5": precision,
        "recall_at_0.5": recall,
        "positive_accuracy": pos_accuracy,
        "negative_accuracy": neg_accuracy
    }


def run_testing_phase(config, training_config, training_results):
    """执行一个实验的完整测试阶段"""
    exp_name = training_config['id']
    print(f"\n--- [阶段] 开始测试: {exp_name} ---")
    
    test_results = {}
    trained_model = training_results['trained']
    results_trained = test_one_model(config, training_config, trained_model, f"{exp_name}(Trained)")
    
    initial_model = training_results['initial']
    results_initial = test_one_model(config, training_config, initial_model, f"{exp_name}(Initial)")

    test_results = {
        "trained": results_trained,
        "initial": results_initial, 
        "loss": training_results['loss_history'], 
        "lr": training_results['lr_history']
    }

    results_path = os.path.join(config['project_path'], 'model', training_config['id'], f'test_results_{exp_name}.json')
    with open(results_path, 'w') as f:
        json.dump(test_results, f, indent=4)
    print(f"✅ 测试结果已保存到: {results_path}")

    return test_results
