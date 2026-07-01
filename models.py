"""
GNN模型定义模块
研究GNN解决k-path参数性问题
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch.nn import Linear, LayerNorm, ReLU, LeakyReLU


class CustomGNNLayer(MessagePassing):
    """
    自定义GNN层：支持Layer Normalization和Max聚合
    """
    def __init__(self, in_channels, out_channels, use_norm=True):
        super().__init__(aggr='max')
        self.lin_rel = Linear(in_channels, out_channels)
        self.lin_root = Linear(in_channels, out_channels)
        self.relu = LeakyReLU()
        self.use_norm = use_norm
        self.dropout = nn.Dropout(p=0.5)
        
        if self.use_norm:
            self.norm = LayerNorm(out_channels)

    def forward(self, x, edge_index):
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        return self.lin_rel(x_j)

    def update(self, aggr_out, x):
        # 将可能的 -inf 替换为 0
        if torch.isinf(aggr_out).any():
            mask = torch.isneginf(aggr_out)
            if mask.any():
                aggr_out = aggr_out.clone()
                aggr_out[mask] = 0.0 
        
        root_update = self.lin_root(x)
        out = torch.max(aggr_out, root_update) 

        if self.use_norm:
            return self.norm(out)
        else: 
            return out

# class CustomGNNLayer(MessagePassing):
#     """
#     修改后的 GNN 层：加入了 Layer Normalization
#     """
#     def __init__(self, in_channels, out_channels, use_norm=True):
#         super().__init__(aggr='sum')
#         dim = in_channels
#         self.lin_rel = Linear(in_channels, out_channels)
#         # self.lin_rel = nn.Parameter(torch.randn(in_channels))
#         # self.lin_rel = torch.eye(dim)[torch.randperm(dim)]  # 随机置换矩阵
#         # self.register_buffer('lin_rel', P)   
#         self.lin_root = Linear(in_channels, out_channels)
#         self.relu = ReLU()
#         self.use_norm = use_norm
#         # self.dropout = torch.nn.Dropout(p=0.5)
        
#         # 【新增】层归一化
#         if self.use_norm:
#             self.norm = LayerNorm(out_channels)

#     def forward(self, x, x0, edge_index):
#         return self.propagate(edge_index, x=x, x0=x0)

#     def message(self, x_j):
#         return self.lin_rel(x_j)
#         # return x_j @ self.lin_rel
#         # return x_j @ torch.diag(self.lin_rel)
#         # return x_j
#         # return x_j[:, self.lin_rel_perm_idx]

#     def update(self, aggr_out, x, x0):
#         # 将可能的 -inf 替换为 0
#         if torch.isinf(aggr_out).any():
#             mask = torch.isneginf(aggr_out)
#             if mask.any():
#                 aggr_out = aggr_out.clone()
#                 aggr_out[mask] = 0.0 
        
#         root_update = self.lin_root(x)
#         # root_update = x0
#         out = self.relu(aggr_out + root_update)
#         # out = torch.max(aggr_out, root_update) 
#         # out = torch.max(aggr_out, root_update) 
#         # out = torch.max(aggr_out, root_update) + x
#         # out = self.dropout(out)
#         # out = out + out_new

#         if self.use_norm:
#             return self.norm(out)
#         else: 
#             return out



# class CommutativeAddGNNLayer(MessagePassing):
#     """
#     交换哈希 GNN 层（加法版本）：
#     完全抛弃可学习的矩阵乘法，仅使用特征相加 + Max 聚合。
#     使得网络对路径的节点顺序绝对不敏感，严格同构于集合的并集。
#     """
#     def __init__(self, channels, use_norm=True):
#         # 必须使用 max 聚合，它是过滤 Walk 交叉感染的核心
#         super().__init__(aggr='max') 
#         self.use_norm = use_norm
#         self.dropout = torch.nn.Dropout(p=0.5)
        
#         # 【修改】删除了 lin_rel 和 lin_root！没有任何可学习参数
#         # 仅保留归一化层（可选，防止加法导致数值无限制膨胀）
#         if self.use_norm:
#             self.norm = LayerNorm(channels)

#     def forward(self, x, x0, edge_index):
#         # x: 当前层传入的路径特征 h^{(t-1)}
#         # x0: 最原始的节点颜色签名 v_c (One-hot 或随机高维正交向量)
#         # 将 x0 也传入 propagate，以便在 message 阶段调用 x0_i
#         return self.propagate(edge_index, x=x, x0=x0)

#     def message(self, x_j, x0_i):
#         # x_j: 邻居 u 传过来的路径累积特征 h_u^{(t-1)}
#         # x0_i: 中心节点 v 自身的初始颜色签名 v_{c_v}
        
#         # 【核心理论落地】：加法状态转移
#         # 邻居的路径加上我自己的颜色，生成新的路径候选特征
#         return x_j + x0_i

#     def update(self, aggr_out, x0):
#         # aggr_out 此时已经是：max_{u in N(v)} ( h_u^{(t-1)} + v_{c_v} )
        
#         # 将孤立点产生的 -inf 替换为 0
#         if torch.isinf(aggr_out).any():
#             mask = torch.isneginf(aggr_out)
#             if mask.any():
#                 aggr_out = aggr_out.clone()
#                 aggr_out[mask] = 0.0 
        
#         # 结合自身初始状态：这一步保证了长度为 1 的路径（只包含自己）不会丢失
#         # 并且能兜底处理没有收到有效邻居消息的情况
#         out = torch.max(aggr_out, x0)
        
#         # (可选) 在高维稀疏特征中，Dropout 可以强制 Readout MLP 不依赖单一维度
#         # out = self.dropout(out)
        
#         if self.use_norm:
#             return self.norm(out)
#         else: 
#             return out

class HadamardMaxGNNLayer(MessagePassing):
    """
    基于哈达玛积(Hadamard Product)与Max聚合的GNN层
    公式: x_v^{(i)} = W ( x_v^{(i-1)} * max_{u \in N(v)} x_u^{(i-1)} )
    """
    def __init__(self, in_channels, out_channels, use_norm=True):
        # 使用 max 聚合
        super().__init__(aggr='max')
        
        # 对应公式中的外部权重矩阵 W
        self.lin = Linear(in_channels, out_channels)
        
        self.relu = LeakyReLU()
        self.use_norm = use_norm
        self.dropout = nn.Dropout(p=0.5)
        
        if self.use_norm:
            self.norm = LayerNorm(out_channels)

    def forward(self, x, edge_index):
        # x: [num_nodes, in_channels]
        # edge_index: [2, num_edges]
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        # 对应公式中的 x_u^{(i-1)}，在 max 之前不做任何线性变换
        return x_j

    def update(self, aggr_out, x):
        # aggr_out 对应公式中的 max_{u \in N(v)} x_u^{(i-1)}
        # x 对应公式中的 x_v^{(i-1)}
        
        # 1. 处理孤立节点（PyG 中 max 聚合对没有邻居的节点会返回 -inf）
        if torch.isinf(aggr_out).any():
            mask = torch.isneginf(aggr_out)
            if mask.any():
                aggr_out = aggr_out.clone()
                aggr_out[mask] = 0.0  # 将 -inf 替换为 0
        
        # 2. 哈达玛积 (Hadamard Product) 门控逻辑
        # 对应: x_v^{(i-1)} \circ max(...)
        gated_feat = x * aggr_out
        
        # 3. 线性变换 W
        # 对应: W (...)
        out = self.lin(gated_feat)
        
        # 4. 可选的归一化与激活 (按需使用)
        if self.use_norm:
            out = self.norm(out)
            
        return out

# class MyGNN(nn.Module):
#     """
#     主GNN模型：支持LayerNorm, JK连接, MLP读出头
#     """
#     def __init__(self, k, d, hidden_dim, share_weights=True, use_jk=False, use_mlp=True, use_norm=True):
#         super().__init__()

#         self.k = k
#         self.share_weights = share_weights
#         self.use_jk = use_jk
#         self.input_dim = d
#         self.hidden_dim = hidden_dim
#         self.use_norm = use_norm

#         self.embedding_linear = Linear(self.input_dim, self.hidden_dim, bias=False)
        
#         if self.share_weights:
#             self.conv_layer = CustomGNNLayer(self.hidden_dim, self.hidden_dim, use_norm=self.use_norm)
#             # self.conv_layer = HadamardMaxGNNLayer(self.hidden_dim, self.hidden_dim, use_norm=self.use_norm)
#         # else:
#         #     self.gnn_layers = nn.ModuleList([
#         #         CustomGNNLayer(self.hidden_dim, self.hidden_dim, use_norm=self.use_norm) 
#         #         for _ in range(self.k)  # 修复: 应该用k而不是k-1
#         #     ])

#         # 计算最终分类头的输入维度
#         final_input_dim = self.hidden_dim * self.k if self.use_jk else self.hidden_dim
        
#         if use_mlp:
#            # 针对 k=6 的高维稀疏特征解码
#             mlp_hidden_1 = 1024  # 第一层压缩维度（建议 512 ~ 1024）
#             mlp_hidden_2 = 256   # 第二层逻辑提取（建议 128 ~ 256）

#             self.readout = nn.Sequential(
#                 # 第一级：高维特征压缩与初步过滤
#                 # 如果你的 final_input_dim 特别大（>10万），这层的参数量还是很大
#                 nn.Linear(final_input_dim, mlp_hidden_1),
#                 nn.BatchNorm1d(mlp_hidden_1), 
#                 nn.ReLU(),
#                 nn.Dropout(0.5), # 【关键】不要用0.3，面对随机冻结特征，必须0.5强迫其寻找普遍规律

#                 # 第二级：非线性逻辑提取（寻找 k-Path 的组合特征）
#                 nn.Linear(mlp_hidden_1, mlp_hidden_2),
#                 nn.BatchNorm1d(mlp_hidden_2),
#                 nn.ReLU(),
#                 nn.Dropout(0.5), # 再次防过拟合

#                 # 输出层
#                 nn.Linear(mlp_hidden_2, 1)
#             )
#         else:
#             self.readout = Linear(final_input_dim, 1, bias=False)
    # def forward(self, x, edge_index):
    #     # 1. 计算初始特征 x^0
    #     h0 = self.embedding_linear(x)
        
    #     # 修复上次提到的 JK 拼接 Bug：把第 0 跳特征先放进列表
    #     xs = [h0] 
        
    #     # 初始化循环变量 h，此时 h 也就是 x^(i-1)
    #     h = h0 

    #     if self.share_weights:
    #         for _ in range(self.k-1):
    #             # 【修改 3】调用时同时传入 h 和 h0
    #             h = self.conv_layer(h, h0, edge_index) 
    #             xs.append(h)
    #     else:
    #         for gnn_layer in self.gnn_layers:
    #             # 【修改 3】调用时同时传入 h 和 h0
    #             h = gnn_layer(h, h0, edge_index) 
    #             xs.append(h)

    #     # JK 连接逻辑
    #     if self.use_jk:
    #         h_final = torch.cat(xs, dim=-1)
    #     else:
    #         h_final = h

    #     # 读出头 (MLP)
    #     out = self.readout(h_final)
        
    #     return out.squeeze(-1)
    # def forward(self, x, edge_index):
    #     h = self.embedding_linear(x)
    #     xs = [] 

    #     if self.share_weights:
    #         for _ in range(self.k):
    #             h = self.conv_layer(h, edge_index)
    #             xs.append(h)
    #     else:
    #         for gnn_layer in self.gnn_layers:
    #             h = gnn_layer(h, edge_index)
    #             xs.append(h)

    #     if self.use_jk:
    #         h_final = torch.cat(xs, dim=-1)
    #     else:
    #         h_final = h

    #     out = self.readout(h_final)
    #     return out.squeeze(-1)


import torch
import torch.nn as nn
from torch.nn import Linear
from torch_geometric.nn import MessagePassing

class TheoryAlignedLayer(MessagePassing):
    """
    符合理论手稿的 GNN 层：
    公式: x_v^{(i)} = W^{(i)} ( x_v^{(i-1)} || \max_{u \in N(v)} x_u^{(i-1)} )
    (注：|| 表示 Concatenation 拼接)
    """
    def __init__(self, d):
        # 严格使用 max 聚合
        super().__init__(aggr='max')
        
        # 对应理论中的 W^{(i)} \in R^{d \times 2d}
        self.lin = Linear(2 * d, d, bias=False)
        
        # 理论要求：W 必须是独立同分布的高斯随机矩阵，且冻结！
        nn.init.normal_(self.lin.weight, mean=0.0, std=(1.0 / d)**0.5)
        self.lin.weight.requires_grad = False

    def forward(self, x, edge_index):
        # x: [num_nodes, d]
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        # 邻居特征直接传递，不在这里做线性映射
        return x_j

    def update(self, aggr_out, x):
        # aggr_out 对应 \max_{u \in N(v)} x_u^{(i-1)}
        # x 对应 x_v^{(i-1)}
        
        # 1. 修复孤立节点产生的 -inf 问题
        if torch.isinf(aggr_out).any():
            mask = torch.isneginf(aggr_out)
            if mask.any():
                aggr_out = aggr_out.clone()
                aggr_out[mask] = 0.0 
        
        # 2. 拼接自身特征和邻居最大特征 (dim=1)
        # 对应: x_v^{(i-1)} || \max_{u} x_u^{(i-1)}
        concat_feat = torch.cat([x, aggr_out], dim=1)  # shape: [num_nodes, 2d]
        
        # 3. 乘以随机矩阵 W
        # 对应: W ( x_v || \max x_u )
        out = self.lin(concat_feat)  # shape: [num_nodes, d]
        
        return out


class RandomReLUFeatureLayer(nn.Module):
    """
    理论手稿中的最后一层：Random ReLU Feature Layer
    公式: z_v = ReLU( W^{(k)} h_v^{(k)} + b^{(k)} )
    其中 h_v^{(k)} = x_v^{(k-1)} || \max_{u} x_u^{(k-1)}
    """
    def __init__(self, in_dim, q):
        super().__init__()
        # W \in R^{q \times 2d}, b \in R^q
        self.lin = Linear(in_dim, q, bias=True)
        
        # 理论要求：W 和 b 服从标准高斯分布，且绝对冻结！
        nn.init.normal_(self.lin.weight, mean=0.0, std=1.0)
        nn.init.normal_(self.lin.bias, mean=0.0, std=1.0)
        self.lin.weight.requires_grad = False
        self.lin.bias.requires_grad = False
        
        self.relu = nn.ReLU()

    def forward(self, x):
        # x 的输入应当已经是拼接后的特征 (2d 维)
        return self.relu(self.lin(x))


class MaxAggregator(MessagePassing):
    """
    纯 Max 聚合器：只做 max_{u∈N(v)} x_u，不做任何线性变换。
    用于计算论文中的深度-k 预激活特征: h_v^{(k)} = x_v^{(k-1)} || max_{u∈N(v)} x_u^{(k-1)}
    """
    def __init__(self):
        super().__init__(aggr='max')

    def forward(self, x, edge_index):
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        return x_j

    def update(self, aggr_out):
        if torch.isinf(aggr_out).any():
            mask = torch.isneginf(aggr_out)
            if mask.any():
                aggr_out = aggr_out.clone()
                aggr_out[mask] = 0.0
        return aggr_out


class MyGNN(nn.Module):
    """
    主模型：对齐论文 Max-GNN 架构
    x_v^{(0)} = E_emb e_{c(v)}
    x_v^{(r)} = W^{(r)} (x_v^{(r-1)} || max_{u∈N(v)} x_u^{(r-1)}),  r=1,...,k-1
    h_v^{(k)} = x_v^{(k-1)} || max_{u∈N(v)} x_u^{(k-1)}
    z_v = ReLU(W^{(k)} h_v^{(k)} + b^{(k)})
    y_v = ⟨β, z_v⟩

    只有 β (readout) 参与训练，其余权重随机初始化后冻结。
    """
    def __init__(self, k, d, hidden_dim, q=2048, share_weights=True, use_jk=False, use_mlp=True, use_norm=True):
        super().__init__()
        num_colors = k
        self.k = k
        self.d = hidden_dim
        self.q = q

        dim = hidden_dim

        # 1. 颜色 Embedding: E_emb ∈ R^{k × d}
        # 独立高斯随机 N(0, 1/d)，冻结
        self.embedding = nn.Embedding(num_colors, dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=(1.0 / dim)**0.5)
        self.embedding.weight.requires_grad = False

        # 2. Max-GNN 层: W^{(r)} ∈ R^{d × 2d}，独立高斯随机 N(0, 1/d)，冻结
        self.gnn_layers = nn.ModuleList([
            TheoryAlignedLayer(dim) for _ in range(self.k - 1)
        ])

        # 3. 纯 Max 聚合器（无 W 变换），用于计算 h_v^{(k)}
        self.final_aggregator = MaxAggregator()

        # 4. Random ReLU Feature 层: W^{(k)} ∈ R^{q × 2d}, b^{(k)} ∈ R^q
        # 标准高斯 N(0, 1)，冻结
        self.rrf_layer = RandomReLUFeatureLayer(in_dim=2 * dim, q=q)

        # 5. 线性读出头: 唯一参与训练的参数
        self.readout = Linear(q, 1, bias=True)
        # Kaiming init 假设输入方差≈1，但 z_v 的 E[z²] ≈ 2^(k-1)
        # 缩放权重使初始输出方差≈1，防止大k/q时 loss 爆炸
        self.readout.weight.data.mul_(2 ** (-(self.k - 1) / 2))
        self.readout.bias.data.zero_()

    def forward(self, x, edge_index):
        # x: [num_nodes, k] one-hot 颜色矩阵（来自 dataset）
        # 对应论文 x_v^{(0)} = E_emb e_{c(v)}
        x = x @ self.embedding.weight  # [num_nodes, k] @ [k, d] = [num_nodes, d]

        # Max-GNN layers (r = 1 to k-1)
        for gnn in self.gnn_layers:
            x = gnn(x, edge_index)

        # 深度-k 预激活: h_v^{(k)} = x_v^{(k-1)} || max_{u∈N(v)} x_u^{(k-1)}
        aggr_out = self.final_aggregator(x, edge_index)
        h_v = torch.cat([x, aggr_out], dim=1)  # [num_nodes, 2d]

        # Random ReLU Features: z_v = ReLU(W^{(k)} h_v^{(k)} + b^{(k)})
        z_v = self.rrf_layer(h_v)  # [num_nodes, q]

        # Linear Readout: y_v = ⟨β, z_v⟩
        out = self.readout(z_v)  # [num_nodes, 1]

        return out.squeeze(-1)

class LinearProbe(nn.Module):
    """线性探针：用于探测GNN各层学到的表示"""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.lin = nn.Linear(input_dim, output_dim)
        
    def forward(self, x):
        return self.lin(x)
