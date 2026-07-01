"""
数据集生成模块：用于生成训练和验证用的图数据
"""
import os
import random
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.utils import to_undirected
from tqdm import tqdm

from dp_algorithm import selfdp, selfdp3


def generate_graph_data(k, n_nodes_min, n_nodes_max, num_edges_min, num_edges_max, 
                       embed_rate=0.0, nocolor=False, input_dim=-1):
    """
    根据范围生成一个随机图、颜色，并使用selfdp计算标签
    返回: PyG的Data对象, 包含k路径的节点数量
    """
    embed = False
    if embed_rate >= 0.01:
        if random.randint(1, 100) < embed_rate * 100:
            embed = True
    
    n_nodes = random.randint(n_nodes_min, n_nodes_max)
    num_edges = random.randint(int(1 * n_nodes), int(2 * n_nodes))
    edge_list = []
    if n_nodes > 1:
        for _ in range(num_edges):
            u, v = random.sample(range(n_nodes), 2)
            edge_list.append([u, v])
    
    edge_list = [list(t) for t in set(tuple(i) for i in edge_list)]

    colors = []
    dp_labels = []
    num = 0
    
    while True:
        colors = [random.randint(0, k - 1) for _ in range(n_nodes)]
        dp_labels, num = selfdp(colors, n_nodes, k, edge_list)
        if not embed:
            break
        if num > 2:
            continue
        represent = [-1 for i in range(k)]
        for i in range(n_nodes):
            represent[colors[i]] = i
        if -1 in represent:
            continue
        for i in range(k - 1):
            edge_list.append([represent[i], represent[i + 1]])
        dp_labels, num = selfdp(colors, n_nodes, k, edge_list)
        break

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    if edge_index.numel() > 0:
        edge_index = to_undirected(edge_index)

    if nocolor:
        for _ in range(n_nodes * 10):
            colors = [random.randint(0, k - 1) for _ in range(n_nodes)]
            tmp, _ = selfdp(colors, n_nodes, k, edge_list)
            for i in range(n_nodes):
                dp_labels[i] = max(dp_labels[i], tmp[i])
        num = sum(1 for i in range(n_nodes) if dp_labels[i] > 0)
        x = torch.zeros(n_nodes, input_dim)
        torch.nn.init.orthogonal_(x)
        y = torch.tensor(dp_labels, dtype=torch.float)
        return Data(x=x, edge_index=edge_index, y=y), num
    else:
        y = torch.tensor(dp_labels, dtype=torch.float)
        x = torch.zeros(n_nodes, k)
        for i, c in enumerate(colors):
            x[i, c] = 1.0
        noise_dim = input_dim - k
        if noise_dim > 0:
            x_noise = torch.randn(n_nodes, noise_dim) * 0.01
            x = torch.cat([x, x_noise], dim=1)
        return Data(x=x, edge_index=edge_index, y=y), num


class PathDataset(Dataset):
    def __init__(self, root):
        # 1. 初始化父类，这会自动设置好 self.processed_dir
        super(PathDataset, self).__init__(root)
        
        # 2. 获取所有文件路径
        # 注意：这里假设你的 processed_dir 里确实有这些文件
        self.file_paths = [os.path.join(self.processed_dir, f) 
                           for f in os.listdir(self.processed_dir) 
                           if f.startswith('graph_')]
        
        # 3. 【关键修改】在初始化时，把所有文件一次性读进内存列表
        print(f"正在预加载 {len(self.file_paths)} 个图数据到内存 (RAM)...")
        self.cached_data = []
        for path in self.file_paths:
            # 读取文件并存入列表
            data = torch.load(path, weights_only=False)
            self.cached_data.append(data)
        print("所有数据预加载完成！")

    @property
    def raw_file_names(self): 
        return []

    @property
    def processed_file_names(self): 
        # 为了符合 PyG 规范，列出目录下的文件
        if os.path.exists(self.processed_dir):
            return [f for f in os.listdir(self.processed_dir) if f.startswith('graph_')]
        return []

    def len(self):
        # 返回列表长度
        return len(self.cached_data)

    def get(self, idx):
        # 【关键修改】直接从内存列表返回，不再进行 io 操作 (torch.load)
        # 速度提升 100 倍的关键在这里
        return self.cached_data[idx]


def prepare_dataset(config):
    """准备数据集：生成训练和验证图数据"""
    data_config = config['data_generation']
    data_root = os.path.join(config['project_path'], 'data')
    train_path = os.path.join(data_root, 'train', 'processed')
    val_path = os.path.join(data_root, 'val', 'processed')
    data_gen_params = config['data_generation']
    
    if os.path.exists(train_path) and os.path.exists(val_path):
        print(f"数据集已存在于 '{data_root}'，跳过生成。")
        return

    print("未找到数据集，开始生成...")
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(val_path, exist_ok=True)

    print(f"正在生成 {data_config['num_train_graphs']} 个训练图...")
    postive_graph_num = 0
    postive_node_num = 0
    
    for i in tqdm(range(data_config['num_train_graphs'])):
        data, num = generate_graph_data(
            k=data_gen_params['k'],
            n_nodes_min=data_gen_params['n_nodes_min'],
            n_nodes_max=data_gen_params['n_nodes_max'],
            num_edges_min=data_gen_params['num_edges_min'],
            num_edges_max=data_gen_params['num_edges_max'],
            embed_rate=data_gen_params.get('embed_rate', 0.0),
            nocolor=data_gen_params.get('nocolor', False),
            input_dim=data_gen_params.get('input_dim', -1),
        )
        if num > 0:
            postive_graph_num += 1
            postive_node_num += num
        torch.save(data, os.path.join(train_path, f'graph_{i}.pt'))

    print(f"正在生成 {data_config['num_val_graphs']} 个验证图...")
    for i in tqdm(range(data_config['num_val_graphs'])):
        data, num = generate_graph_data(
            k=data_gen_params['k'],
            n_nodes_min=data_gen_params['n_nodes_min'],
            n_nodes_max=data_gen_params['n_nodes_max'],
            num_edges_min=data_gen_params['num_edges_min'],
            num_edges_max=data_gen_params['num_edges_max'],
            embed_rate=data_gen_params.get('embed_rate', 0.0),
            nocolor=data_gen_params.get('nocolor', False),
            input_dim=data_gen_params.get('input_dim', -1),
        )
        if num > 0:
            postive_graph_num += 1
            postive_node_num += num
        torch.save(data, os.path.join(val_path, f'graph_{i}.pt'))
    
    print("数据集生成完成")
    print(f"阳性率: {postive_graph_num / (data_config['num_train_graphs'] + data_config['num_val_graphs'])}")
    print(f"平均colorfulnodenum: {postive_node_num / (data_config['num_train_graphs'] + data_config['num_val_graphs'])}")


def generate_probe_data(k, n_nodes_min, n_nodes_max, num_edges_min, num_edges_max, 
                       slist, layer_idx, embed_rate=0.0):
    """生成探针实验用的图数据"""
    embed = False
    if embed_rate >= 0.01:
        if random.randint(1, 100) < embed_rate * 100:
            embed = True
    
    n_nodes = random.randint(n_nodes_min, n_nodes_max)
    num_edges = random.randint(int(1.5 * n_nodes), 3 * n_nodes)
    stotal = len(slist)
    
    edge_list = []
    if n_nodes > 1:
        for _ in range(num_edges):
            u, v = random.sample(range(n_nodes), 2)
            edge_list.append([u, v])
    edge_list = [list(t) for t in set(tuple(i) for i in edge_list)]

    colors = []
    dp_labels = []
    num = 0
    
    while True:
        colors = [random.randint(0, k - 1) for _ in range(n_nodes)]
        dp_labels, num = selfdp3(colors, n_nodes, k, edge_list, stotal, layer_idx, slist)
        if not embed:
            break
        if num > 2:
            continue
        represent = [-1 for i in range(k)]
        for i in range(n_nodes):
            represent[colors[i]] = i
        if -1 in represent:
            continue
        for i in range(k - 1):
            edge_list.append([represent[i], represent[i + 1]])
        dp_labels, num = selfdp3(colors, n_nodes, k, edge_list, stotal, layer_idx, slist)
        break

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    if edge_index.numel() > 0:
        edge_index = to_undirected(edge_index)

    x = torch.zeros(n_nodes, k)
    for i, c in enumerate(colors):
        x[i, c] = 1.0

    y = torch.tensor(dp_labels, dtype=torch.float)
    return Data(x=x, edge_index=edge_index, y=y), num, n_nodes


def prepare_probe_dataset(config):
    """准备探针实验数据集"""
    data_config = config['data_generation']
    data_root = os.path.join(config['project_path'], 'probe_data')
    train_path = os.path.join(data_root, 'train', 'processed')
    val_path = os.path.join(data_root, 'val', 'processed')
    slist_path = os.path.join(data_root, 'slist.pt')
    data_gen_params = config['data_generation']
    
    k = data_config['k']
    stotal = data_gen_params['stotal']
    layer_idx = data_gen_params['layer_idx']
    cus_list = data_gen_params.get('slist', [])
    
    if os.path.exists(train_path) and os.path.exists(val_path):
        print(f"数据集已存在于 '{data_root}'，跳过生成。")
        slist = torch.load(slist_path)
        return slist, train_path, val_path

    print("未找到数据集，开始生成...")
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(val_path, exist_ok=True)
    
    slist = cus_list if len(cus_list) == stotal else list(range(stotal))
    torch.save(slist, slist_path)
    print(f"slist: {slist}")
    
    print(f"正在生成 {data_config['num_train_graphs']} 个训练图...")
    postive_s_num = 0
    node_num = 0
    
    for i in tqdm(range(data_config['num_train_graphs'])):
        data, num, n_nodes = generate_probe_data(
            k=data_gen_params['k'],
            n_nodes_min=data_gen_params['n_nodes_min'],
            n_nodes_max=data_gen_params['n_nodes_max'],
            num_edges_min=data_gen_params['num_edges_min'],
            num_edges_max=data_gen_params['num_edges_max'],
            slist=slist,
            layer_idx=layer_idx,
            embed_rate=data_gen_params.get('embed_rate', 0.0)
        )
        postive_s_num += num
        node_num += n_nodes
        torch.save(data, os.path.join(train_path, f'graph_{i}.pt'))

    print(f"正在生成 {data_config['num_val_graphs']} 个验证图...")
    for i in tqdm(range(data_config['num_val_graphs'])):
        data, num, n_nodes = generate_probe_data(
            k=data_gen_params['k'],
            n_nodes_min=data_gen_params['n_nodes_min'],
            n_nodes_max=data_gen_params['n_nodes_max'],
            num_edges_min=data_gen_params['num_edges_min'],
            num_edges_max=data_gen_params['num_edges_max'],
            slist=slist,
            layer_idx=layer_idx,
            embed_rate=data_gen_params.get('embed_rate', 0.0)
        )
        postive_s_num += num
        node_num += n_nodes
        torch.save(data, os.path.join(val_path, f'graph_{i}.pt'))
    
    print("数据集生成完成")
    print(f"平均每个点的阳性s数量: {postive_s_num / node_num}")
    return slist, train_path, val_path
