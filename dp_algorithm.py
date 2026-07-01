"""
DP算法模块：用于计算彩色k-路径的Ground Truth标签
"""
import numpy as np
import torch


def diff(old, new, k):
    """计算两个颜色掩码的差异位数"""
    cnt = 0
    d = -1
    for i in range(k):
        if (old & 1) != (new & 1):
            if (new & 1) == 0:
                return -1
            else:
                cnt += 1
                d = i
                if cnt > 1:
                    return -1
        old >>= 1
        new >>= 1
    return d


def selfdp(color, n, k, e):
    """
    使用位运算动态规划(Bitmask DP)计算彩色k-路径
    返回: (节点标签列表, 包含k路径的节点数量)
    """
    if n == 0:
        return []

    adj = [[] for _ in range(n)]
    for u, v in e:
        adj[u].append(v)
        adj[v].append(u)

    dp = np.zeros((1 << k, n), dtype=np.int64)

    for i in range(n):
        dp[1 << color[i], i] = 1

    for mask in range(1, 1 << k):
        for u in range(n):
            if (mask >> color[u]) & 1:
                prev_mask = mask ^ (1 << color[u])
                if prev_mask == 0:
                    continue
                for v in adj[u]:
                    dp[mask, u] += dp[prev_mask, v]

    final_mask = (1 << k) - 1
    ans = dp[final_mask]
    colorful_node_num = sum(1 for i in range(n) if ans[i] > 0)
    return (ans > 0).astype(int).tolist(), colorful_node_num


def selfdp2(color, n, k, e, stotal, layer_idx, slist):
    """带层索引的DP算法：用于探针实验"""
    c_sum = (k * (k - 1)) * 1000
    h = k * (1 << k)
    
    nei = [[] for _ in range(n)]
    for [s, t] in e:
        nei[s].append(t)
        nei[t].append(s)
    
    dp_old = [[0] * h for _ in range(n)]
    for i in range(n):
        dp_old[i][color[i] * (1 << k)] = 1
    
    dp = [row.copy() for row in dp_old]
    label = [[0] * stotal for _ in range(n)]
    colorful_s_num = 0
    
    for i in range(n):
        label[i] = [0] * stotal
    
    for i in range(k):
        for u in range(n):
            mes = [0] * h
            for v in nei[u]:
                res = [0] * h
                for j in range(k):
                    for l in range(1 << k):
                        for c in range(k):
                            for d in range(1 << k):
                                if diff(d, l, k) == j:
                                    res[j * (1 << k) + l] += dp_old[v][c * (1 << k) + d]
                for j in range(h):
                    mes[j] = max(res[j], mes[j])
            
            dp2 = [0] * h
            for j in range(h):
                j_col = j // (1 << k)
                j_mask = j % (1 << k)
                for l in range(h):
                    l_col = l // (1 << k)
                    l_mask = l % (1 << k)
                    if j_col == l_col:
                        if j_mask == l_mask and l_mask != 0:
                            dp2[j] += dp_old[u][l]
                        else:
                            dp2[j] += 0
                    else:
                        dp2[j] += dp_old[u][l] * -c_sum
            
            for j in range(h):
                dp[u][j] = mes[j] + dp2[j]
                dp[u][j] = max(0, dp[u][j])
        
        if i == layer_idx:
            for u in range(n):
                for j in range(stotal):
                    tmp = 0
                    for b in range(k):
                        tmp += dp[u][slist[j] + (1 << k) * b]
                    if tmp >= 1:
                        label[u][j] = 1
                        colorful_s_num += 1
        
        for u in range(n):
            for j in range(h):
                dp_old[u][j] = dp[u][j]
        
        ans = []
        for i in range(n):
            res = 0
            for j in range(k):
                res += dp[i][(j + 1) * (1 << k) - 1]
            ans.append(res)
    
    return label, colorful_s_num


def selfdp3(color, n, k, e, stotal, layer_idx, slist):
    """
    优化版DP算法：用于探针实验
    相比selfdp2更高效
    """
    full_mask = 1 << k
    
    # 建图：转为邻接表
    nei = [[] for _ in range(n)]
    for s, t in e:
        nei[s].append(t)
        nei[t].append(s)

    # 初始化DP状态
    dp = [[0] * full_mask for _ in range(n)]
    for u in range(n):
        dp[u][1 << color[u]] = 1

    label = [[0] * stotal for _ in range(n)]
    colorful_s_num = 0
    
    # 处理layer_idx=0的情况
    if layer_idx == 0:
        for u in range(n):
            for j in range(stotal):
                target_mask = slist[j]
                if dp[u][target_mask] >= 1:
                    label[u][j] = 1
                    colorful_s_num += 1
    
    # 主循环
    for step in range(k - 1):
        next_dp = [row[:] for row in dp]
        
        for u in range(n):
            u_color = color[u]
            u_bit = 1 << u_color
            mes_u = [0] * full_mask
            
            for v in nei[u]:
                for old_mask in range(full_mask):
                    val = dp[v][old_mask]
                    if val == 0:
                        continue
                    if not (old_mask & u_bit):
                        new_mask = old_mask | u_bit
                        if val > mes_u[new_mask]:
                            mes_u[new_mask] = val
            
            for m in range(full_mask):
                next_dp[u][m] += mes_u[m]
        
        dp = next_dp
        
        if step == layer_idx - 1:
            for u in range(n):
                for j in range(stotal):
                    target_mask = slist[j]
                    if dp[u][target_mask] >= 1:
                        label[u][j] = 1
                        colorful_s_num += 1
    
    return label, colorful_s_num
