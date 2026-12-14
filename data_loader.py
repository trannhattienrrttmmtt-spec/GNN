import os
import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data

def load_elliptic_data(data_dir='./data', feature_mode='AF'):
    """
    Nạp dữ liệu Elliptic và chia tập theo chuỗi thời gian (Temporal Split).
    Tổng 167 cột trong CSV: cột 0 = txId, cột 1 = time_step, cột 2..166 = 165 đặc trưng (f_0 -> f_164).
    (166 features chuẩn của Elliptic = 1 cột time_step + 93 cột Local + 72 cột Aggregated)
    - feature_mode='AF': Lấy toàn bộ 166 đặc trưng (time_step + f_0..f_164) hoặc 165 cột f_0..f_164
    - feature_mode='LF': Chỉ lấy 94 đặc trưng cục bộ đầu tiên
    """
    # Keep console output ASCII-safe for Windows installations using cp1252.
    print(f"[*] Loading data from '{data_dir}' with feature mode: {feature_mode}...")
    
    features_path = os.path.join(data_dir, 'elliptic_txs_features.csv')
    classes_path = os.path.join(data_dir, 'elliptic_txs_classes.csv')
    edgelist_path = os.path.join(data_dir, 'elliptic_txs_edgelist.csv')

    df_features = pd.read_csv(features_path, header=None)
    df_classes = pd.read_csv(classes_path)
    df_edges = pd.read_csv(edgelist_path)

    # Tự động khớp số lượng cột thực tế trong CSV (167 cột: txId + time_step + 165 features)
    num_feat_cols = df_features.shape[1] - 2  # 167 - 2 = 165 (f_0 -> f_164)
    feature_cols_all = [f'f_{i}' for i in range(num_feat_cols)]
    df_features.columns = ['txId', 'time_step'] + feature_cols_all

    # Ghép nhãn: '1' -> 1 (Gian lận - Illicit), '2' -> 0 (Hợp pháp - Licit), 'unknown' -> -1
    df = pd.merge(df_features, df_classes, on='txId', how='left')
    label_map = {'1': 1, '2': 0, 'unknown': -1, 1: 1, 2: 0}
    df['label'] = df['class'].map(label_map).fillna(-1).astype(int)

    # Chọn bộ đặc trưng LF (94 chiều: time_step + 93 local) hoặc AF (166 chiều: time_step + 165 features)
    if feature_mode == 'LF':
        selected_cols = ['time_step'] + [f'f_{i}' for i in range(93)]
    else:
        selected_cols = ['time_step'] + feature_cols_all

    # Ánh xạ txId sang chỉ số nút liên tục (0 -> N-1)
    tx_id_map = {tx_id: idx for idx, tx_id in enumerate(df['txId'].values)}
    df_edges_mapped = df_edges.copy()
    df_edges_mapped['txId1'] = df_edges_mapped['txId1'].map(tx_id_map)
    df_edges_mapped['txId2'] = df_edges_mapped['txId2'].map(tx_id_map)
    df_edges_mapped = df_edges_mapped.dropna().astype(int)

    edge_index = torch.tensor(df_edges_mapped[['txId1', 'txId2']].values.T, dtype=torch.long)
    x = torch.tensor(df[selected_cols].values, dtype=torch.float)
    y = torch.tensor(df['label'].values, dtype=torch.long)
    time_steps = df['time_step'].values

    # Chia Temporal Split (Chỉ đánh giá trên các nút đã biết nhãn: y != -1)
    labeled = (df['label'].values != -1)
    train_mask = torch.tensor((time_steps <= 30) & labeled, dtype=torch.bool)
    val_mask   = torch.tensor((time_steps >= 31) & (time_steps <= 34) & labeled, dtype=torch.bool)
    test_mask  = torch.tensor((time_steps >= 35) & labeled, dtype=torch.bool)

    # Tính trọng số lớp (Class Weights) trên tập Train để chống mất cân bằng
    y_train = y[train_mask].numpy()
    num_licit = (y_train == 0).sum()
    num_illicit = (y_train == 1).sum()
    weight_illicit = num_licit / max(num_illicit, 1)
    class_weights = torch.tensor([1.0, weight_illicit], dtype=torch.float)

    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        time_steps=torch.tensor(time_steps, dtype=torch.long),
        class_weights=class_weights
    )

    print(f"[+] Graph loaded: {data.num_nodes:,} nodes | {data.num_edges:,} directed edges | {x.shape[1]} features")
    print(f"[+] Labeled splits -> Train (1-30): {train_mask.sum().item():,} | Val (31-34): {val_mask.sum().item():,} | Test (35-49): {test_mask.sum().item():,}")
    print(f"[+] Illicit class weight: {weight_illicit:.2f}x")
    
    return data, df, df_edges_mapped

if __name__ == "__main__":
    data_af, _, _ = load_elliptic_data(feature_mode='AF')
    data_lf, _, _ = load_elliptic_data(feature_mode='LF')
