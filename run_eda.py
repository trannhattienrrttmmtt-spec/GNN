import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from data_loader import load_elliptic_data

# Tạo thư mục lưu ảnh biểu đồ
FIG_DIR = './figures'
os.makedirs(FIG_DIR, exist_ok=True)
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#CCCCCC'
sns.set_theme(style="whitegrid")

# 1. Nạp dữ liệu từ data_loader.py
data, df, df_edges = load_elliptic_data(data_dir='./data', feature_mode='AF')

# =========================================================================
# BIỂU ĐỒ 1: Phân bố nhãn toàn cục (Chứng minh mất cân bằng dữ liệu)
# =========================================================================
print("[1/6] Đang vẽ Biểu đồ 1: Phân bố nhãn giao dịch...")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

label_counts = df['label'].value_counts()
labels_all = ['Chưa gán nhãn\n(Unknown)', 'Hợp pháp\n(Licit - 0)', 'Gian lận\n(Illicit - 1)']
values_all = [label_counts.get(-1, 0), label_counts.get(0, 0), label_counts.get(1, 0)]
colors_all = ['#95a5a6', '#2ecc71', '#e74c3c']

bars = axes[0].bar(labels_all, values_all, color=colors_all, width=0.55)
axes[0].set_title('Phân bố toàn bộ 203.769 giao dịch', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Số lượng nút (Giao dịch)')
for bar in bars:
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., h + 2500, f'{h:,}\n({h/len(df)*100:.1f}%)', ha='center', fontsize=10)
axes[0].set_ylim(0, max(values_all)*1.18)

# Biểu đồ tròn riêng tập có nhãn
labeled_vals = [label_counts.get(0, 0), label_counts.get(1, 0)]
axes[1].pie(
    labeled_vals, 
    labels=['Hợp pháp (Licit)', 'Gian lận (Illicit)'], 
    autopct='%1.2f%%',
    startangle=140, 
    colors=['#2ecc71', '#e74c3c'], 
    explode=(0, 0.08),
    textprops={'fontsize': 11, 'fontweight': 'bold'}
)
axes[1].set_title('Tỷ lệ mất cân bằng trên tập có nhãn (~10 : 1)', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '01_class_imbalance.png'), dpi=300)
plt.close()

# =========================================================================
# BIỂU ĐỒ 2: Biến thiên giao dịch theo 49 bước thời gian & Concept Drift
# =========================================================================
print("[2/6] Đang vẽ Biểu đồ 2: Biến thiên theo 49 bước thời gian...")
df_labeled = df[df['label'] != -1]
temporal_grp = df_labeled.groupby(['time_step', 'label']).size().unstack(fill_value=0)

fig, ax1 = plt.subplots(figsize=(14, 5.5))
ax1.bar(temporal_grp.index, temporal_grp[0], label='Hợp pháp (Licit)', color='#2ecc71', alpha=0.75)
ax1.bar(temporal_grp.index, temporal_grp[1], bottom=temporal_grp[0], label='Gian lận (Illicit)', color='#e74c3c', alpha=0.9)

# Đánh dấu vạch chia Train / Val / Test và mốc bước 43
ax1.axvline(x=30.5, color='#2980b9', linestyle='--', linewidth=2, label='Ranh giới Train / Val (Bước 30)')
ax1.axvline(x=34.5, color='#8e44ad', linestyle='--', linewidth=2, label='Ranh giới Val / Test (Bước 34)')
ax1.axvline(x=43, color='#c0392b', linestyle=':', linewidth=2.2, label='Concept Drift (Bước 43 - Đóng cửa chợ đen)')

ax1.set_title('Biến thiên giao dịch qua 49 bước thời gian và phân chia Temporal Split', fontsize=13, fontweight='bold')
ax1.set_xlabel('Bước thời gian (Time-step: 1 -> 49)')
ax1.set_ylabel('Số lượng giao dịch có nhãn')
ax1.set_xticks(range(1, 50, 2))
ax1.legend(loc='upper right')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '02_temporal_distribution.png'), dpi=300)
plt.close()

# =========================================================================
# BIỂU ĐỒ 3: Phân phối bậc vào / bậc ra (Chứng minh bùng nổ tổ hợp)
# =========================================================================
print("[3/6] Đang vẽ Biểu đồ 3: Phân phối bậc đồ thị (In/Out Degree)...")
in_deg = df_edges['txId2'].value_counts()
out_deg = df_edges['txId1'].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(in_deg.values, bins=50, color='#3498db', log=True, edgecolor='black')
axes[0].set_title(f'Phân phối Bậc vào (In-Degree) | Max = {in_deg.max()}', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Số luồng tiền nhận vào của 1 nút')
axes[0].set_ylabel('Tần suất (Thang Log)')

axes[1].hist(out_deg.values, bins=50, color='#e67e22', log=True, edgecolor='black')
axes[1].set_title(f'Phân phối Bậc ra (Out-Degree) | Max = {out_deg.max()}', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Số luồng tiền chuyển đi từ 1 nút')
axes[1].set_ylabel('Tần suất (Thang Log)')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '03_degree_distribution.png'), dpi=300)
plt.close()

# =========================================================================
# BIỂU ĐỒ 4: Quy mô số nút và số cạnh ở từng đồ thị con theo Time-step
# =========================================================================
print("[4/6] Đang vẽ Biểu đồ 4: Quy mô đồ thị con theo từng Time-step...")
nodes_per_step = df.groupby('time_step').size()
node_step_map = df['time_step'].to_dict()
edge_steps = df_edges['txId1'].map(node_step_map)
edges_per_step = edge_steps.value_counts().sort_index()

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(nodes_per_step.index, nodes_per_step.values, marker='o', color='#2980b9', linewidth=2, label='Số nút (Nodes)')
ax.plot(edges_per_step.index, edges_per_step.values, marker='s', color='#d35400', linewidth=2, label='Số cạnh dòng tiền (Edges)')
ax.set_title('Quy mô từng đồ thị con độc lập theo 49 bước thời gian', fontsize=13, fontweight='bold')
ax.set_xlabel('Bước thời gian (Time-step)')
ax.set_ylabel('Số lượng nút / cạnh')
ax.set_xticks(range(1, 50, 2))
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '04_subgraph_scale_per_timestep.png'), dpi=300)
plt.close()

# =========================================================================
# BIỂU ĐỒ 5: So sánh Đặc trưng Cục bộ (LF) và Đặc trưng Lân cận (AF)
# =========================================================================
print("[5/6] Đang vẽ Biểu đồ 5: Phân phối đặc trưng Cục bộ vs Lân cận...")
sample_cols = ['f_0', 'f_1', 'f_2', 'f_94', 'f_95', 'f_96']
df_plot = df_labeled[['label'] + sample_cols].copy()
df_plot['Nhãn'] = df_plot['label'].map({0: 'Hợp pháp', 1: 'Gian lận'})
df_melted = df_plot.melt(id_vars='Nhãn', value_vars=sample_cols, var_name='Đặc trưng', value_name='Giá trị chuẩn hóa')
# Giới hạn khoảng giá trị trong [-3, 5] để boxplot không bị bẹp bởi ngoại lai
df_melted['Giá trị chuẩn hóa'] = df_melted['Giá trị chuẩn hóa'].clip(-3, 5)

fig, ax = plt.subplots(figsize=(13, 5.5))
sns.boxplot(data=df_melted, x='Đặc trưng', y='Giá trị chuẩn hóa', hue='Nhãn', palette={'Hợp pháp': '#2ecc71', 'Gian lận': '#e74c3c'}, ax=ax, showfliers=False)
ax.axvline(x=2.5, color='black', linestyle='--', linewidth=1.5)
ax.text(1.0, 4.5, 'Nhóm Đặc trưng Cục bộ (Local: f_0 - f_93)', ha='center', fontweight='bold', fontsize=11)
ax.text(4.0, 4.5, 'Nhóm Đặc trưng Lân cận 1-hop (Aggregated: f_94 - f_165)', ha='center', fontweight='bold', fontsize=11)
ax.set_title('Đối sánh phân phối giá trị giữa giao dịch Hợp pháp và Gian lận', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '05_local_vs_aggregated_features.png'), dpi=300)
plt.close()

# =========================================================================
# BIỂU ĐỒ 6: Giảm chiều dữ liệu PCA 2D trên 166 đặc trưng
# =========================================================================
print("[6/6] Đang vẽ Biểu đồ 6: Trực quan hóa không gian đặc trưng bằng PCA 2D...")
np.random.seed(42)
df_sub = df_labeled.sample(n=min(8000, len(df_labeled)), random_state=42)
feat_cols = [f'f_{i}' for i in range(165)]
X_scaled = StandardScaler().fit_transform(df_sub[feat_cols].values)
X_pca = PCA(n_components=2, random_state=42).fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(10, 6))
mask_licit = (df_sub['label'].values == 0)
mask_illicit = (df_sub['label'].values == 1)

ax.scatter(X_pca[mask_licit, 0], X_pca[mask_licit, 1], c='#2ecc71', alpha=0.35, s=15, label='Hợp pháp (Licit)')
ax.scatter(X_pca[mask_illicit, 0], X_pca[mask_illicit, 1], c='#e74c3c', alpha=0.85, s=22, label='Gian lận (Illicit)')
ax.set_xlim(-15, 25)
ax.set_ylim(-15, 25)
ax.set_title('Phân bố giao dịch trong không gian giảm chiều PCA 2D (166 đặc trưng)', fontsize=13, fontweight='bold')
ax.set_xlabel('Thành phần chính thứ 1 (PC1)')
ax.set_ylabel('Thành phần chính thứ 2 (PC2)')
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '06_pca_2d_projection.png'), dpi=300)
plt.close()

print("\n" + "="*60)
print("[HOÀN TẤT TUẦN 2] Đã xuất thành công 6 biểu đồ tại thư mục './figures/'!")
print("="*60)