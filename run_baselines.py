import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from data_loader import load_elliptic_data
from evaluate import evaluate_predictions, find_best_threshold, evaluate_per_timestep

warnings.filterwarnings('ignore')
os.makedirs('./results', exist_ok=True)
os.makedirs('./figures', exist_ok=True)
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
sns.set_theme(style="whitegrid")

def run_baselines():
    all_summary = []
    temporal_curves = {}

    for mode in ['LF', 'AF']:
        print("\n" + "="*75)
        print(f"[*] CHẠY THỰC NGHIỆM 4 MÔ HÌNH BASELINE - CẤU HÌNH: {mode}")
        print("="*75)
        
        data, _, _ = load_elliptic_data(data_dir='./data', feature_mode=mode)
        
        X = data.x.numpy()
        y = data.y.numpy()
        time_steps = data.time_steps.numpy()
        
        train_mask = data.train_mask.numpy()
        val_mask = data.val_mask.numpy()
        test_mask = data.test_mask.numpy()
        
        # Chuẩn hóa Z-score (Chỉ fit trên tập Train để tránh rò rỉ dữ liệu tương lai)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_mask])
        y_train = y[train_mask]
        
        X_val = scaler.transform(X[val_mask])
        y_val = y[val_mask]
        
        X_test = scaler.transform(X[test_mask])
        y_test = y[test_mask]
        ts_test = time_steps[test_mask]
        
        # Trọng số phạt mất cân bằng lớp (~9.2x trên tập Train)
        pos_weight = float(data.class_weights[1].item())
        
        models = {
            'Logistic Regression': LogisticRegression(
                class_weight='balanced', max_iter=500, random_state=42, n_jobs=-1
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=200, max_depth=16, class_weight='balanced_subsample', 
                random_state=42, n_jobs=-1
            ),
            'XGBoost': XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.08,
                scale_pos_weight=pos_weight, eval_metric='logloss', 
                random_state=42, n_jobs=-1
            ),
            'MLP': MLPClassifier(
                hidden_layer_sizes=(128, 64), max_iter=80, early_stopping=True, 
                random_state=42
            )
        }
        
        for name, model in models.items():
            t0 = time.time()
            print(f" -> Đang huấn luyện [{name}] ({mode})...")
            model.fit(X_train, y_train)
            elapsed = time.time() - t0
            
            val_probs = model.predict_proba(X_val)[:, 1]
            test_probs = model.predict_proba(X_test)[:, 1]
            
            # Tối ưu ngưỡng quyết định p* trên tập Validation
            best_th, val_f1 = find_best_threshold(y_val, val_probs)
            test_preds = (test_probs >= best_th).astype(int)
            
            metrics = evaluate_predictions(y_test, test_preds, test_probs)
            metrics['Model'] = name
            metrics['Features'] = mode
            metrics['Val_F1'] = round(val_f1, 4)
            metrics['Threshold'] = round(best_th, 2)
            metrics['Time_s'] = round(elapsed, 2)
            all_summary.append(metrics)
            
            print(f"    [+] Val F1: {val_f1:.4f} (p*={best_th:.2f}) | "
                  f"Test Illicit F1: {metrics['Illicit_F1']:.4f} | "
                  f"Precision: {metrics['Illicit_Precision']:.4f} | "
                  f"Recall: {metrics['Illicit_Recall']:.4f} | "
                  f"PR-AUC: {metrics['PR_AUC']:.4f} | "
                  f"Bắt trúng: {metrics['TP_Illicit']}/{metrics['TP_Illicit']+metrics['FN_Missed']} ca ({elapsed:.1f}s)")
            
            # Lưu đường cong F1 theo từng bước thời gian (35->49) cho cấu hình AF
            if mode == 'AF':
                df_ts = evaluate_per_timestep(y_test, test_preds, ts_test)
                temporal_curves[name] = df_ts

    # 1. Xuất bảng tổng hợp ra CSV
    df_res = pd.DataFrame(all_summary)
    cols = [
        'Model', 'Features', 'Val_F1', 'Illicit_F1', 'Illicit_Precision', 
        'Illicit_Recall', 'PR_AUC', 'ROC_AUC', 'Macro_F1', 
        'TP_Illicit', 'FP_FalseAlarm', 'FN_Missed', 'Threshold', 'Time_s'
    ]
    df_res = df_res[cols].round(4)
    csv_path = './results/week3_baselines_comparison.csv'
    df_res.to_csv(csv_path, index=False)
    
    print("\n" + "="*85)
    print("BẢNG TỔNG HỢP KẾT QUẢ TUẦN 3 (ĐÃ LƯU FILE: ./results/week3_baselines_comparison.csv)")
    print("="*85)
    print(df_res[['Model', 'Features', 'Val_F1', 'Illicit_F1', 'Illicit_Precision', 'Illicit_Recall', 'PR_AUC', 'TP_Illicit']].to_string(index=False))

    # 2. Vẽ Biểu đồ 07: Đối sánh LF (94 chiều) vs AF (166 chiều)
    pivot_f1 = df_res.pivot(index='Model', columns='Features', values='Illicit_F1').loc[
        ['Logistic Regression', 'MLP', 'Random Forest', 'XGBoost'], ['LF', 'AF']
    ]
    ax = pivot_f1.plot(kind='bar', figsize=(10.5, 5.5), color=['#3498db', '#e74c3c'], width=0.62, edgecolor='black')
    plt.title('Đối sánh Illicit F1-Score trên tập Test: Đặc trưng Cục bộ (LF) vs Toàn phần (AF)', fontsize=13, fontweight='bold')
    plt.ylabel('Test Illicit F1-Score')
    plt.xlabel('Mô hình học máy cơ sở (Baseline)')
    plt.xticks(rotation=0, fontsize=11)
    plt.ylim(0, 0.90)
    plt.legend(['LF (94 Đặc trưng cục bộ tại nút)', 'AF (166 Đặc trưng: Cục bộ + Lân cận 1-hop)'], fontsize=10.5)
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3, fontsize=9.5, fontweight='bold')
    plt.tight_layout()
    plt.savefig('./figures/07_week3_baseline_f1_comparison.png', dpi=300)
    plt.close()

    # 3. Vẽ Biểu đồ 08: Suy giảm F1 theo thời gian (Bước 35 -> 49) chứng minh Concept Drift
    fig, ax1 = plt.subplots(figsize=(12.5, 5.5))
    markers = {'Logistic Regression': '^', 'MLP': 's', 'Random Forest': 'o', 'XGBoost': 'D'}
    colors = {'Logistic Regression': '#95a5a6', 'MLP': '#9b59b6', 'Random Forest': '#2980b9', 'XGBoost': '#e74c3c'}
    
    for name, df_ts in temporal_curves.items():
        ax1.plot(df_ts['time_step'], df_ts['Illicit_F1'], marker=markers[name], color=colors[name], linewidth=2, label=f'{name} (AF)')
        
    ax1.axvline(x=43, color='black', linestyle='--', linewidth=2, label='Bước 43: Chợ đen AlphaBay đóng cửa (Concept Drift)')
    ax1.set_title('Biến thiên Illicit F1-Score qua từng bước thời gian kiểm thử (Time-step 35 -> 49)', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Bước thời gian kiểm thử (Test Time-step)')
    ax1.set_ylabel('Illicit F1-Score')
    ax1.set_xticks(range(35, 50))
    ax1.set_ylim(-0.05, 1.0)
    ax1.legend(loc='lower left', fontsize=10)
    plt.tight_layout()
    plt.savefig('./figures/08_week3_temporal_f1_decay.png', dpi=300)
    plt.close()

    print("\n[+] Đã xuất 2 biểu đồ báo cáo Tuần 3 tại:")
    print("    1. ./figures/07_week3_baseline_f1_comparison.png")
    print("    2. ./figures/08_week3_temporal_f1_decay.png")

if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    run_baselines()
