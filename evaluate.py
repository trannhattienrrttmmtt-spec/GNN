import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, precision_score, recall_score, 
    roc_auc_score, average_precision_score, confusion_matrix
)

def evaluate_predictions(y_true, y_pred, y_prob=None):
    """
    Tính toán bộ chỉ số đánh giá chuyên biệt cho lớp Bất hợp pháp (Illicit = 1).
    Tuyệt đối không dùng Accuracy làm thước đo chính do dữ liệu mất cân bằng ~10:1.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    metrics = {
        'Illicit_Precision': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        'Illicit_Recall': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        'Illicit_F1': f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        'Micro_F1': f1_score(y_true, y_pred, average='micro', zero_division=0),
        'Macro_F1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'TP_Illicit': int(tp),
        'FP_FalseAlarm': int(fp),
        'FN_Missed': int(fn)
    }
    
    if y_prob is not None:
        metrics['PR_AUC'] = average_precision_score(y_true, y_prob, pos_label=1)
        metrics['ROC_AUC'] = roc_auc_score(y_true, y_prob)
    else:
        metrics['PR_AUC'] = 0.0
        metrics['ROC_AUC'] = 0.0
        
    return metrics

def find_best_threshold(y_val, val_probs):
    """
    Kỹ thuật Threshold Moving: Quét ngưỡng xác suất p* trên tập Validation (bước 31-34)
    để tối đa hóa trực tiếp Illicit F1-Score trước khi áp lên tập Test.
    """
    best_thresh = 0.50
    best_f1 = 0.0
    for thresh in np.arange(0.10, 0.90, 0.02):
        preds = (val_probs >= thresh).astype(int)
        score = f1_score(y_val, preds, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = thresh
    return best_thresh, best_f1

def evaluate_per_timestep(y_true, y_pred, time_steps_test):
    """
    Tính Illicit F1-Score theo từng bước thời gian trên tập Test (bước 35 -> 49)
    để phân tích hiện tượng Concept Drift tại bước 43.
    """
    records = []
    for ts in sorted(np.unique(time_steps_test)):
        mask_ts = (time_steps_test == ts)
        y_t = y_true[mask_ts]
        y_p = y_pred[mask_ts]
        f1_ts = f1_score(y_t, y_p, pos_label=1, zero_division=0)
        num_illicit = int((y_t == 1).sum())
        records.append({
            'time_step': int(ts),
            'Illicit_F1': f1_ts,
            'Num_Illicit': num_illicit
        })
    return pd.DataFrame(records)