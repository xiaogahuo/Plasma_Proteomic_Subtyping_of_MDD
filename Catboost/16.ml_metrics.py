# -*- coding: utf-8 -*-
"""
汇总机器学习最终评估指标（不画图，不动原有画图脚本）。

从各通道数实验的 Catboost 输出中：
  - 已有指标 AUC / AUPRC：读取 {dataset}_{split}_metrics.json
  - 新增指标：从 {feature}_{dataset}_{split}_eval.csv 的 label + pred_label 计算
      Balanced_Accuracy(平衡准确率) / Macro_F1(宏F1) / Sensitivity(敏感度) / Specificity(特异度)
最终输出单个 CSV：results/ML_Metrics.csv
"""
from SUtils import *
import json
import os
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

DATASETS = ['0_VS_12', '0_VS_1', '0_VS_2', '1_VS_2']
# (文件里用的 split 名, 输出表里显示的数据集名)
SPLITS = [('full', 'Discovery'), ('test', 'Test')]


def compute_metrics_one(cols_name, n_components, dataset, split, split_label):
    out_dir = result_path + "Catboost_{}_{}components_{}/".format(cols_name, n_components, dataset)
    eval_file = out_dir + "{}_{}_eval.csv".format(dataset, split)
    metrics_file = out_dir + "{}_{}_metrics.json".format(dataset, split)

    if not (os.path.exists(eval_file) and os.path.exists(metrics_file)):
        print("[WARN] 缺少文件，跳过: {}".format(eval_file))
        return None

    df = pd.read_csv(eval_file)
    y_true = df['label'].values
    y_pred = df['pred_label'].values

    with open(metrics_file) as f:
        existing = json.load(f)

    sensitivity = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    specificity = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    return {
        'cols_name': cols_name,
        'dataset': dataset,
        'split': split_label,
        'AUC': existing.get('AUC'),
        'AUPRC': existing.get('AUPRC'),
        'Balanced_Accuracy': balanced_acc,
        'Macro_F1': macro_f1,
        'Sensitivity': sensitivity,
        'Specificity': specificity,
    }


if __name__ == '__main__':
    rows = []
    for cols_name in ['sig_Protes', 'Top3', 'Top5', 'Top6', 'Top10']:
        for dataset in DATASETS:
            for split, split_label in SPLITS:
                r = compute_metrics_one(cols_name, 2, dataset, split, split_label)
                if r is not None:
                    rows.append(r)

    out_df = pd.DataFrame(rows, columns=['cols_name', 'dataset', 'split', 'AUC', 'AUPRC',
                                         'Balanced_Accuracy', 'Macro_F1', 'Sensitivity', 'Specificity'])
    out_file = result_path + "ML_Metrics.xlsx"
    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        out_df.to_excel(writer, sheet_name="ML_Metrics")
    print("已保存: {}".format(out_file))
    print(out_df.to_string(index=False))
