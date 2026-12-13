from functools import reduce
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from SUtils import *
import os


def load_binary_df(exp, feature_name, n_components, clu_list):
    """读取 exp 的 MDD+HC, 按 [0](HC) vs clu_list(病例) 过滤并二值化 final_cluster"""
    cluster_name = f"Cluster_Discovery_{feature_name}"
    cluster_num = 2
    df_HC, df_MDD = pd.read_excel(data_path + f"{exp}_HC.xlsx", sheet_name=0), pd.read_excel(data_path + f"{exp}_MDD.xlsx", sheet_name=0)
    df_HC['final_cluster'] = 0
    df_Y = pd.read_csv(result_path + f"{cluster_name}/{exp}_{n_components}_components_cluster_rst_{cluster_num}.csv",
                       low_memory=False, usecols=['ID', 'final_cluster'])
    df_MDD = pd.merge(df_MDD, df_Y, how='inner', on='ID', sort=True, suffixes=('_x', '_y'), copy=True, indicator=False)
    df = pd.concat([df_MDD, df_HC], ignore_index=True)
    df = prote_uniprotID_to_Name(df)

    df = df[df['final_cluster'].isin(clu_list)].copy()
    clu_mappings = {
        (0, 1, 2): {0: 0, 1: 1, 2: 1},
        (0, 1): {0: 0, 1: 1},
        (0, 2): {0: 0, 2: 1},
        (1, 2): {1: 0, 2: 1},
    }
    # 0 vs 1: 0=对照(HC), 1=病例(亚型)
    mapping = clu_mappings[tuple(clu_list)]

    # 修改 final_cluster 列（只对在 clu_list 中的值映射，其他保持原值或设为 NaN）
    mask = df['final_cluster'].isin(clu_list)
    df.loc[mask, 'final_cluster'] = df.loc[mask, 'final_cluster'].map(mapping)
    return df


def split_dataset(feature_name, n_components):
    """Discovery 切 3 折(用于网格搜索) + 全集(最终模型训练集); Test 作为独立外部测试集"""
    for clu_list, dataset in [([0, 1, 2], '0_VS_12'), ([0, 1], '0_VS_1'), ([0, 2], '0_VS_2'), ([1, 2], '1_VS_2')]:
        df_train = load_binary_df("Discovery", feature_name, n_components, clu_list)   # Discovery 全集(二值)
        df_test = load_binary_df("Test", feature_name, n_components, clu_list)     # Test 全集(二值)

        base = data_path + "cross_valid/{}_{}_components/{}/".format(feature_name, n_components, dataset)
        if not os.path.exists(base):
            os.makedirs(base)

        # 最终模型训练集 = 全部 Discovery 样本; 外部测试集 = 全部 Test 样本
        df_train.to_csv(base + "full_train.csv", index=None)
        df_test.to_csv(base + "test.csv", index=None)

        # 5 折交叉验证划分(固定随机种子, 分层)
        skf = StratifiedKFold(n_splits=3, random_state=42, shuffle=True)
        X, y = df_train, df_train['final_cluster']
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
            fold_dir = base + "fold{}/".format(fold)
            if not os.path.exists(fold_dir):
                os.makedirs(fold_dir)
            X.iloc[tr_idx].to_csv(fold_dir + "train.csv", index=None)
            X.iloc[va_idx].to_csv(fold_dir + "valid.csv", index=None)
        print(feature_name, dataset, 'train:', df_train.groupby('final_cluster').size().to_dict(),
              'test:', df_test.groupby('final_cluster').size().to_dict())


if __name__ == '__main__':
    split_dataset('Prote', 2)
