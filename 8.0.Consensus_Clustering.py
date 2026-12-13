import numpy as np
import pandas as pd

from SUtils import *
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, AffinityPropagation, MeanShift, SpectralClustering, AgglomerativeClustering
from scipy.spatial.distance import squareform, cdist
from sklearn.metrics import adjusted_rand_score, jaccard_score
from sklearn.utils import resample
import joblib

# # 示例
# labels = ['A', 'B', 'A', 'C', 'B']
# similarity_matrix = compute_similarity_matrix(labels)
# print(similarity_matrix)
# 将labels转换为numpy数组，并使用广播和向量化操作来计算相似度矩阵。这样可以避免使用双重循环，提高代码性能。
def compute_similarity_matrix(labels):
    labels = np.array(labels)
    similarity_matrix = (labels[:, None] == labels).astype(int)
    return similarity_matrix


def _consensus_labels(labels_list, n_clusters):
    """给定 3 个算法的标签，构建 co-association 矩阵 → Ward 层次聚类 → 共识标签。"""
    n = len(labels_list[0])
    sim = np.zeros((n, n))
    for lb in labels_list:
        sim += compute_similarity_matrix(lb)
    sim /= len(labels_list)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, 1.0)
    linked = linkage(squareform(dist), method='ward')
    return fcluster(linked, n_clusters, criterion='maxclust')


def _fit_bootstrap_cluster(W_b, method, cluster_num):
    """在 bootstrap 子样本上重新拟合指定聚类方法，返回标签（失败返回 None）。"""
    if len(np.unique(W_b, axis=0)) < cluster_num:
        return None
    try:
        if method == 'kmeans_lloyd':
            m = KMeans(n_clusters=cluster_num, random_state=0, n_init="auto").fit(W_b)
        elif method == 'spectral_arpack':
            m = SpectralClustering(
                n_clusters=cluster_num, eigen_solver='arpack',
                affinity='nearest_neighbors', assign_labels='cluster_qr', random_state=0
            ).fit(W_b)
        elif method == 'hcluster_ward':
            m = AgglomerativeClustering(n_clusters=cluster_num, linkage='ward').fit(W_b)
        else:
            return None
        return m.labels_
    except Exception as e:
        print(f"[warn] bootstrap fit failed: {method} c={cluster_num}: {e}")
        return None


def _predict_with_bootstrap_model(W_b, W_target, method, cluster_num):
    """用 bootstrap 子样本训练模型，对 W_target 打标签（谱/层次 → 最近质心）。"""
    try:
        if method == 'kmeans_lloyd':
            m = KMeans(n_clusters=cluster_num, random_state=0, n_init="auto").fit(W_b)
            return m.predict(W_target)
        elif method == 'spectral_arpack':
            m = SpectralClustering(
                n_clusters=cluster_num, eigen_solver='arpack',
                affinity='nearest_neighbors', assign_labels='cluster_qr', random_state=0
            ).fit(W_b)
            train_lb = m.labels_
        elif method == 'hcluster_ward':
            m = AgglomerativeClustering(n_clusters=cluster_num, linkage='ward').fit(W_b)
            train_lb = m.labels_
        else:
            return None
        centroids = np.array([W_b[train_lb == c].mean(axis=0) for c in range(cluster_num)])
        return cdist(W_target, centroids).argmin(axis=1)
    except Exception as e:
        print(f"[warn] bootstrap predict failed: {method} c={cluster_num}: {e}")
        return None


def hungarian_align(ref_labels, new_labels):
    """把 new_labels 的簇编号按匈牙利算法对齐到 ref_labels（消除编号任意性）。"""
    ref = np.asarray(ref_labels) - np.asarray(ref_labels).min()
    new = np.asarray(new_labels) - np.asarray(new_labels).min()
    n = int(max(ref.max(), new.max())) + 1
    conf = np.zeros((n, n), dtype=int)
    for r, c in zip(ref, new):
        conf[r, c] += 1
    row, col = linear_sum_assignment(-conf)
    mapping = {int(col[i]): int(row[i]) for i in range(len(row))}
    return np.array([mapping.get(int(l), int(l)) for l in new])


def perform_consensus(exp, feature_name):
    cluster_name = f"Cluster_Discovery_{feature_name}"
    for n_components in range(2, 8):
        for cluster_num in range(2, 8):
            # 基于4个聚类算法的聚类结果生成加权similarity_matrix
            rst_file = result_path + f"{cluster_name}/{exp}_{n_components}_components_cluster_rst_{cluster_num}.csv"
            df = pd.read_csv(rst_file)
            cluster_algorithms = df.columns.to_list()[1:4]
            n_algorithms = len(cluster_algorithms)
            m_samples = df.shape[0]
            print(cluster_algorithms, n_algorithms, m_samples)
            similarity_matrix = np.zeros((m_samples, m_samples))
            for col in cluster_algorithms:
                print(col)
                similarity_matrix += compute_similarity_matrix(df[col])
            similarity_matrix = similarity_matrix/n_algorithms

            # 将相似矩阵转换为距离矩阵
            distance_matrix = 1 - similarity_matrix
            # 使用Ward方法进行层次聚类
            linked = linkage(squareform(distance_matrix), method='ward')
            # 根据cluster_num进行聚类
            clusters = fcluster(linked, cluster_num, criterion='maxclust')
            print("聚类结果：", clusters)
            # 保存final cluster结果到 rst_file
            df['final_cluster'] = pd.Series(clusters)
            df.to_csv(rst_file, index=False)


def plot_NMF_components(exp, feature_name):
    cluster_name = f"Cluster_Discovery_{feature_name}"
    n_components, cluster_num = 2, 2
    df_Y = pd.read_csv(result_path + f"{cluster_name}/{exp}_{n_components}_components_cluster_rst_{cluster_num}.csv",
                       low_memory=False, usecols=['ID', 'final_cluster'])
    df_components = pd.read_excel(result_path + f"{cluster_name}/{exp}_{n_components}_components_nmf.xlsx")
    df = pd.merge(df_components, df_Y, on='ID', how='inner')
    print(df.head())

    plt.figure(figsize=(8, 5), dpi=150)
    sns.set_style("whitegrid", {'grid.linestyle': '-', 'grid.color': '#e5e5e5'})

    # 4. 自定义颜色和形状字典
    # 颜色取自原图提取的十六进制颜色码
    colors = {1: '#d58b6f', 2: '#5b92b9'}
    markers = {1: '^', 2: 'o'}

    # 5. 绘制散点图
    sns.scatterplot(
        data=df,
        x='comp_0',
        y='comp_1',
        hue='final_cluster',
        style='final_cluster',
        palette=colors,
        markers=markers,
        s=45,  # 点的大小
        edgecolor='none',  # 去除点的描边
        alpha=0.9  # 透明度
    )

    # # 6. 设置坐标轴范围和刻度
    # plt.xlim(0.0, 1.0)
    # plt.ylim(0.0, 1.0)
    # plt.xticks(np.arange(0.0, 1.1, 0.2), fontsize=13)
    # plt.yticks(np.arange(0.0, 1.1, 0.2), fontsize=13)

    # 7. 设置坐标轴标签
    plt.xlabel('NMF component 1', fontsize=15)
    plt.ylabel('NMF component 2', fontsize=15)

    # 8. 去除顶部和右侧的边框，并加粗底部和左侧边框
    sns.despine()
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.2)
    ax.spines['left'].set_linewidth(1.2)
    ax.tick_params(width=1.2)

    # 9. 移除图例（原图中没有图例）
    ax.legend_.remove()

    # 10. 调整布局并显示
    plt.tight_layout()
    plt.savefig(result_path+f"NMF_{n_components}_component_{exp}.png")




def bootstrap_consensus_stability(train_name, test_name, cols, feature_name,
                                  n_components=2, cluster_num=2,
                                  n_bootstrap=1000, random_state=42):
    """
    对 3 个聚类算法融合（consensus）后的结果做 bootstrap 稳定性评估。

    训练侧：固定 NMF 投影，每次 bootstrap 重拟合 3 个算法 → 融合 → 共识标签，
            与原始 final_cluster 匈牙利对齐，统计 ARI/Jaccard 及个体稳定率。
    测试侧：每次 bootstrap 用子样本训练 3 个算法 → 预测 Test → 融合 → 共识标签，
            与原始 Test final_cluster 对齐统计。
    """
    print(f"**********begin bootstrap consensus stability {train_name} -> {test_name}**********")
    cluster_name = f"Cluster_{train_name}_{feature_name}"
    base_dir = result_path + f"{cluster_name}/"
    stab_dir = base_dir + "consensus_stability/"
    os.makedirs(stab_dir, exist_ok=True)
    model_dir = base_dir + "models/"

    df_train = prote_uniprotID_to_Name(pd.read_excel(data_path + f"{train_name}_MDD.xlsx", sheet_name=0))
    df_test = prote_uniprotID_to_Name(pd.read_excel(data_path + f"{test_name}_MDD.xlsx", sheet_name=0))
    X_train, X_test = df_train[cols].values, df_test[cols].values

    nmf = joblib.load(model_dir + f"{train_name}_{n_components}_components_nmf.joblib")
    W_train = nmf.transform(X_train)
    W_test = nmf.transform(X_test)
    n_train, n_test = W_train.shape[0], W_test.shape[0]

    methods = ['kmeans_lloyd', 'spectral_arpack', 'hcluster_ward']

    # 原始 consensus 标签（perform_consensus 的输出）
    train_rst = base_dir + f"{train_name}_{n_components}_components_cluster_rst_{cluster_num}.csv"
    df_train_rst = pd.read_csv(train_rst)
    if 'final_cluster' not in df_train_rst.columns:
        raise RuntimeError(f"'final_cluster' not found in {train_rst}. Run perform_consensus first.")
    orig_train = df_train_rst['final_cluster'].values
    orig_train_0 = orig_train - orig_train.min()

    test_rst = base_dir + f"{test_name}_{n_components}_components_cluster_rst_{cluster_num}.csv"
    df_test_rst = pd.read_csv(test_rst)
    if 'final_cluster' not in df_test_rst.columns:
        raise RuntimeError(f"'final_cluster' not found in {test_rst}. Run perform_consensus first.")
    orig_test = df_test_rst['final_cluster'].values
    orig_test_0 = orig_test - orig_test.min()

    # ---------------- 训练侧 bootstrap ----------------
    train_votes = [[] for _ in range(n_train)]
    train_ari, train_jac, train_valid = [], [], 0

    for b in range(n_bootstrap):
        if (b + 1) % 100 == 0:
            print(f"[train] bootstrap {b + 1}/{n_bootstrap}")
        idx = resample(np.arange(n_train), replace=True, n_samples=n_train,
                       random_state=random_state + b)
        uniq, counts = np.unique(idx, return_counts=True)
        W_b = W_train[uniq]

        labels_b, ok = [], True
        for m in methods:
            lb = _fit_bootstrap_cluster(W_b, m, cluster_num)
            if lb is None or len(np.unique(lb)) < cluster_num:
                ok = False
                break
            labels_b.append(lb)
        if not ok:
            continue

        try:
            cons_lb = _consensus_labels(labels_b, cluster_num)
            ref_subset = orig_train_0[uniq]
            aligned = hungarian_align(ref_subset, cons_lb)
            train_ari.append(adjusted_rand_score(ref_subset, cons_lb))
            train_jac.append(jaccard_score(ref_subset, aligned, average='macro'))
        except Exception as e:
            print(f"[warn] consensus metric failed @b={b}: {e}")
            continue

        train_valid += 1
        for u, lab, cnt in zip(uniq, aligned, counts):
            train_votes[u].extend([int(lab)] * int(cnt))

    train_indiv = np.full(n_train, np.nan)
    for i in range(n_train):
        if train_votes[i]:
            arr = np.array(train_votes[i])
            train_indiv[i] = float(np.mean(arr == orig_train_0[i]))

    df_train_indiv = pd.DataFrame({
        "ID": df_train['ID'].values,
        "orig_label": orig_train_0,
        "individual_stability": train_indiv,
    })
    df_train_indiv.to_csv(
        stab_dir + f"{train_name}_{n_components}comp_{cluster_num}clust_consensus_individual_stability.csv",
        index=False,
    )

    # ---------------- 测试侧 bootstrap ----------------
    test_votes = [[] for _ in range(n_test)]
    test_ari, test_jac, test_valid = [], [], 0

    for b in range(n_bootstrap):
        if (b + 1) % 100 == 0:
            print(f"[test]  bootstrap {b + 1}/{n_bootstrap}")
        idx = resample(np.arange(n_train), replace=True, n_samples=n_train,
                       random_state=random_state + 10000 + b)  # 与训练侧独立
        W_b = W_train[np.unique(idx)]

        labels_b, ok = [], True
        for m in methods:
            lb = _predict_with_bootstrap_model(W_b, W_test, m, cluster_num)
            if lb is None or len(np.unique(lb)) < cluster_num:
                ok = False
                break
            labels_b.append(lb)
        if not ok:
            continue

        try:
            cons_test = _consensus_labels(labels_b, cluster_num)
            aligned_test = hungarian_align(orig_test_0, cons_test)
            test_ari.append(adjusted_rand_score(orig_test_0, cons_test))
            test_jac.append(jaccard_score(orig_test_0, aligned_test, average='macro'))
        except Exception as e:
            print(f"[warn] test consensus metric failed @b={b}: {e}")
            continue

        test_valid += 1
        for i, lab in enumerate(aligned_test):
            test_votes[i].append(int(lab))

    test_indiv = np.full(n_test, np.nan)
    for i in range(n_test):
        if test_votes[i]:
            arr = np.array(test_votes[i])
            test_indiv[i] = float(np.mean(arr == orig_test_0[i]))

    df_test_indiv = pd.DataFrame({
        "ID": df_test['ID'].values,
        "orig_label": orig_test_0,
        "individual_stability": test_indiv,
    })
    df_test_indiv.to_csv(
        stab_dir + f"{test_name}_{n_components}comp_{cluster_num}clust_consensus_individual_stability.csv",
        index=False,
    )

    # ---------------- 汇总 Excel ----------------
    summary = []
    for side, ari, jac, indiv, valid in [
        (train_name, train_ari, train_jac, train_indiv, train_valid),
        (test_name, test_ari, test_jac, test_indiv, test_valid),
    ]:
        summary.append({
            "dataset": side,
            "components": n_components,
            "clust_num": cluster_num,
            "method": "consensus(3-algorithm fusion)",
            "n_bootstrap_valid": valid,
            "mean_ARI": float(np.nanmean(ari)) if ari else np.nan,
            "std_ARI": float(np.nanstd(ari)) if ari else np.nan,
            "mean_Jaccard": float(np.nanmean(jac)) if jac else np.nan,
            "std_Jaccard": float(np.nanstd(jac)) if jac else np.nan,
            "mean_individual_stability": float(np.nanmean(indiv)),
            "median_individual_stability": float(np.nanmedian(indiv)),
            "min_individual_stability": float(np.nanmin(indiv)),
        })

    df_summary = pd.DataFrame(summary)
    df_indiv_all = pd.concat(
        [df_train_indiv.assign(dataset=train_name),
         df_test_indiv.assign(dataset=test_name)],
        ignore_index=True,
    )[["dataset", "ID", "orig_label", "individual_stability"]]

    excel_path = base_dir + f"{train_name}_{test_name}_consensus_stability_summary.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Consensus_Stability", index=False)
        df_indiv_all.to_excel(writer, sheet_name="Individual_stability", index=False)

    print(f"**********consensus stability summary saved to {excel_path}**********")
    return df_summary


if __name__ == '__main__':
    perform_consensus('Discovery', 'Prote')
    perform_consensus('Test', 'Prote')

    plot_NMF_components('Discovery', 'Prote')
    plot_NMF_components('Test', 'Prote')

    bootstrap_consensus_stability(
        train_name='Discovery',
        test_name='Test',
        cols=sig_cols_Prote,
        feature_name='Prote',
        n_components=2,
        cluster_num=2,
        n_bootstrap=1000,
        random_state=42
    )





