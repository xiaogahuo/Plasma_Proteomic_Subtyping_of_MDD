from sklearn.cluster import KMeans, AffinityPropagation, MeanShift, SpectralClustering, AgglomerativeClustering, DBSCAN, HDBSCAN, OPTICS, Birch, BisectingKMeans
from sklearn.decomposition import NMF, KernelPCA
from SUtils import *
import numpy as np
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score, jaccard_score
import joblib
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.utils import resample


def k_means(W, n_clusters, algorithm):
    print("**********begin K means**********")
    clustering = KMeans(n_clusters=n_clusters, algorithm=algorithm, random_state=0, n_init="auto").fit(W)
    labels = clustering.labels_
    print(labels)
    print("**********end K means**********")
    silhouette, calinski_harabasz, davies_bouldin = silhouette_score(W, labels), calinski_harabasz_score(W, labels), davies_bouldin_score(W, labels)
    return labels, silhouette, calinski_harabasz, davies_bouldin, clustering


def bisecting_k_means(W, n_clusters, algorithm):
    print("**********begin Bisecting K means**********")
    clustering = BisectingKMeans(n_clusters=n_clusters, algorithm=algorithm, random_state=0).fit(W)
    labels = clustering.labels_
    print(labels)
    print("**********end Bisecting K means**********")
    silhouette, calinski_harabasz, davies_bouldin = silhouette_score(W, labels), calinski_harabasz_score(W, labels), davies_bouldin_score(W, labels)
    return labels, silhouette, calinski_harabasz, davies_bouldin, clustering


def spectral_clustering(W, n_clusters, eigen_solver):
    print("**********begin SpectralClustering**********")
    clustering = SpectralClustering(n_clusters=n_clusters, eigen_solver=eigen_solver, affinity='nearest_neighbors', assign_labels='cluster_qr', random_state=0).fit(W)
    labels = clustering.labels_
    print(labels)
    print("**********end SpectralClustering**********")
    silhouette, calinski_harabasz, davies_bouldin = silhouette_score(W, labels), calinski_harabasz_score(W, labels), davies_bouldin_score(W, labels)
    return labels, silhouette, calinski_harabasz, davies_bouldin


def h_clustering(W, n_clusters, linkage):
    print("**********begin AgglomerativeClustering**********")
    clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage).fit(W)
    labels = clustering.labels_
    print(labels)
    print("**********end AgglomerativeClustering**********")
    silhouette, calinski_harabasz, davies_bouldin = silhouette_score(W, labels), calinski_harabasz_score(W, labels), davies_bouldin_score(W, labels)
    return labels, silhouette, calinski_harabasz, davies_bouldin


def birch_cluster(W, n_clusters):
    print("**********begin Birch**********")
    brc = Birch(n_clusters=n_clusters, threshold=0.1)
    brc.fit(W)
    labels = brc.predict(W)
    print(labels)
    print("**********end Birch**********")
    silhouette, calinski_harabasz, davies_bouldin = silhouette_score(W, labels), calinski_harabasz_score(W, labels), davies_bouldin_score(W, labels)
    return labels, silhouette, calinski_harabasz, davies_bouldin


def perform_cluster(train_name, cols, feature_name):
    """训练侧：在 dataset_name(discovery) 上训练并保存聚类模型"""
    df_MDD = pd.read_excel(data_path + f"{train_name}_MDD.xlsx", sheet_name=0)
    df_MDD = prote_uniprotID_to_Name(df_MDD)
    cluster_name = f"Cluster_{train_name}_{feature_name}"

    if not os.path.exists(result_path + f"{cluster_name}/"):
        os.makedirs(result_path + f"{cluster_name}/")
    model_dir = result_path + f"{cluster_name}/models/"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    X_NMF = df_MDD[cols] # 全为正值，不需要做非负处理
    silhouette_results, calinski_harabasz_results, dbi_results = [], [], []
    for n_components in  range(2, 8):
        model = NMF(n_components=n_components, init='random', random_state=0)  # k为降维后的维度数
        W = model.fit_transform(X_NMF)
        w_df = pd.DataFrame(W, columns=[f"comp_{i}" for i in range(W.shape[1])])
        w_df['ID'] = df_MDD['ID']
        excel_path = result_path + f"{cluster_name}/{train_name}_{n_components}_components_nmf.xlsx"
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            w_df.to_excel(writer, sheet_name='W', index=False)  # 样本 × 组件
        joblib.dump(model, model_dir + f"{train_name}_{n_components}_components_nmf.joblib")

        for cluster_num in range(2, 8):
            print(f"{cluster_name}/{train_name}_{n_components}_components_clustering{cluster_num}")
            kmeans_lloyd_labels, kmeans_lloyd_silhouette, kmeans_lloyd_calinski_harabasz, kmeans_lloyd_DBI, kmeans_clustering_model = k_means(
                W, cluster_num, 'lloyd')
            spectral_arpack_labels, spectral_arpack_silhouette, spectral_arpack_calinski_harabasz, spectral_arpack_DBI = spectral_clustering(
                W, cluster_num, 'arpack')
            hcluster_ward_labels, hcluster_ward_silhouette, hcluster_ward_calinski_harabasz, hcluster_ward_DBI = h_clustering(
                W, cluster_num, 'ward')

            silhouette_results.append({
                "components": n_components,
                "clust_num": cluster_num,
                "kmeans_lloyd": kmeans_lloyd_silhouette,
                "spectral_arpack": spectral_arpack_silhouette,
                "hcluster_ward": hcluster_ward_silhouette
            })
            calinski_harabasz_results.append({
                "components": n_components,
                "clust_num": cluster_num,
                "kmeans_lloyd": kmeans_lloyd_calinski_harabasz,
                "spectral_arpack": spectral_arpack_calinski_harabasz,
                "hcluster_ward": hcluster_ward_calinski_harabasz
            })
            dbi_results.append({
                "components": n_components,
                "clust_num": cluster_num,
                "kmeans_lloyd": kmeans_lloyd_DBI,
                "spectral_arpack": spectral_arpack_DBI,
                "hcluster_ward": hcluster_ward_DBI
            })

            rst_df = pd.DataFrame()
            rst_df['ID'] = df_MDD['ID']
            rst_df['kmeans_lloyd'] = kmeans_lloyd_labels
            rst_df['spectral_arpack'] = spectral_arpack_labels
            rst_df['hcluster_ward'] = hcluster_ward_labels
            print(rst_df.groupby('kmeans_lloyd').size())
            print(rst_df.groupby('spectral_arpack').size())
            print(rst_df.groupby('hcluster_ward').size())
            rst_file = result_path + f"{cluster_name}/{train_name}_{n_components}_components_cluster_rst_{cluster_num}.csv"
            rst_df.to_csv(rst_file, index=None)
            joblib.dump(kmeans_clustering_model, result_path + f"{cluster_name}/{train_name}_{n_components}_components_clustering{cluster_num}_kmeans_lloyd.joblib")

            # 谱/层次聚类无 predict 方法, 保存各簇在 NMF 空间中的质心, 供 Test 用最近质心法打标签
            for name, labels in [('spectral_arpack', spectral_arpack_labels), ('hcluster_ward', hcluster_ward_labels)]:
                centroids = np.array([W[labels == c].mean(axis=0) for c in range(cluster_num)])
                np.save(result_path + f"{cluster_name}/{train_name}_{n_components}_components_clustering_{name}_{cluster_num}_centroids.npy", centroids)

    f_silhouette = pd.DataFrame(silhouette_results)
    f_calinski_harabasz = pd.DataFrame(calinski_harabasz_results)
    f_DBI = pd.DataFrame(dbi_results)
    excel_path = result_path + f"{cluster_name}/{train_name}_Clustering_SI_CH_DBI.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        f_silhouette.to_excel(writer, sheet_name="Silhouette", index=False)
        f_calinski_harabasz.to_excel(writer, sheet_name="Calinski_Harabasz", index=False)
        f_DBI.to_excel(writer, sheet_name="DBI", index=False)


def safe_cluster_metrics(X, labels, cluster_num):
    n_labels  = len(np.unique(labels))
    if n_labels != cluster_num:
        print('safe_cluster_metrics: float(\'nan\'), float(\'nan\'), float(\'nan\')')
        return float("nan"), float("nan"), float("nan")
    return (
        silhouette_score(X, labels),
        calinski_harabasz_score(X, labels),
        davies_bouldin_score(X, labels),
    )


def predict_cluster(train_name, test_name, cols, feature_name):
    """测试侧：用 train_name 训练的模型给 test_name 打聚类标签"""
    print("**********begin predict {} labels with {} models**********".format(test_name, train_name))
    cluster_name = f"Cluster_{train_name}_{feature_name}"
    model_dir = result_path + f"{cluster_name}/models/"

    df_MDD = pd.read_excel(data_path + f"{test_name}_MDD.xlsx", sheet_name=0)
    df_MDD = prote_uniprotID_to_Name(df_MDD)
    X_NMF = df_MDD[cols]
    silhouette_results, calinski_harabasz_results, dbi_results = [], [], []
    for n_components in range(2, 8):
        nmf = joblib.load(model_dir + f"{train_name}_{n_components}_components_nmf.joblib")
        W = nmf.transform(X_NMF)
        w_df = pd.DataFrame(W, columns=[f"comp_{i}" for i in range(W.shape[1])])
        w_df['ID'] = df_MDD['ID']
        excel_path = result_path + f"{cluster_name}/{test_name}_{n_components}_components_nmf.xlsx"
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            w_df.to_excel(writer, sheet_name='W', index=False)  # 样本 × 组件

        for cluster_num in range(2, 8):
            print(f"{cluster_name}/{train_name}_{n_components}_components_clustering{cluster_num}")
            kmeans = joblib.load(result_path + f"{cluster_name}/{train_name}_{n_components}_components_clustering{cluster_num}_kmeans_lloyd.joblib")
            kmeans_labels = kmeans.predict(W)  # KMeans 原生 predict

            centroids_spectral = np.load(result_path + f"{cluster_name}/{train_name}_{n_components}_components_clustering_spectral_arpack_{cluster_num}_centroids.npy")
            centroids_hcluster = np.load(result_path + f"{cluster_name}/{train_name}_{n_components}_components_clustering_hcluster_ward_{cluster_num}_centroids.npy")
            spectral_labels = cdist(W, centroids_spectral).argmin(axis=1)  # 最近质心
            hcluster_labels = cdist(W, centroids_hcluster).argmin(axis=1)  # 最近质心

            kmeans_lloyd_silhouette, kmeans_lloyd_calinski_harabasz, kmeans_lloyd_DBI = safe_cluster_metrics(W, kmeans_labels, cluster_num)
            spectral_arpack_silhouette, spectral_arpack_calinski_harabasz, spectral_arpack_DBI = safe_cluster_metrics(W, spectral_labels, cluster_num)
            hcluster_ward_silhouette, hcluster_ward_calinski_harabasz, hcluster_ward_DBI = safe_cluster_metrics(W, hcluster_labels, cluster_num)
            silhouette_results.append({
                "components": n_components,
                "clust_num": cluster_num,
                "kmeans_lloyd": kmeans_lloyd_silhouette,
                "spectral_arpack": spectral_arpack_silhouette,
                "hcluster_ward": hcluster_ward_silhouette
            })
            calinski_harabasz_results.append({
                "components": n_components,
                "clust_num": cluster_num,
                "kmeans_lloyd": kmeans_lloyd_calinski_harabasz,
                "spectral_arpack": spectral_arpack_calinski_harabasz,
                "hcluster_ward": hcluster_ward_calinski_harabasz
            })
            dbi_results.append({
                "components": n_components,
                "clust_num": cluster_num,
                "kmeans_lloyd": kmeans_lloyd_DBI,
                "spectral_arpack": spectral_arpack_DBI,
                "hcluster_ward": hcluster_ward_DBI
            })

            rst_df = pd.DataFrame()
            rst_df['ID'] = df_MDD['ID']
            rst_df['kmeans_lloyd'] = kmeans_labels
            rst_df['spectral_arpack'] = spectral_labels
            rst_df['hcluster_ward'] = hcluster_labels
            rst_file = result_path + f"{cluster_name}/{test_name}_{n_components}_components_cluster_rst_{cluster_num}.csv"
            rst_df.to_csv(rst_file, index=None)

    f_silhouette = pd.DataFrame(silhouette_results)
    f_calinski_harabasz = pd.DataFrame(calinski_harabasz_results)
    f_DBI = pd.DataFrame(dbi_results)
    excel_path = result_path + f"{cluster_name}/{test_name}_Clustering_SI_CH_DBI.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        f_silhouette.to_excel(writer, sheet_name="Silhouette", index=False)
        f_calinski_harabasz.to_excel(writer, sheet_name="Calinski_Harabasz", index=False)
        f_DBI.to_excel(writer, sheet_name="DBI", index=False)
    print("**********{} labels saved**********".format(test_name))


def _fit_bootstrap_cluster(W_b, method, cluster_num):
    """在 bootstrap 子样本上重新拟合指定聚类方法。"""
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


def hungarian_align(ref_labels, new_labels):
    """把 new_labels 的簇编号按匈牙利算法对齐到 ref_labels（簇编号本身无意义）。"""
    ref = np.asarray(ref_labels)
    new = np.asarray(new_labels)
    n = int(max(ref.max(), new.max())) + 1
    conf = np.zeros((n, n), dtype=int)
    for r, c in zip(ref, new):
        conf[r, c] += 1
    row, col = linear_sum_assignment(-conf)
    mapping = {int(col[i]): int(row[i]) for i in range(len(row))}
    return np.array([mapping.get(int(l), int(l)) for l in new])


def _softmax_confidence(distances):
    """距离 → softmax 概率（距离越小置信度越高）。"""
    e = np.exp(-distances)
    return e / e.sum(axis=1, keepdims=True)


def bootstrap_stability_and_projection(train_name, test_name, cols, feature_name,
                                       n_bootstrap=50, random_state=42,
                                       methods=('kmeans_lloyd', 'spectral_arpack', 'hcluster_ward')):
    """
    固定 NMF 投影（W_train / W_test），在 bootstrap 子样本上重复聚类，汇总：
      1) bootstrap 稳定性：mean/std ARI、mean/std Jaccard（匈牙利对齐后的宏平均）
      2) 个体归属稳定率：每个样本在多次 bootstrap 中与原始标签一致的比例
      3) 测试集亚型人数：每个 sub-cluster 人数 + 平均最小质心距离
      4) 分配置信度/距离：测试集每个样本的最近质心距离、相对间隔 gap、softmax 置信度

    产出：
      {result}/{Cluster_<train>_<feature>}/stability/
          {train}_{k}comp_{c}clust_{method}_individual_stability.csv
          {test}_{k}comp_{c}clust_{method}_assignment.csv
      {train}_{test}_stability_summary.xlsx   (Stability / Test_subtype_summary / Individual_stability 三张表)
    """
    print(f"**********begin bootstrap stability {train_name} -> {test_name}**********")
    cluster_name = f"Cluster_{train_name}_{feature_name}"
    base_dir = result_path + f"{cluster_name}/"
    stab_dir = base_dir + "stability/"
    os.makedirs(stab_dir, exist_ok=True)
    model_dir = base_dir + "models/"

    df_train = prote_uniprotID_to_Name(pd.read_excel(data_path + f"{train_name}_MDD.xlsx", sheet_name=0))
    df_test = prote_uniprotID_to_Name(pd.read_excel(data_path + f"{test_name}_MDD.xlsx", sheet_name=0))
    X_train, X_test = df_train[cols].values, df_test[cols].values

    stability_rows, test_summary_rows, indiv_rows = [], [], []
    n_components, cluster_num = 2, 2

    nmf_path = model_dir + f"{train_name}_{n_components}_components_nmf.joblib"
    nmf = joblib.load(nmf_path)
    W_train = nmf.transform(X_train)
    W_test = nmf.transform(X_test)
    n_samples = W_train.shape[0]

    rst_file = base_dir + f"{train_name}_{n_components}_components_cluster_rst_{cluster_num}.csv"
    df_rst = pd.read_csv(rst_file)

    # 载入测试集预测结果（由 predict_cluster 产出）
    test_rst_file = base_dir + f"{test_name}_{n_components}_components_cluster_rst_{cluster_num}.csv"
    df_test_rst = pd.read_csv(test_rst_file) if os.path.exists(test_rst_file) else None

    for method in methods:
        if method not in df_rst.columns:
            continue
        orig_labels = df_rst[method].values

        # ---------- bootstrap 稳定性 + 个体稳定率 ----------
        sample_votes = [[] for _ in range(n_samples)]   # 每次采样的对齐标签
        ari_list, jac_list = [], []

        for b in range(n_bootstrap):
            idx = resample(np.arange(n_samples), replace=True,
                           n_samples=n_samples, random_state=random_state + b)
            uniq, counts = np.unique(idx, return_counts=True)
            W_b = W_train[uniq]

            lb_b = _fit_bootstrap_cluster(W_b, method, cluster_num)
            if lb_b is None or len(np.unique(lb_b)) < 2:
                continue

            aligned = hungarian_align(orig_labels[uniq], lb_b)
            ari_list.append(adjusted_rand_score(orig_labels[uniq], lb_b))
            jac_list.append(jaccard_score(orig_labels[uniq], aligned, average='macro'))

            # 按出现次数投票（重复采样样本权重放大）
            for u, lab, cnt in zip(uniq, aligned, counts):
                sample_votes[u].extend([int(lab)] * int(cnt))

        indiv_stability = np.full(n_samples, np.nan)
        for i in range(n_samples):
            if sample_votes[i]:
                arr = np.array(sample_votes[i])
                indiv_stability[i] = float(np.mean(arr == orig_labels[i]))

        stability_rows.append({
            "components": n_components,
            "clust_num": cluster_num,
            "method": method,
            "n_bootstrap_valid": len(ari_list),
            "mean_ARI": float(np.nanmean(ari_list)) if ari_list else np.nan,
            "std_ARI": float(np.nanstd(ari_list)) if ari_list else np.nan,
            "mean_Jaccard": float(np.nanmean(jac_list)) if jac_list else np.nan,
            "std_Jaccard": float(np.nanstd(jac_list)) if jac_list else np.nan,
            "mean_individual_stability": float(np.nanmean(indiv_stability)),
            "median_individual_stability": float(np.nanmedian(indiv_stability)),
            "min_individual_stability": float(np.nanmin(indiv_stability)),
        })

        df_indiv = pd.DataFrame({
            "ID": df_train['ID'].values,
            "orig_label": orig_labels,
            "individual_stability": indiv_stability,
        })
        df_indiv.to_csv(
            stab_dir + f"{train_name}_{n_components}comp_{cluster_num}clust_{method}_individual_stability.csv",
            index=False,
        )
        df_indiv.insert(0, "components", n_components)
        df_indiv.insert(1, "clust_num", cluster_num)
        df_indiv.insert(2, "method", method)
        indiv_rows.append(df_indiv)

        # ---------- (3)(4) 测试集亚型人数 + 置信度/距离 ----------
        if df_test_rst is None or method not in df_test_rst.columns:
            continue
        test_labels = df_test_rst[method].values

        # 训练侧质心
        if method == 'kmeans_lloyd':
            km_path = base_dir + f"{train_name}_{n_components}_components_clustering{cluster_num}_kmeans_lloyd.joblib"
            if not os.path.exists(km_path):
                continue
            km = joblib.load(km_path)
            train_centroids = km.cluster_centers_
            distances = km.transform(W_test)
        else:
            c_path = base_dir + f"{train_name}_{n_components}_components_clustering_{method}_{cluster_num}_centroids.npy"
            if not os.path.exists(c_path):
                continue
            train_centroids = np.load(c_path)
            distances = cdist(W_test, train_centroids)

        probs = _softmax_confidence(distances)              # softmax 置信度
        min_dist = distances.min(axis=1)                    # 最近质心距离
        sorted_d = np.sort(distances, axis=1)
        gap = (sorted_d[:, 1] - sorted_d[:, 0]) / (sorted_d[:, 1] + 1e-12)  # 相对间隔
        conf = probs[np.arange(len(test_labels)), test_labels]

        for c in range(cluster_num):
            mask = (test_labels == c)
            n_c = int(mask.sum())
            test_summary_rows.append({
                "components": n_components,
                "clust_num": cluster_num,
                "method": method,
                "subtype": c,
                "n_test": n_c,
                "mean_min_dist": float(np.mean(min_dist[mask])) if n_c > 0 else np.nan,
                "mean_confidence": float(np.mean(conf[mask])) if n_c > 0 else np.nan,
                "mean_gap": float(np.mean(gap[mask])) if n_c > 0 else np.nan,
            })

        df_assign = pd.DataFrame({
            "ID": df_test['ID'].values,
            "label": test_labels,
            "min_dist": min_dist,
            "confidence": conf,
            "gap": gap,
        })
        df_assign.to_csv(
            stab_dir + f"{test_name}_{n_components}comp_{cluster_num}clust_{method}_assignment.csv",
            index=False,
        )

    # ---------- 汇总写出 Excel ----------
    df_stab = pd.DataFrame(stability_rows)
    df_test = pd.DataFrame(test_summary_rows)
    df_indiv_all = pd.concat(indiv_rows, ignore_index=True) if indiv_rows else pd.DataFrame()

    excel_path = base_dir + f"{train_name}_{test_name}_stability_summary.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df_stab.to_excel(writer, sheet_name="Stability", index=False)
        df_test.to_excel(writer, sheet_name="Test_subtype_summary", index=False)
        if not df_indiv_all.empty:
            df_indiv_all.to_excel(writer, sheet_name="Individual_stability", index=False)

    print(f"**********stability summary saved to {excel_path}**********")
    return df_stab, df_test, df_indiv_all


if __name__ == '__main__':
    perform_cluster('Discovery', sig_cols_Prote, 'Prote')
    predict_cluster('Discovery', 'Test', sig_cols_Prote, 'Prote')

    # 固定投影 + bootstrap 稳定性 + 亚型人数 + 置信度汇总
    bootstrap_stability_and_projection(
        train_name='Discovery',
        test_name='Test',
        cols=sig_cols_Prote,
        feature_name='Prote',
        n_bootstrap=1000,  # 视数据规模与耗时调整
        random_state=42,
        methods=('kmeans_lloyd', 'spectral_arpack', 'hcluster_ward'),
    )
