import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.manifold import TSNE
import umap
from SUtils import *


def show_tsne_umap(dataset_name):
    df_MDD = pd.read_excel(data_path + f"MDD_{dataset_name}.xlsx", sheet_name=0)
    print("df_MDD Number: {}".format(df_MDD.shape[0]))
    cluster_name = f"Cluster_{dataset_name}"

    X = df_MDD[cols_Prote_sig + cols_Metabolism_sig]
    for n_components in range(2, 9):
        for cluster_num in range(2, 9):
            # 加载数据集
            rst_file = result_path + "{}/{}_components_cluster_rst_{}.csv".format(cluster_name, n_components, cluster_num)
            img_file = result_path + "{}/{}_components_cluster_tsne_umap_{}.png".format(cluster_name, n_components, cluster_num)
            df_Y = pd.read_csv(rst_file)
            y = df_Y['final_cluster']

            # UMAP降维
            umap_reducer = umap.UMAP(random_state=42)
            X_umap = umap_reducer.fit_transform(X)

            # t-SNE降维
            tsne_reducer = TSNE(random_state=42)
            X_tsne = tsne_reducer.fit_transform(X)

            colors = ["#FDAE61", "#ABDDA4", "#D7191C"]
            cmap = ListedColormap(colors)

            # 绘制UMAP结果
            plt.figure(figsize=(12, 6))
            plt.subplot(121)
            plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y, cmap=cmap, s=40, edgecolor='green', linewidth=0.8)
            # plt.colorbar()
            plt.title('UMAP')

            # 绘制t-SNE结果
            plt.subplot(122)
            plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap=cmap, s=40, edgecolor='green', linewidth=0.8)
            # plt.colorbar()
            plt.title('t-SNE')

            plt.savefig(img_file)
            plt.show()
            plt.clf()

if __name__ == '__main__':
    show_tsne_umap('2026')
    show_tsne_umap('2024')