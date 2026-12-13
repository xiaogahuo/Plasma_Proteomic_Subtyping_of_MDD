from SUtils import *


def heatmap_plot_clust(dataset_name, n_components, clust_num):
    df_MDD = pd.read_excel(data_path + f"MDD_{dataset_name}.xlsx", sheet_name=0, usecols=['ID']+cols_Prote_sig + cols_Metabolism_sig)
    cluster_name = f"Cluster_{dataset_name}"
    df_Y = pd.read_csv(result_path + "{}/{}_components_cluster_rst_{}.csv".format(cluster_name, n_components, clust_num), low_memory=False, usecols=['ID', 'final_cluster'])
    df_MDD = pd.merge(df_MDD, df_Y, how='inner', on='ID', sort=True, suffixes=('_x', '_y'), copy=True, indicator=False)

    df_HC = pd.read_excel(data_path + f"HC_{dataset_name}.xlsx", sheet_name=0, usecols=['ID']+cols_Prote_sig + cols_Metabolism_sig)
    df_HC['final_cluster'] = 0

    df = pd.concat([df_MDD, df_HC], axis=0)
    print("df final Number: {}".format(df.shape[0]))

    df = df[['final_cluster'] + cols_Prote_sig + cols_Metabolism_sig]
    for col in df.columns.tolist():
        df[col] = (df[col] - df[col].mean()) / df[col].std()
    df = df.sort_values(by='final_cluster')
    # 设置索引并选择值
    heatmap_data = df.T
    plt.figure(figsize=(9, 20))  # 设置宽度为30，高度为6
    sns.heatmap(heatmap_data, annot=False, cmap='RdBu_r', center=0, vmin=-2.5, vmax=2.5)
    plt.xticks([], [])
    # plt.title('Heatmap by Feature Order')
    plt.ylabel('Features')
    plt.savefig(result_path + "{}/{}_Heatmap_clust{}.png".format(cluster_name, n_components, clust_num), dpi=720)
    plt.show()
    plt.clf()


def heatmap_plot(dataset_name, width, height):
    df = pd.read_excel(data_path + f"ALL_{dataset_name}.xlsx", sheet_name=0)
    cluster_name = f"Cluster_{dataset_name}"
    print("df final Number: {}".format(df.shape[0]))
    df = df[["GROUP"]+cols_Prote_sig + cols_Metabolism_sig]
    df['GROUP'] = df['GROUP'].map({'HC': 0, 'MDD': 1})
    for col in df.columns.tolist():
        df[col] = (df[col] - df[col].mean()) / df[col].std()
    df = df.sort_values(by='GROUP')
    # 设置索引并选择值
    heatmap_data = df.T
    plt.figure(figsize=(width, height))  # 设置宽度为12，高度为20
    sns.heatmap(heatmap_data, annot=False, cbar=False, cmap='RdBu_r', center=0, vmin=-2.5, vmax=2.5)
    plt.xticks([], [])
    # plt.title('Heatmap by Feature Order')
    plt.ylabel('Features')
    plt.savefig(result_path + "{}_Heatmap_Sample.png".format(cluster_name), dpi=720)
    plt.show()
    plt.clf()


if __name__ == '__main__':
    for n_components in range(2, 9):
        for cluster_num in range(2, 9):
            heatmap_plot_clust('2026', n_components, cluster_num)
            heatmap_plot_clust('2024', n_components, cluster_num)

    heatmap_plot('2026', 12, 24)
    heatmap_plot('2024', 12, 24)

