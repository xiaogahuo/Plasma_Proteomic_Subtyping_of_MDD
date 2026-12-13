import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from SUtils import *
import SUtils


def ThreeD_Plot(df, cols, name):
    X = df[cols]
    y = df['GROUP']

    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(X)

    # 创建 3D 散点图
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制 'HC' 组的散点图
    HC_data = pca_result[y == SUtils.HC]
    ax.scatter(HC_data[:, 1], HC_data[:, 2], HC_data[:, 0], c='green', label='HC', s=36)

    # 绘制 'MDD' 组的散点图
    MDD_data = pca_result[y == SUtils.MDD]
    ax.scatter(MDD_data[:, 1], MDD_data[:, 2], MDD_data[:, 0], c='red', label='MDD', s=36)

    # 设置轴标签
    # ax.set_xlabel('PC1')
    # ax.set_ylabel('PC2')
    # ax.set_zlabel('PC3')
    ax.set_box_aspect([1, 1, 1])  # 按照 x, y, z 轴的比例设置宽高比

    # 设置标题
    ax.set_title('3D PCA between HC and MDD')
    # 添加图例
    ax.legend(loc='upper right')

    plt.savefig(result_path + "3D_{}.png".format(name), bbox_inches='tight')
    plt.show()
    plt.clf()
    plt.close()

if __name__ == '__main__':
    df_Discovery, df_Test = pd.read_excel(data_path + "Discovery.xlsx", sheet_name=0), pd.read_excel(data_path + "Test.xlsx", sheet_name=0)

    ThreeD_Plot(df_Discovery, sig_cols_Prote, 'PCA_Prote_Discovery')
    ThreeD_Plot(df_Discovery, sig_cols_Metabolism, 'PCA_Metabolism_Discovery')
    ThreeD_Plot(df_Test, sig_cols_Prote, 'PCA_Prote_Test')
    ThreeD_Plot(df_Test, sig_cols_Metabolism, 'PCA_Metabolism_Test')

