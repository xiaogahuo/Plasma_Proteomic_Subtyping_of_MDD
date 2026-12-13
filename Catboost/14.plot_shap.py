import shap
import matplotlib.pyplot as plt
from SUtils import *

def ensure_img_dir(cols_name, n_components, dataset):
    d = result_path + "image_{}_{}components_{}/".format(cols_name, n_components, dataset)
    if not os.path.exists(d):
        os.makedirs(d)
    return d


def get_topN_reason(cols_name, n_components, dataset, feature_importance, cols, d_type, top_num=500):
    # 输出特征重要性值(mean|SHAP|)最高的N个特征
    feature_importance_dict = dict(zip(cols, feature_importance))
    new_dict = dict(sorted(feature_importance_dict.items(), key=lambda e: e[1], reverse=True))
    f = open(result_path + "image_{}_{}components_{}/{}_{}_{}_SHAP.csv".format(cols_name, n_components, dataset, cols_name, dataset, d_type), "w")
    print("key,value", file=f)
    for k, v in new_dict.items():
        if top_num > 0:
            print("{},{}".format(k, v), file=f)
            top_num -= 1
        else:
            break


def plot_shap(cols_name, n_components, dataset, d_type):
    feature_name = "Prote"
    cols= SHAP_PANELS[cols_name]
    base = data_path + "cross_valid/{}_{}_components/{}/".format(feature_name, n_components, dataset)
    if d_type == 'train':
        X = pd.read_csv(base + "full_train.csv")[cols]   # Discovery 全集
        shap_values = np.load(result_path + "Catboost_{}_{}components_{}/{}_full_shap.npy".format(cols_name, n_components, dataset, dataset))
    else:
        X = pd.read_csv(base + "test.csv")[cols]          # Test 集
        shap_values = np.load(result_path + "Catboost_{}_{}components_{}/{}_test_shap.npy".format(cols_name, n_components, dataset, dataset))
    print("exp: {}_{}: X_{} shape: {}, shap_values: {}".format(cols_name, dataset, d_type, X.shape, shap_values.shape))

    plt.figure(figsize=(20, 8), dpi=720)
    plt.subplot(1, 2, 1)
    shap.plots.violin(shap_values, features=X, feature_names=cols, plot_type="layered_violin", show=False, max_display=20)
    plt.xlabel('SHAP value')
    plt.subplot(1, 2, 2)
    shap.summary_plot(shap_values, X, plot_type="bar", show=False, max_display=20)
    plt.xlabel('Mean(|SHAP|)')
    out_dir = ensure_img_dir(cols_name, n_components, dataset)
    plt.savefig(out_dir + "{}_{}_{}_SHAP.png".format(cols_name, dataset, d_type), dpi=720)
    plt.clf()  # CLEAR FIGURE

    # Feature 重要性导出
    feature_importance = np.absolute(shap_values).mean(axis=0)
    get_topN_reason(cols_name, n_components, dataset, feature_importance, cols, d_type, top_num=len(cols))


if __name__ == '__main__':
    for cols_name in ['sig_Protes', 'Top3', 'Top5', 'Top6', 'Top10']:
        for dataset in ['0_VS_12', '0_VS_1', '0_VS_2', '1_VS_2']:
            for d_type in ['train', 'test']:
                plot_shap(cols_name, 2, dataset, d_type)
