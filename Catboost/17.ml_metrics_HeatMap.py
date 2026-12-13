from SUtils import *
from matplotlib.colors import Normalize, LinearSegmentedColormap

df = pd.read_excel(result_path+"ML_Metrics_Format.xlsx", sheet_name=0, index_col='cols_name')

# 定义行和列的顺序
dataset_order = ['Subtype1 vs Subtype2', 'HC vs Subtype1', 'HC vs Subtype2', 'HC vs MDD']
feature_order = ['ALL', 'Top3', 'Top5', 'Top6', 'Top10']
metrics_order = ['AUC', 'AUPRC', 'Macro_F1', 'Sens', 'Spec', 'BAcc']

fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(7, 11),
                         gridspec_kw={'wspace': 0.02, 'hspace': 0.1},
                         sharey='row')

nature_red_cmap = LinearSegmentedColormap.from_list(
    'nature_red',
    ['#FFF5F0', '#FEE0D2', '#FC9272', '#DE2D26']
)

for i, dataset in enumerate(dataset_order):
    for j, split in enumerate(['Discovery', 'Test']):
        ax = axes[i, j]

        # 提取当前子图的数据
        subset = df[(df['dataset'] == dataset) & (df['split'] == split)][metrics_order]
        subset = subset.reindex(feature_order)
        annot_data = subset.map(lambda x: f"{x:.3f}")

        # square=True 保证每个框是正方形
        sns.heatmap(subset,
                    ax=ax,
                    cmap=nature_red_cmap,
                    annot=annot_data,
                    fmt='',
                    vmin=0, vmax=1,
                    square=True,
                    cbar=False,  # 取消每个子图自带的colorbar
                    linewidths=1,
                    linecolor='white',
                    # annot_kws={"size": 8, "weight": "bold"})
                    annot_kws={"size": 8, "weight": "bold", "color": "white"})

        if i == 0:
            ax.xaxis.tick_top()
            ax.set_xticklabels(metrics_order, rotation=30, fontsize=11)
        else:
            ax.set_xticks([])
        ax.set_xlabel('')

        # 设置Y轴标签
        if j == 0:
            ax.set_yticklabels(subset.index, rotation=0, fontsize=11)
        else:
            ax.tick_params(left=False, labelleft=False)
        ax.set_ylabel('')

        # 设置顶部标题
        if i == 0:
            title_text = "Discovery cohort" if split == 'Discovery' else "Test cohort"
            ax.set_title(title_text, fontsize=14, pad=10, weight='bold')

        # 每行的左侧行标题
        if j == 0:
            # 添加左侧行组名称 (位于坐标系外)
            ax.text(-0.20, 0.5, dataset, transform=ax.transAxes,
                    fontsize=13, weight='bold', va='center', ha='right', rotation=0)

# 5. 添加全局 Colorbar
# 创建一个隐藏的轴用于放置 colorbar
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# 设置 colorbar 的位置 [x, y, width, height]
cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
norm = Normalize(vmin=0, vmax=1)
sm = plt.cm.ScalarMappable(cmap=nature_red_cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_ticks([0, 0.5, 1.0])
cbar.ax.tick_params(labelsize=12)

# 调整布局，给 colorbar 留出空间
plt.subplots_adjust(right=0.9, bottom=0.05, top=0.9, wspace=0.02)

plt.savefig(result_path+"ml_metrics_heatmap.png", dpi=300, bbox_inches='tight')

# plt.show()