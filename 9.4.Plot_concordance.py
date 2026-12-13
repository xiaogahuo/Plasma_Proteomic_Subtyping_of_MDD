# -*- coding: utf-8 -*-
"""
Cross-cohort concordance of protein effect profiles

画三张子图（A/B/C）：
  A  Subtype 1 vs HC
  B  Subtype 2 vs HC
  C  Subtype 1 vs Subtype 2

横轴 = Discovery cohort adjusted effect (β)
纵轴 = Test cohort adjusted effect (β)

β = 每个蛋白做 OLS 回归  protein ~ C(final_cluster) + age + C(sex) + BMI (HC3) 中
    C(final_cluster)[T.comp] 的系数，即校正年龄/性别/BMI 后的亚型效应。

用法：
  python 9.4.py            # 一次生成 N_COMPONENTS_LIST 里所有通道数各一张图
  python 9.4.py --nc 2     # 只画指定通道数的一张
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, linregress
from SUtils import *

SUBPLOT_LETTERS = ['A', 'B', 'C']

# 配色：方向一致 = 浅蓝；方向不一致 = 浅橘橙
COLOR_CONCORDANT = '#80b1d3'
COLOR_DISCORDANT = '#fdb462'
COLOR_FIT = '#1f3b73'   # 拟合线深蓝


def load_base_data(exp):
    """读取某个 cohort 的 HC/MDD 原始数据（只读一次，供所有通道数复用）"""
    df_HC = pd.read_excel(data_path + f"{exp}_HC.xlsx", sheet_name=0)
    df_MDD = pd.read_excel(data_path + f"{exp}_MDD.xlsx", sheet_name=0)
    df_HC['final_cluster'] = 0
    df_HC = prote_uniprotID_to_Name(df_HC)
    df_MDD = prote_uniprotID_to_Name(df_MDD)
    print(df_MDD.columns.tolist(), len(df_MDD.columns.tolist()))
    df_HC = df_HC.loc[:, ~df_HC.columns.duplicated(keep='first')]
    df_MDD = df_MDD.loc[:, ~df_MDD.columns.duplicated(keep='first')]
    print(df_MDD.columns.tolist(), len(df_MDD.columns.tolist()))
    return df_HC, df_MDD


def attach_cluster(df_MDD, exp, n_components):
    """给 MDD 表 merge 该通道数的 final_cluster"""
    cluster_name = "Cluster_Discovery_Prote"
    cluster_num = 2
    df_Y = pd.read_csv(
        result_path + f"{cluster_name}/{exp}_{n_components}_components_cluster_rst_{cluster_num}.csv",
        low_memory=False, usecols=['ID', 'final_cluster'],
    )
    return pd.merge(df_MDD, df_Y, how='inner', on='ID', sort=True)


def compute_beta(df, proteins, base, comp):
    """在 df 上做 base vs comp 比较，逐个蛋白拟合 OLS，返回 β 与 p 值 Series"""
    sub = df[df['final_cluster'].isin([base, comp])].copy()
    sub['final_cluster'] = pd.Categorical(sub['final_cluster'], categories=[base, comp])
    sub['sex'] = pd.Categorical(sub['sex'], categories=[0, 1])
    coef_name = f"C(final_cluster)[T.{comp}]"

    betas, pvals = [], []
    for i, p in enumerate(proteins):
        if (i + 1) % 200 == 0:
            print(f"    ... {i + 1}/{len(proteins)} 蛋白")
        try:
            model = smf.ols(f"{p} ~ C(final_cluster) + age + C(sex) + BMI", data=sub).fit(cov_type="HC3")
            betas.append(model.params.get(coef_name, np.nan))
            pvals.append(model.pvalues.get(coef_name, np.nan))
        except Exception:
            print("beta NA: ", p)
            betas.append(np.nan)
            pvals.append(np.nan)
    return pd.Series(betas, index=proteins), pd.Series(pvals, index=proteins)


def spearman_with_ci(x, y):
    """Spearman ρ 及其 95% 置信区间（Fisher z 变换）"""
    rho, _ = spearmanr(x, y)
    n = len(x)
    z = np.arctanh(float(np.clip(rho, -0.999999, 0.999999)))
    se = 1.0 / np.sqrt(n - 3)
    ci_low = float(np.tanh(z - 1.96 * se))
    ci_high = float(np.tanh(z + 1.96 * se))
    return rho, ci_low, ci_high


def plot_concordance(df_disc, df_test, proteins, n_components, panel):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, (base, comp, title), letter in zip(axes, COMPARISONS, SUBPLOT_LETTERS):
        print(f"[INFO] 计算 {letter} {title} (base={base}, comp={comp}) ...")
        beta_disc, _ = compute_beta(df_disc, proteins, base, comp)
        beta_test, _ = compute_beta(df_test, proteins, base, comp)

        data = pd.DataFrame({'beta_disc': beta_disc, 'beta_test': beta_test}).dropna()
        x = data['beta_disc'].values
        y = data['beta_test'].values
        idx = data.index.values

        # 方向是否一致（同时>0 或 同时<0 为一致）
        concordant = ((x > 0) & (y > 0)) | ((x < 0) & (y < 0))

        f_results = pd.DataFrame({
            'protein': idx,
            'beta_disc': x,
            'beta_test': y,
            'concordant': concordant,
        })
        excel_path = result_path + f"Cross_cohort_concordance_{n_components}components.xlsx"
        if not os.path.exists(excel_path):
            pd.DataFrame().to_excel(excel_path, engine="openpyxl", index=False)
        with pd.ExcelWriter(excel_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
            f_results.to_excel(writer, sheet_name=title, index=False)

        # 坐标轴范围（自适应，含原点，x/y 同尺度）
        lo = min(x.min(), y.min(), 0.0)
        hi = max(x.max(), y.max(), 0.0)
        pad = (hi - lo) * 0.05
        ax_lo, ax_hi = lo - pad, hi + pad
        ax.set_xlim(ax_lo, ax_hi)
        ax.set_ylim(ax_lo, ax_hi)

        # 1. 网格（最底层）+ 0 基线（灰色实线）
        ax.grid(True, color='#e0e0e0', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.axhline(0, color='gray', linewidth=0.8, zorder=1)
        ax.axvline(0, color='gray', linewidth=0.8, zorder=1)

        # 2. y=x 浅灰虚线（散点下层，铺满整个坐标轴）
        ax.plot([ax_lo, ax_hi], [ax_lo, ax_hi], linestyle='--', color='#cccccc',
                linewidth=1, zorder=1)

        # 3. 散点（实心无描边、小尺寸、低透明度）
        ax.scatter(x[concordant], y[concordant], s=12, c=COLOR_CONCORDANT, alpha=0.5,
                   edgecolor='none', zorder=2)
        ax.scatter(x[~concordant], y[~concordant], s=12, c=COLOR_DISCORDANT, alpha=0.5,
                   edgecolor='none', zorder=2)

        # 4. 拟合线：深蓝实线（散点上层，铺满左右边界）
        lin = linregress(x, y)
        y_left = lin.intercept + lin.slope * ax_lo
        y_right = lin.intercept + lin.slope * ax_hi
        ax.plot([ax_lo, ax_hi], [y_left, y_right], color=COLOR_FIT, linewidth=1.5, zorder=4)

        # 5. 红点 + 标名：仅对指定基因列表叠加标记（略大于普通散点）
        is_panel = np.isin(idx, panel)
        ax.scatter(x[is_panel], y[is_panel], s=40, c='red', edgecolor='none', zorder=6)
        for g in panel:
            if g in data.index:
                xi = data.loc[g, 'beta_disc']
                yi = data.loc[g, 'beta_test']
                ax.annotate(g, (xi, yi), textcoords="offset points", xytext=(6, 6),
                            fontsize=8, color='red', zorder=7)

        # 6. 左上角文本框（紧凑、细灰边、白底）
        rho, ci_low, ci_high = spearman_with_ci(x, y)
        dir_conc = concordant.sum() / len(x)
        ax.text(0.03, 0.97,
                f"Spearman ρ = {rho:.3f} (95% CI {ci_low:.3f}–{ci_high:.3f})\n"
                f"Direction concordance = {dir_conc:.2%}",
                transform=ax.transAxes, va='top', ha='left', fontsize=8,
                bbox=dict(facecolor='white', edgecolor='gray', linewidth=0.5,
                          boxstyle='round,pad=0.2'))

        # 7. 子图标题（A/B/C 字母加粗）与轴标签
        ax.set_title(f"$\\mathbf{{{letter}}}$ {title}", fontsize=11)
        ax.set_xlabel("Discovery cohort adjusted effect (β)")
        ax.set_ylabel("Test cohort adjusted effect (β)")

    # 8. 整图底部居中共享图例（只两项）
    fig.suptitle("Cross-cohort concordance of protein effect profiles", fontsize=13)
    handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=COLOR_CONCORDANT,
               markersize=8, label='Concordant direction'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=COLOR_DISCORDANT,
               markersize=8, label='Discordant direction'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=9,
               frameon=True, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])

    out_file = result_path + f"Cross_cohort_concordance_{n_components}components.png"
    fig.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("已保存:", out_file)




def plot(n_components_list):
    df_HC_disc, df_MDD_disc = load_base_data('Discovery')
    df_HC_test, df_MDD_test = load_base_data('Test')

    print(f"[INFO] 纳入蛋白数: {len(sig_cols_Prote)}")

    panel = SHAP_PANELS["Top10"]
    for n_components in n_components_list:
        print(f"[INFO] 画 n_components = {n_components} ...")
        df_disc = pd.concat([attach_cluster(df_MDD_disc, 'Discovery', n_components), df_HC_disc], ignore_index=True)
        df_test = pd.concat([attach_cluster(df_MDD_test, 'Test', n_components), df_HC_test], ignore_index=True)
        df_disc = df_disc[sig_cols_Prote + ['final_cluster', 'age', 'sex', 'BMI']]
        df_test = df_test[sig_cols_Prote + ['final_cluster', 'age', 'sex', 'BMI']]
        plot_concordance(df_disc, df_test, sig_cols_Prote, n_components, panel)


if __name__ == '__main__':
    print("Running Cross-cohort concordance for n_components = 2")
    plot([2])
