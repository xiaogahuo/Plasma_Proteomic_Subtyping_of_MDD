import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import ptitprince as pt
from SUtils import *


PATHWAYS = {
    "Platelet_activation": ['ITGB3','RAP1B','MYL12B','TLN1','ITGA2B','GP1BB','GP9','FERMT3','ACTB','GP5','ITGB1'],
    "Integrin_adhesion": [ 'ITGB3','ILK','ITGA2B','ZYX','ITGA6','ITGB1'],
    "Proteasome": ['PSMA1','PSMA2','PSMA4','PSMA5','PSMA6','PSMA7','PSMB1','PSMB2','PSMB3','PSMB4','PSMB6','PSMC1','PSMC6']
}


def calculate_hc_reference_z(data, protein_columns, group_column="final_cluster",  hc_label=0):
    """
    使用本队列HC均值和标准差计算所有受试者的蛋白Z值。
    """

    hc = data.loc[data[group_column] == hc_label, protein_columns]

    hc_mean = hc.mean(axis=0, skipna=True)
    hc_sd = hc.std(axis=0, ddof=1, skipna=True)

    # 去除HC中标准差为0或无法估计的蛋白
    valid_proteins = [
        protein for protein in protein_columns
        if pd.notna(hc_sd[protein]) and hc_sd[protein] > 0
    ]

    z_data = (
        data[valid_proteins] - hc_mean[valid_proteins]
    ) / hc_sd[valid_proteins]
    return z_data, hc_mean, hc_sd, valid_proteins


def calculate_pathway_scores(z_data,  pathways,  minimum_coverage=0.70):
    """
    对通路内蛋白Z值取平均。
    要求每名受试者至少具有70%的通路蛋白数据。
    """

    pathway_scores = pd.DataFrame(index=z_data.index)
    pathway_information = []

    for pathway_name, requested_proteins in pathways.items():
        available = [
            protein for protein in requested_proteins
            if protein in z_data.columns
        ]

        if len(available) < 3:
            print(
                f"{pathway_name}只有{len(available)}个可用蛋白，"
                "不建议计算评分。"
            )
            continue

        number_available = z_data[available].notna().sum(axis=1)
        required_number = int(np.ceil(len(available) * minimum_coverage))

        score = z_data[available].mean(axis=1, skipna=True)
        score[number_available < required_number] = np.nan

        pathway_scores[pathway_name] = score
        pathway_information.append({
            "Pathway": pathway_name,
            "Requested_number": len(requested_proteins),
            "Available_number": len(available),
            "Required_per_subject": required_number,
            "Proteins_used": ";".join(available)
        })

    pathway_information = pd.DataFrame(pathway_information)
    return pathway_scores, pathway_information


def run_pathway_analysis(data, pathways):
    requested_proteins = sorted(
        set(
            protein
            for protein_list in pathways.values()
            for protein in protein_list
        )
    )

    existing_proteins = [
        protein for protein in requested_proteins
        if protein in data.columns
    ]

    z_data, hc_mean, hc_sd, valid_proteins = calculate_hc_reference_z(
        data=data,
        protein_columns=existing_proteins,
        group_column="final_cluster",
        hc_label=0
    )

    pathway_scores, pathway_information = calculate_pathway_scores(
        z_data=z_data,
        pathways=pathways,
        minimum_coverage=0.70
    )

    result = pd.concat(
        [
            data[["ID", "final_cluster", "age", "sex", "BMI"]].copy(),
            pathway_scores
        ],
        axis=1
    )

    reference_parameters = pd.DataFrame({
        "Protein": valid_proteins,
        "HC_mean": hc_mean[valid_proteins].values,
        "HC_SD": hc_sd[valid_proteins].values
    })
    return result, z_data, pathway_information, reference_parameters


def adjusted_group_comparison(score_data, score_name):
    analysis_data = score_data[
        [
            score_name,
            "final_cluster",
            "age",
            "sex",
            "BMI"
        ]
    ].dropna()

    # HC设为参照组
    analysis_data["final_cluster"] = pd.Categorical(
        analysis_data["final_cluster"],
        categories=[0, 1, 2]
    )

    model = smf.ols(f"{score_name} ~ C(final_cluster) + age + C(sex) + BMI",
        data=analysis_data).fit(cov_type="HC3")
    return model


def cal_pathway_score(exp, feature_name, n_components):
    cluster_name = f"Cluster_Discovery_{feature_name}"
    cluster_num = 2
    df_HC, df_MDD = pd.read_excel(data_path + f"{exp}_HC.xlsx", sheet_name=0), pd.read_excel(data_path + f"{exp}_MDD.xlsx", sheet_name=0)
    df_HC['final_cluster'] = 0
    df_Y = pd.read_csv(result_path + f"{cluster_name}/{exp}_{n_components}_components_cluster_rst_{cluster_num}.csv", low_memory=False, usecols=['ID', 'final_cluster'])
    df_MDD = pd.merge(df_MDD, df_Y, how='inner', on='ID', sort=True, suffixes=('_x', '_y'), copy=True, indicator=False)
    df = pd.concat([df_MDD, df_HC])
    print(df.columns.tolist())
    df = prote_uniprotID_to_Name(df)

    pathway_scores, z_data, pathway_info, HC_reference = \
        run_pathway_analysis(
            data=df,
            pathways=PATHWAYS
        )
    print(pathway_scores.columns.tolist())
    excel_path = result_path + f"Pathway_Scores_{exp}_{n_components}.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        pathway_scores.to_excel(writer, sheet_name="pathway_scores", index=False)
        z_data.to_excel(writer, sheet_name="z_data", index=False)
        pathway_info.to_excel(writer, sheet_name="pathway_info", index=False)
        HC_reference.to_excel(writer, sheet_name="HC_reference", index=False)


def plot_pathway_score(exp_discovery, exp_test, n_components):
    df_discovery = pd.read_excel(result_path + f"Pathway_Scores_{exp_discovery}_{n_components}.xlsx", sheet_name='pathway_scores')
    df_test = pd.read_excel(result_path + f"Pathway_Scores_{exp_test}_{n_components}.xlsx", sheet_name='pathway_scores')
    cluster_map = {0: 'HC', 1: 'Subtype1', 2: 'Subtype2'}
    df_discovery['final_cluster'] = df_discovery['final_cluster'].map(cluster_map)
    df_discovery['Cohort'] = 'Discovery'
    df_test['final_cluster'] = df_test['final_cluster'].map(cluster_map)
    df_test['Cohort'] = 'Test'

    pathway_cols = ['Platelet_activation', 'Integrin_adhesion', 'Proteasome']
    df_all = pd.concat([df_discovery, df_test], ignore_index=True)

    sns.set_theme(style="white", font_scale=1.1)
    plt.rcParams['font.family'] = 'sans-serif'

    colors = {
        'HC': '#d9d9d9',  # 浅灰
        'Subtype1': '#f4a582',  # 浅红
        'Subtype2': '#92c5de'  # 浅蓝
    }
    edge_colors = {
        'HC': '#7f7f7f',
        'Subtype1': '#d6604d',
        'Subtype2': '#4393c3'
    }

    # 要绘制的指标和标题
    y_labels = [
        'Platelet activation score',
        'Integrin-cell adhesion score',
        'Proteasome score'
    ]
    cohorts = ['Discovery', 'Test']

    # 创建 3行 x 2列 的画布
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey='col')

    # ==========================================
    # 3. 循环绘图
    # ==========================================
    for i, cohort in enumerate(cohorts):  # i (0,1) 对应行
        for j, pathway in enumerate(pathway_cols):  # j (0,1,2) 对应列
            ax = axes[i, j]
            sub_df = df_all[df_all['Cohort'] == cohort]

            # 确保 x 轴顺序为 HC, S1, S2
            order = ['HC', 'Subtype1', 'Subtype2']

            color_list = [colors[g] for g in order]
            pt.RainCloud(
                x='final_cluster', y=pathway, data=sub_df,
                order=order,
                palette=color_list,
                bw=0.2, width_viol=0.7, width_box=0.15,
                ax=ax, orient='v', alpha=0.7,
                point_size=2, move=0.2,
                # --- 仅保留安全的参数，移除所有 boxprops 字典 ---
                box_linewidth=1.0,  # 控制箱线图线宽
                box_showfliers=False  # 不显示箱线图的离群点，避免与散点图重复
            )
            ax.set_xlabel('')

            # 添加 y=0 的虚线
            ax.axhline(0, color='grey', linestyle='--', linewidth=1, alpha=0.7)

            # # 设置顶部队列标题
            # if j == 0:
            #     ax.set_title(f"{cohort} cohort", fontsize=14, fontweight='bold', pad=15)

            ax.set_ylabel(y_labels[j], fontsize=11)

            # 美化坐标轴 (去除上、右边框，加深下、左边框)
            sns.despine(ax=ax, top=True, right=True)
            ax.spines['left'].set_linewidth(1.2)
            ax.spines['bottom'].set_linewidth(1.2)

            # 添加水平网格线
            ax.grid(axis='y', linestyle='--', alpha=0.5)
            ax.set_axisbelow(True)  # 让网格线处于图形下方

    # # ==========================================
    # # 4. 添加图例和脚注
    # # ==========================================
    # # 自定义图例
    # from matplotlib.patches import Patch
    # legend_elements = [
    #     Patch(facecolor=colors['HC'], edgecolor=edge_colors['HC'], label='HC'),
    #     Patch(facecolor=colors['Subtype1'], edgecolor=edge_colors['Subtype1'], label='Subtype1'),
    #     Patch(facecolor=colors['Subtype2'], edgecolor=edge_colors['Subtype2'], label='Subtype2')
    # ]
    #
    # fig.legend(handles=legend_elements, loc='lower center', ncol=3,
    #            bbox_to_anchor=(0.5, 0.02), frameon=False, fontsize=12)

    plt.tight_layout()
    plt.subplots_adjust(top=0.88, bottom=0.08, wspace=0.15)
    plt.savefig(result_path + 'pathway_scores_plot.png', dpi=300, bbox_inches='tight')
    # plt.show()


def comparison_pathway_scores_on_group(exp, n_components):
    excel_path = result_path + f"Pathway_Scores_{exp}_{n_components}.xlsx"
    df = pd.read_excel(excel_path, sheet_name="pathway_scores")
    df["final_cluster"] = pd.to_numeric(df["final_cluster"], errors="coerce")

    pathways = ["Platelet_activation", "Integrin_adhesion", "Proteasome"]
    comparisons = [(0, 1), (0, 2), (1, 2)]

    rows = []
    for pathway in pathways:
        for g0, g1 in comparisons:
            x0 = df.loc[df["final_cluster"].eq(g0), pathway].to_numpy(dtype=float)
            x1 = df.loc[df["final_cluster"].eq(g1), pathway].to_numpy(dtype=float)

            n0, n1 = len(x0), len(x1)
            mean0 = x0.mean() if n0 > 0 else np.nan
            sd0 = x0.std(ddof=1) if n0 >= 2 else np.nan
            mean1 = x1.mean() if n1 > 0 else np.nan
            sd1 = x1.std(ddof=1) if n1 >= 2 else np.nan

            # 两组 Kruskal-Wallis 检验
            if n0 > 0 and n1 > 0:
                try:
                    kw_stat, p_value = kruskal(x0, x1)
                except ValueError:
                    kw_stat, p_value = np.nan, np.nan
            else:
                kw_stat, p_value = np.nan, np.nan

            rows.append({
                "pathway": pathway,
                "comparison": f"{g0} vs {g1}",
                "n_0": n0,
                "mean_0": mean0,
                "sd_0": sd0,
                "n_1": n1,
                "mean_1": mean1,
                "sd_1": sd1,
                "kw_stat": kw_stat,
                "p_value": p_value
            })

    res = pd.DataFrame(rows)

    # BH-FDR 校正：基于所有非缺失 p 值校正；缺失 p 值保留 NaN
    p = res["p_value"].to_numpy(dtype=float)
    p_adj = np.full(p.shape, np.nan, dtype=float)
    mask = ~np.isnan(p)

    if mask.any():
        p_adj[mask] = multipletests(p[mask], method="fdr_bh")[1]
    res["p_adj_BH"] = p_adj

    out_path = result_path + f"Pathway_kw_results_{exp}_{n_components}.xlsx"
    res.to_excel(out_path, index=False, sheet_name="KW_results")


def OLS_comparison(exp, n_components):
    excel_path = result_path + f"Pathway_Scores_{exp}_{n_components}.xlsx"
    df = pd.read_excel(excel_path, sheet_name="pathway_scores")
    score_names = ["Platelet_activation", "Integrin_adhesion", "Proteasome"]
    comparisons = [(0, 1), (0, 2), (1, 2)]  # 前面的为基线组

    df["final_cluster"] = df["final_cluster"].astype(int)
    df["sex"] = df["sex"].astype(int)

    # ============================================================
    # 2. 拟合 3 个指标 × 3 个比较 = 9 个 OLS 模型
    # ============================================================
    models = {}

    for score in score_names:
        for base, comp in comparisons:
            # 只保留参与比较的两个 cluster
            sub = df[df["final_cluster"].isin([base, comp])].copy()

            # final_cluster 设为分类变量，base 为参照组
            sub["final_cluster"] = pd.Categorical(
                sub["final_cluster"], categories=[base, comp]
            )
            # sex 设为分类变量，0 为参照组
            sub["sex"] = pd.Categorical(sub["sex"], categories=[0, 1])

            formula = f"{score} ~ C(final_cluster) + age + C(sex) + BMI"
            model = smf.ols(formula, data=sub).fit(cov_type="HC3")
            models[(score, base, comp)] = model

            print(f"\n===== {score}: {base} vs {comp}（基线 = {base}） =====")
            print(model.summary())

    out_path = result_path + f"Pathway_OLS_{exp}_{n_components}.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        wb = writer.book

        for score in score_names:
            for base, comp in comparisons:
                model = models[(score, base, comp)]

                # sheet 名示例：Platelet_activation_0vs1、Integrin_adhesion_0vs2、Proteasome_1vs2
                sheet_name = f"{score}_{base}vs{comp}"
                ws = wb.create_sheet(title=sheet_name)

                summary_text = model.summary().as_text()

                for i, line in enumerate(summary_text.splitlines(), start=1):
                    # 避免 Excel 把以 "=" 开头的分隔线识别为公式
                    if isinstance(line, str) and line.startswith("="):
                        line = " " + line
                    ws.cell(row=i, column=1, value=line)
                ws.column_dimensions["A"].width = 120


def compute_corr_pvalue_matrices(df, pathway_scores, clinical_cols):
    """
    返回两个 DataFrame：
    - corr_df: index = 临床指标, columns = pathway_scores, 值为 Spearman r
    - pval_df: index = 临床指标, columns = pathway_scores, 值为 p 值
    """
    corr_data = {pw: [] for pw in pathway_scores}
    pval_data = {pw: [] for pw in pathway_scores}

    for clin in clinical_cols:
        for pw in pathway_scores:
            sub = df[[pw, clin]].dropna()
            n = len(sub)
            if n >= 3 and sub[pw].nunique() > 1 and sub[clin].nunique() > 1:
                r, p = spearmanr(sub[pw], sub[clin])
            else:
                r, p = np.nan, np.nan
            corr_data[pw].append(r)
            pval_data[pw].append(p)

    corr_df = pd.DataFrame(corr_data, index=clinical_cols)
    pval_df = pd.DataFrame(pval_data, index=clinical_cols)
    corr_df.index.name = "Clinical_Indicator"
    pval_df.index.name = "Clinical_Indicator"
    return corr_df, pval_df


def plt_OLS_forest():
    file_path = result_path + 'OLS_森林图.xlsx'
    df = pd.read_excel(file_path, sheet_name=0)

    df['y_label'] = df['pathway'] + '\n' + df['comparison']
    df = df.iloc[::-1].reset_index(drop=True)
    colors = {
        'HC vs Subtype1': '#c0392b',  # 红色
        'HC vs Subtype2': '#2e86c1',  # 蓝色
        'Subtype1 vs Subtype2': '#27ae60'
    }

    # plt.rcParams['font.family'] = 'sans-serif'
    # plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']  # 优先使用 Arial 字体

    fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharey=True)
    fig.subplots_adjust(top=0.85, right=0.9, wspace=0.4)  # 为右侧文字和主标题留出空间
    y_pos = np.arange(len(df))

    pathway_boundaries = []
    for i in range(len(df) - 1):
        if df.loc[i, 'pathway'] != df.loc[i + 1, 'pathway']:
            pathway_boundaries.append(i + 0.5)

    # ==========================================
    # 3. 循环绘制两个子图 (Discovery & Test)
    # ==========================================
    for ax, suffix, title in zip(axes, ['discovery', 'test'], ['Discovery cohort', 'Test cohort']):
        if suffix == 'discovery':
            beta_col = 'discovery_β'
            lower_col = 'discovery_95%_CI_lower'
            upper_col = 'discovery_95%_CI_upper'
            p_col = 'discovery_P_value'
        else:
            beta_col = 'test_β'
            lower_col = 'test_95%_CI_lower'
            upper_col = 'test_95%_CI_upper'
            p_col = 'test_P_value'

        # 子图标题
        ax.set_title(title, loc='left', fontsize=14, fontweight='bold', pad=15)

        # 循环绘制每一行
        for i, row in df.iterrows():
            beta = row[beta_col]
            lower = row[lower_col]
            upper = row[upper_col]
            p_val = row[p_col]

            color = colors[row['comparison']]
            # 绘制误差线和点
            ax.errorbar(beta, y_pos[i], xerr=[[beta - lower], [upper - beta]],
                fmt='o', color=color, capsize=4, markersize=7, elinewidth=2, markeredgewidth=1)

            # 格式化 P 值
            if isinstance(p_val, str):
                p_str = p_val
            else:
                p_str = f"{p_val:.3f}"
                if p_val < 0.001:
                    p_str = "<0.001"

            # 格式化文本注释
            ci_str = f"{beta:.2f} ({lower:.2f}, {upper:.2f})"

            # 在图表右侧添加数据注释 (使用 transAxes 坐标系)
            ax.text(1.02, y_pos[i], ci_str, transform=ax.get_yaxis_transform(), va='center', ha='left', fontsize=11)
            ax.text(1.50, y_pos[i], p_str, transform=ax.get_yaxis_transform(), va='center', ha='left', fontsize=11)

        # 添加右侧表头
        ax.text(1.02, y_pos[-1] + 0.8, 'β (95% CI)', transform=ax.get_yaxis_transform(), va='center', ha='left',
                fontsize=11, fontweight='bold')
        ax.text(1.50, y_pos[-1] + 0.8, 'P', transform=ax.get_yaxis_transform(), va='center', ha='left', fontsize=11,
                fontweight='bold')

        x_left, x_right = ax.get_xlim()
        for y in pathway_boundaries:
            ax.hlines(y=y, xmin=x_left, xmax=x_right, colors='#555555', linestyles='-', linewidth=0.8, alpha=0.6, zorder=0)

        # 添加 x=0 的垂直虚线
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.6)

        # 设置 Y 轴
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df['y_label'], fontsize=11)
        ax.set_ylim(-0.5, y_pos[-1] + 0.5)

        # 设置 X 轴
        ax.set_xlim(min(df[lower_col]-0.1), max(df[upper_col]+0.1))
        ax.set_xlabel('Adjusted difference in pathway score, β (95% CI)', fontsize=11)

        # 移除顶部和右侧边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color('#333')
        ax.spines['left'].set_color('#333')

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(result_path + 'OLS_forest.png', dpi=300, bbox_inches='tight')

def  spearmanr_Hae_Bio(exp, n_components):
    excel_path = result_path + f"Pathway_Scores_{exp}_{n_components}.xlsx"
    pathway_df = pd.read_excel(excel_path, sheet_name="pathway_scores")
    hae_path = data_path + "Hae_Bio.xlsx"
    hae_df = pd.read_excel(hae_path, sheet_name=0)

    pathway_scores = ["Platelet_activation", "Integrin_adhesion", "Proteasome"]

    pathway_sub = pathway_df[["ID", "final_cluster"] + pathway_scores].copy()
    hae_sub = hae_df[["ID"] + cols_Hae_Bio].copy()

    merged = pd.merge(pathway_sub, hae_sub, on="ID", how="inner")
    merged["final_cluster"] = merged["final_cluster"].astype(int)

    print(f"合并后样本数：{len(merged)}")
    print(f"final_cluster 分布：\n{merged['final_cluster'].value_counts().sort_index()}")

    # 临床指标转为数值型
    for col in cols_Hae_Bio:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    results = {}
    for cl in [1, 2]:
        sub = merged[merged["final_cluster"] == cl].copy()
        print(f"\nCluster {cl} 样本数：{len(sub)}")
        corr_df, pval_df = compute_corr_pvalue_matrices(sub, pathway_scores, cols_Hae_Bio)
        results[cl] = {"corr": corr_df, "pvalue": pval_df}

    # ============================================================
    # 6. 保存到 Excel（四个 sheet）
    # ============================================================
    output_file = result_path + f"Pathway_Spearman_Correlation_Hae_Bio_{n_components}.xlsx"

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        results[1]["corr"].to_excel(writer, sheet_name="sheet_corr_1")
        results[1]["pvalue"].to_excel(writer, sheet_name="sheet_pvalue_1")
        results[2]["corr"].to_excel(writer, sheet_name="sheet_corr_2")
        results[2]["pvalue"].to_excel(writer, sheet_name="sheet_pvalue_2")


if __name__ == "__main__":
    # cal_pathway_score("Discovery", "Prote", 2)
    # cal_pathway_score("Test", "Prote", 2)
    plot_pathway_score("Discovery", "Test", 2)
    # comparison_pathway_scores_on_group("Discovery", 2)
    # comparison_pathway_scores_on_group("Test", 2)
    # OLS_comparison("Discovery", 2)
    # OLS_comparison("Test", 2)
    # plt_OLS_forest()
    # spearmanr_Hae_Bio("Discovery", 2)

