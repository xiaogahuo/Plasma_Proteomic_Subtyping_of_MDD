import pandas as pd
import os
import numpy as np
from functools import reduce
from scipy.stats import ttest_ind, fisher_exact
from scipy.stats import chi2_contingency, zscore
from scipy.stats.mstats import kruskalwallis
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats.mstats import kruskal
import itertools

source_data_path = '/data/WHU_DATA/prote_metabolism/'
data_path = '/data2/whu_prote_metabolism_2batches/dataset/'
result_path = '/data2/whu_prote_metabolism_2batches/results/'


COMPARISONS = [
    (0, 1, 'HC_vs_Subtype1'),
    (0, 2, 'HC_vs_Subtype2'),
    (1, 2, 'Subtype1_vs_Subtype2'),
]

HC, MDD = 0, 1
scale_cols = ['HAMD-17', 'HAMA', 'PHQ-9', 'GAD-7', 'PHQ-15', 'HAMD-17(Q1)', 'HAMD-17(Q2)', 'HAMD-17(Q3)', 'HAMD-17(Q4)', 'HAMD-17(Q5)', 'HAMD-17(Q6)', 'HAMD-17(Q7)', 'HAMD-17(Q8)', 'HAMD-17(Q9)', 'HAMD-17(Q10)', 'HAMD-17(Q11)', 'HAMD-17(Q12)', 'HAMD-17(Q13)', 'HAMD-17(Q14)', 'HAMD-17(Q15)', 'HAMD-17(Q16)', 'HAMD-17(Q17)', 'HAMA(Q1)', 'HAMA(Q2)', 'HAMA(Q3)', 'HAMA(Q4)', 'HAMA(Q5)', 'HAMA(Q6)', 'HAMA(Q7)', 'HAMA(Q8)', 'HAMA(Q9)', 'HAMA(Q10)', 'HAMA(Q11)', 'HAMA(Q12)', 'HAMA(Q13)', 'HAMA(Q14)', 'PHQ-9(Q1)', 'PHQ-9(Q2)', 'PHQ-9(Q3)', 'PHQ-9(Q4)', 'PHQ-9(Q5)', 'PHQ-9(Q6)', 'PHQ-9(Q7)', 'PHQ-9(Q8)', 'PHQ-9(Q9)', 'GAD-7(Q1)', 'GAD-7(Q2)', 'GAD-7(Q3)', 'GAD-7(Q4)', 'GAD-7(Q5)', 'GAD-7(Q6)', 'GAD-7(Q7)', 'PHQ-15(Q1)', 'PHQ-15(Q2)', 'PHQ-15(Q3)', 'PHQ-15(Q4)', 'PHQ-15(Q5)', 'PHQ-15(Q6)', 'PHQ-15(Q7)', 'PHQ-15(Q8)', 'PHQ-15(Q9)', 'PHQ-15(Q10)', 'PHQ-15(Q11)', 'PHQ-15(Q12)', 'PHQ-15(Q13)', 'PHQ-15(Q14)', 'PHQ-15(Q15)']
cols_Hae_Bio = ['FFA', 'GLU', 'TC', 'TG', 'HDL-C', 'LDL-C', 'sdLDL-C', 'TC/HDL-C', 'Lp(a)', 'ApoA1', 'ApoB', 'ApoA1/B', 'ApoE', 'hs-CRP', 'WBC', 'NEUT%', 'LYMPH%', 'MONO%', 'EO%', 'BASO%', 'NEUT#或ANC', 'LYMPH#或ALC', 'MONO#', 'EO#', 'BASO#', 'RBC', 'HGB', 'HCT', 'MCV', 'MCH', 'MCHC', 'RDW-SD', 'RDW-CV', 'NRBC#', 'NRBC%', 'PLT', 'PCT', 'MPV', 'PDW', 'P-LCR', 'GLDH', 'A/G', 'TCO₂', 'ALT', 'Mg', 'RBP', 'GGT', 'AG', 'α-HBDH', 'Pi', 'ALT/AST', 'cCa', 'TBA', 'eGFR', 'Na', 'LAP', 'UREA', 'Osm', 'K', 'ApoA1/ApoB', 'DBIL', '5′-NT', 'UA', 'CysC', 'CK', 'Cl', 'CREA', 'GLB', 'ALP', 'LDH', 'TP', 'FN', 'ChE', 'UREA/CREA', 'Ca×P', 'BHB', 'AST', 'PA', 'Ca', 'TBIL']


def prote_uniprotID_to_Name(df):
    mapping = pd.read_csv(result_path + 'uniprot2symbol.csv', dtype=str)
    # 构建 旧列名 -> 新列名 的字典
    col_map = mapping.drop_duplicates('uniprot').set_index('uniprot')['symbol'].to_dict()
    df.rename(columns=lambda c: col_map.get(c, c), inplace=True)
    return df

def prote_Name_to_uniprotID(df):
    mapping = pd.read_csv(result_path + 'uniprot2symbol.csv', dtype=str)
    col_map = mapping.drop_duplicates('symbol').set_index('symbol')['uniprot'].to_dict()
    df.rename(columns=lambda c: col_map.get(c, c), inplace=True)
    return df


def load_cols_spearman(path, name):
    df = pd.read_csv(path + "{}_kwtest_log2FC_significance.csv".format(name))
    df = df[df['significance'].str.contains('T', na=False)]
    cols = df['col'].tolist()
    return cols


def load_sig_cols(file):
    df = pd.read_excel(result_path + f"{file}_ttest_log2FC.xlsx", sheet_name=0)
    df = df[df["Pvalue"] <= 0.05]
    sig_cols = df['col_name'].tolist()
    return sig_cols
try:
    sig_cols_Prote, sig_cols_Metabolism = load_sig_cols('Prote_Batch2026'), load_sig_cols('Metabolism_Batch2026')
except FileNotFoundError as e:
    print("[WARN] significance files not generated yet; run 2.volcano_plot.py first. detail:", e)
    sig_cols_Prote, sig_cols_Metabolism = [], []

SHAP_PANELS = {
    "sig_Protes": sig_cols_Prote,
    "Top3":  ["ILK", "ITGA2B", "TLN1"],
    "Top5":  ["ILK", "ITGA2B", "TLN1", "MYH9", "MYL12B"],
    "Top6":  ["ILK", "ITGA2B", "TLN1", "MYH9", "MYL12B", "MYL9"],
    "Top10": ["ILK", "ITGA2B", "TLN1", "MYH9", "MYL12B", "MYL9", "ADGRF5", "VTN", "EIF5", "PRSS3"],
}


def load_cols(file):
    df = pd.read_excel(result_path + f"{file}_ttest_log2FC.xlsx", sheet_name=0)
    sig_cols = df['col'].tolist()
    return sig_cols
try:
    cols_Prote, cols_Metabolism = load_cols('Prote_Batch2026'), load_cols('Metabolism_Batch2026')
except FileNotFoundError as e:
    print("[WARN] significance files not generated yet; run 2.volcano_plot.py first. detail:", e)
    cols_Prote, cols_Metabolism = [], []


palette = {"HC": "#2B83BA", "MDD": "#FFFFBF"}
palette2 = {"HC": "#ABDDA4", "MDD": "#D7191C"}

def plot_violin(df, file_name, feature_lst, width, high, hue_order, y_label):
    df_violin = []
    for feature in feature_lst:
        df_sub = df[[feature, 'GROUP']].copy()
        df_sub['Features'] = feature
        df_sub.rename(columns={feature: y_label}, inplace=True)
        # print(df_sub.head())
        df_violin.append(df_sub)
    df_violin = pd.concat(df_violin, ignore_index=True)
    # print("before: {}".format(df_violin.shape))
    print(df_violin.head())

    plt.figure(figsize=(width, high))
    ax = sns.violinplot(hue="GROUP", hue_order=hue_order, y=y_label, x="Features", data=df_violin,
                palette=palette, width=.9, gap=0.1, legend=False) # errorbar=None
    sns.stripplot(
        x="Features", y=y_label, data=df_violin, hue="GROUP", hue_order=hue_order,
        dodge=True, jitter=True, palette=palette2, alpha=0.7, size=3, ax=ax
    )
    ax.tick_params(axis='x', labelrotation=0, labelsize=8)
    ax.tick_params(axis='y', labelrotation=0, labelsize=8)
    plt.legend(loc='upper center', bbox_to_anchor=(1.5, 1.5))  # 使用这行代码把图例放到图外。
    if not os.path.exists(result_path + f"Violin/{y_label}/"):
        os.makedirs(result_path + f"Violin/{y_label}/")
    plt.savefig(result_path + "Violin/{}/Violin_{}.png".format(y_label, file_name), dpi=720)
    plt.clf()


def count_1feature(feature_name, df):
    print('----------打印字段: <' + feature_name + "> 的人数分组统计情况----------")
    target_feature_value_list = df.drop_duplicates(subset=[feature_name], keep='first')[feature_name].tolist()
    target_feature_value_list.sort()
    for value in target_feature_value_list:
        print("字段< %s > 类别 < %s > 人数统计: %d" % (feature_name, str(value), df[df[feature_name] == value].shape[0]))


def count_2features(feature_name1, feature_name2, df):
    print('----------打印字段: <' + feature_name1 + "> 和 字段< " + feature_name2 + " > 的分组统计情况----------")
    target_feature_value_list1 = df.drop_duplicates(subset=[feature_name1], keep='first')[feature_name1].tolist()
    target_feature_value_list1.sort()
    target_feature_value_list2 = df.drop_duplicates(subset=[feature_name2], keep='first')[feature_name2].tolist()
    target_feature_value_list2.sort()

    for value1 in target_feature_value_list1:
        for value2 in target_feature_value_list2:
            print("字段< %s > 类别 < %s > 字段< %s > 类别 < %s > 人数统计: %d" % (
            feature_name1, str(value1), feature_name2, str(value2),
            df[(df[feature_name1] == value1) & (df[feature_name2] == value2)].shape[0]))


def count_Chi2(cnt_feature, div_feature, df):
    print('卡方检验结果: <' + cnt_feature + "> on <" + div_feature + ">")
    # print(df.drop_duplicates(subset=[target_feature], keep='first')[target_feature])
    div_feature_value_list = sorted(df.drop_duplicates(subset=[div_feature], keep='first')[div_feature].tolist())
    cnt_feature_value_list = sorted(df.drop_duplicates(subset=[cnt_feature], keep='first')[cnt_feature].tolist())
    print("{}: {}".format(div_feature, div_feature_value_list))
    print("{}: {}".format(cnt_feature, cnt_feature_value_list))

    kf_data = []
    for div in div_feature_value_list:
        c_g =[]
        for value in cnt_feature_value_list:
            count = df[(df[div_feature] == div) & (df[cnt_feature] == value)].shape[0]
            c_g.append(count)
        kf_data.append(c_g)
    print(kf_data)
    kf = chi2_contingency(kf_data)
    print('chisq-statistic=%.4f, p-value=%.4f, df=%i expected_frep=%s' % kf)
    print('-'*25)
    return kf, kf_data


def kwtest(feature_name, target_feature, df):
    print('kwtest结果: <' + feature_name + "> on <" + target_feature + ">")
    # print(df.drop_duplicates(subset=[target_feature], keep='first')[target_feature])
    target_feature_value_list = df.drop_duplicates(subset=[target_feature], keep='first')[target_feature].tolist()

    kw_data = []
    for value in target_feature_value_list:
        feature_name_value_list = df[df[target_feature] == value][feature_name].tolist()
        kw_data.append(feature_name_value_list)
    statistic, pvalue = kruskalwallis(*kw_data) #  将kw_data中的值作为参数传入kruskalwallis中, 第1个值是第1个参数， 第2个值是第2个参数
    print("column: {}, statistic: {}, pvalue: {}".format(feature_name, statistic, pvalue))
    print('-'*25)


def count_mean_std_group_by_div_feature(feature_name, div_feature_name, df):
    print(
        '----------打印字段: <' + feature_name + "> 根据字段< " + div_feature_name + " > 的分组 均值(Mean) 标准差(Std) 统计情况----------")
    print('字段< %s > 总体Mean: %f' % (feature_name, df[feature_name].mean()))
    print('字段< %s > 总体Std: %f' % (feature_name, df[feature_name].std(ddof=1)))
    print('-' * 25)
    div_feature_value_list = df.drop_duplicates(subset=[div_feature_name], keep='first')[div_feature_name].tolist()
    div_feature_value_list.sort()

    for div_value in div_feature_value_list:
        print("字段< %s > 按字段< %s > 类别 < %s > 统计的均值 (Mean): %f" % (
            feature_name, div_feature_name, str(div_value), df[df[div_feature_name] == div_value][feature_name].mean()))
        print("字段< %s > 按字段< %s > 类别 < %s > 统计的标准差 (Std): %f" % (
            feature_name, div_feature_name, str(div_value),
            df[df[div_feature_name] == div_value][feature_name].std(ddof=1)))


def count_mean_std(feature_name, df):
    print('----------打印字段: <' + feature_name + "> 的均值(Mean) 标准差(Std) 统计情况----------")
    print('字段< %s > 总体Mean: %f' % (feature_name, df[feature_name].mean()))
    print('字段< %s > 总体Std: %f' % (feature_name, df[feature_name].std(ddof=1)))
    print('-' * 25)


def fmt_mean_std(s):
    """均值(标准差) 格式化: mean (std), 标准差用样本标准差 ddof=1"""
    return '{:.2f} ({:.2f})'.format(s.mean(), s.std(ddof=1))


def fmt_n_pct(n, total):
    """n (列百分比) 格式化"""
    pct = n / total * 100 if total > 0 else 0.0
    return '{} ({:.2f})'.format(n, pct)


def _perm_pvalue(table, chi2_obs, n_perm=10000, random_state=None):
    """RxC 列联表的 Monte Carlo 置换检验。
    在固定行列边际和的条件下, 随机置换组别标签, 统计置换后卡方统计量
    >= 观测值的频率作为 p 值(类似 R 中 chisq.test(simulate.p.value=TRUE))。"""
    rng = np.random.default_rng(random_state)

    group_labels = np.repeat(np.arange(table.shape[0]), table.sum(axis=1).astype(int))
    cat_labels = np.repeat(np.arange(table.shape[1]), table.sum(axis=0).astype(int))

    n_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(group_labels)      # 打乱组别, 类别标签保持不变
        perm_table = np.zeros_like(table)
        np.add.at(perm_table, (perm, cat_labels), 1)

        chi2_perm, _, _, _ = chi2_contingency(perm_table)
        if chi2_perm >= chi2_obs:
            n_ge += 1

    # 加 1 修正(避免 p=0), 模拟次数足够时差异可忽略
    return (n_ge + 1) / (n_perm + 1)


def cat_pvalue(df, feature, group_col, group_order):
    """分类变量: 卡方检验(2x2 用 Fisher 精确检验), 返回 p 值"""
    cats = sorted(df[feature].dropna().unique().tolist())
    table = [[((df[feature] == c) & (df[group_col] == g)).sum() for c in cats]
             for g in group_order]
    table = np.asarray(table, dtype=float)

    # 1. 剔除全零的行(组)和列(类别)
    table = table[table.sum(axis=1) > 0, :]
    table = table[:, table.sum(axis=0) > 0]

    # 剔除后不够 2x2 就无法检验
    if table.shape[0] < 2 or table.shape[1] < 2:
        return float('nan')

    # 2. 2x2 表优先用 Fisher 精确检验(对零频数和小样本稳健)
    if table.shape == (2, 2):
        _, p = fisher_exact(table)
        return p

    # 3. 其余用卡方, 并检查期望频数
    chi2, p, dof, expected = chi2_contingency(table)
    if (expected < 1).any():
        # 期望频数过小 -> Monte Carlo 置换检验
        return _perm_pvalue(table, chi2)
    return p


def conti_pvalue(df, feature, group_col, group_order):
    """连续变量: Kruskal-Wallis 检验, 返回 p 值"""
    groups = [
        df.loc[df[group_col] == g, feature].dropna().to_numpy(dtype=float)
        for g in group_order
    ]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) < 2:
        return float('nan')
    _, p = kruskalwallis(*groups)
    return p


def build_table_statistics(df, group_col, group_order, category_cols, continue_cols):
    n_total = df.shape[0]
    rows = []

    # 1. 表头行: 各组样本量 n (100.00)
    header = {'Variable': '', 'Total': '{} ({:.2f})'.format(n_total, 100.0)}
    for g in group_order:
        ng = (df[group_col] == g).sum()
        header[g] = '{} ({:.2f})'.format(ng, 100.0)
    header['P-value'] = ''
    rows.append(header)

    # 2. 分类变量: 变量名占一行(放整体 p 值), 每个类别单独一行
    for col in category_cols:
        p = cat_pvalue(df, col, group_col, group_order)
        rows.append({'Variable': col, 'Total': '', **{g: '' for g in group_order},
                     'P-value': p})
        cats = sorted(df[col].dropna().unique().tolist())
        for c in cats:
            row = {'Variable': '    ' + str(c)}
            n_c = (df[col] == c).sum()
            row['Total'] = fmt_n_pct(n_c, n_total)
            for g in group_order:
                ng = (df[group_col] == g).sum()
                n_cg = ((df[col] == c) & (df[group_col] == g)).sum()
                row[g] = fmt_n_pct(n_cg, ng)
            row['P-value'] = ''
            rows.append(row)

    # 3. 连续变量: 单行 mean (std), 该行放整体 p 值
    for col in continue_cols:
        p = conti_pvalue(df, col, group_col, group_order)
        row = {'Variable': col, 'Total': fmt_mean_std(df[col])}
        for g in group_order:
            row[g] = fmt_mean_std(df.loc[df[group_col] == g, col])
        row['P-value'] = p
        rows.append(row)

    table = pd.DataFrame(rows, columns=['Variable', 'Total'] + group_order + ['P-value'])
    return table