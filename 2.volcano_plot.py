import matplotlib.pyplot as plt

import SUtils
from SUtils import *

def format_log2(df, cols):
    for col in cols:
        df[col] = np.log2(df[col])
    return df

def statis_sig_cols(df, file_name, cols, df_Label):
    mapping = pd.read_csv(result_path + 'uniprot2symbol.csv', dtype=str)
    col_map = mapping.drop_duplicates('uniprot').set_index('uniprot')['symbol'].to_dict()


    df = reduce(lambda left, right: pd.merge(left, right, on=['ID'], how='inner'), [df, df_Label])
    print(df.head())
    df_MDD, df_HC = df[df['GROUP'] == SUtils.MDD], df[df['GROUP'] == SUtils.HC]
    results = []  # 收集每行结果
    for c in cols:
        MDD, HC = df_MDD[c].tolist(), df_HC[c].tolist()
        log2FC = np.log2(np.mean(MDD) / np.mean(HC))
        statistic, pval = ttest_ind(MDD, HC, equal_var=False) # Welch's t-test
        results.append({
            'col': c,
            'col_name': col_map.get(c, c),
            'log2FC': log2FC,
            'Pvalue': pval
        })
    result_df = pd.DataFrame(results)
    result_df.to_excel(result_path + f"{file_name}_ttest_log2FC.xlsx", index=False)


def plot_volcano(name, title):
    df = pd.read_excel(result_path + f"{name}_ttest_log2FC.xlsx", sheet_name=0)
    log2FC, log10_pval = df['log2FC'].tolist(), -np.log10(df['Pvalue'].tolist())
    threshold_pval, threshold_FC = -np.log10(0.05), np.log2(1.2)

    df['significance'] = 'F'  #
    df.loc[(log2FC > threshold_FC) & (log10_pval > threshold_pval), 'significance'] = 'T_up'  # 右上角点
    df.loc[(log2FC < -threshold_FC) & (log10_pval > threshold_pval), 'significance'] = 'T_down'  # 左上角点
    df.to_excel(result_path + f"{name}_ttest_log2FC.xlsx", index=False)

    plt.figure(figsize=(8, 6))
    sns.set(style="whitegrid")
    sns.set_context("paper", font_scale=1.5)
    sns.scatterplot(x=log2FC, y=log10_pval, hue=df['significance'], palette={'F': 'green', 'T_up': 'red', 'T_down': 'red'}, edgecolor="k", linewidth=0.5)

    plt.axhline(y=threshold_pval, color='r', linestyle='--')
    plt.axvline(x=-threshold_FC, color='gray', linestyle='--')
    plt.axvline(x=threshold_FC, color='gray', linestyle='--')
    plt.axvline(x=0, color='gray', linestyle='--')
    plt.xlabel('log2FC(MDD/HC)')
    plt.ylabel('-Log10 P-value')
    plt.title(title)
    plt.grid(False)
    plt.gca().get_legend().remove()
    plt.savefig(result_path + f"volcano_{name}.png", bbox_inches='tight')
    plt.show()
    plt.clf()
    plt.close()
    return


def social_stats(exp, group_col, group_order, category_cols, continue_cols, out_path=result_path):
    import os
    os.makedirs(out_path, exist_ok=True)

    df = pd.read_excel(data_path + exp + '.xlsx', sheet_name=0)
    print('---------------exp: {}, number: {}------------------------'.format(exp, df.shape[0]))
    table = build_table_statistics(df, group_col, group_order, category_cols, continue_cols)
    out_file = os.path.join(out_path, f'Table1_demographics_{exp}_{group_col}.xlsx')
    table.to_excel(out_file, index=False)
    print(table.to_string(index=False))
    print('已保存: {}'.format(out_file))


if __name__ == '__main__':
    df_Prote2026 = pd.read_excel(data_path+'Prote_Batch2026.xlsx', sheet_name=0)
    df_Prote2024 = pd.read_excel(data_path + 'Prote_Batch2024.xlsx', sheet_name=0)
    df_Metabolism2026 = pd.read_excel(data_path+'Metabolism_Batch2026.xlsx', sheet_name=0)
    df_Metabolism2024 = pd.read_excel(data_path+'Metabolism_Batch2024.xlsx', sheet_name=0)

    cols_Prote_2026 = df_Prote2026.columns.tolist()[1:]
    cols_Prote_2024 = df_Prote2024.columns.tolist()[1:]
    cols_Metabolism_2026 = df_Metabolism2026.columns.tolist()[1:]
    cols_Metabolism_2024 = df_Metabolism2024.columns.tolist()[1:]

    # cols_Prote_ALL, cols_Metabolism_ALL 中列顺序不要改动, 会影响 NMF降维生成W的结果
    cols_Prote_ALL = [x for x in cols_Prote_2026 if x in cols_Prote_2024]
    cols_Metabolism_ALL = [x for x in cols_Metabolism_2026 if x in cols_Metabolism_2024]
    print("cols_Prote_ALL", len(cols_Prote_ALL), cols_Prote_ALL)
    print("cols_Metabolism_ALL", len(cols_Metabolism_ALL), cols_Metabolism_ALL)

    df_Label_2026 = pd.read_excel(source_data_path + "1.二次送检名单.xlsx", sheet_name=0, usecols=['ID', 'GROUP'])
    df_Label_2026['GROUP'] = df_Label_2026['GROUP'].replace({'MDD': SUtils.MDD, 'HC': SUtils.HC})
    df_Label_2026['ID'] = df_Label_2026['ID'].str.replace(r'WH_D(\d+)', lambda m: f"D{int(m.group(1)):04d}", regex=True)
    statis_sig_cols(df_Prote2026, 'Prote_Batch2026', cols_Prote_ALL, df_Label_2026)
    statis_sig_cols(df_Metabolism2026, 'Metabolism_Batch2026', cols_Metabolism_ALL, df_Label_2026)

    df_Label_2024 = pd.read_excel(source_data_path + "1.送检-代谢-蛋白组最终名单-分组.xlsx", sheet_name=0, usecols=['ID', 'GROUP'])
    df_Label_2024['GROUP'] = df_Label_2024['GROUP'].replace({'MDD': SUtils.MDD, 'HC': SUtils.HC})
    df_Label_2024['ID'] = df_Label_2024['ID'].str.replace(r'D(\d+)', lambda m: f"D{int(m.group(1)):04d}", regex=True)
    statis_sig_cols(df_Prote2024, 'Prote_Batch2024', cols_Prote_ALL, df_Label_2024)
    statis_sig_cols(df_Metabolism2024, 'Metabolism_Batch2024', cols_Metabolism_ALL, df_Label_2024)

    plot_volcano('Prote_Batch2026', 'Prote Welch\'s t-test')
    plot_volcano('Metabolism_Batch2026', 'Metabolism Welch\'s t-test')
    plot_volcano('Prote_Batch2024', 'Prote Welch\'s t-test')
    plot_volcano('Metabolism_Batch2024', 'Metabolism Welch\'s t-test')

    df_Prote2026, df_Prote2024 = format_log2(df_Prote2026, cols_Prote_ALL), format_log2(df_Prote2024, cols_Prote_ALL)
    df_Metabolism2026, df_Metabolism2024 = format_log2(df_Metabolism2026, cols_Metabolism_ALL), format_log2(df_Metabolism2024, cols_Metabolism_ALL)

    df2026 = reduce(lambda left, right: pd.merge(left, right, on=['ID'], how='inner'), [df_Prote2026, df_Metabolism2026, df_Label_2026])
    df2024 = reduce(lambda left, right: pd.merge(left, right, on=['ID'], how='inner'), [df_Prote2024, df_Metabolism2024, df_Label_2024])
    print(df2026.shape, df2026.head())
    print(df2024.shape, df2024.head())

    df_scocial = pd.read_excel(source_data_path + "整理20260731.xlsx", sheet_name=0)
    df_scocial.rename(columns={'患者编号': 'ID', '性别': 'sex', '日期': 'base_time', '是否首发': 'first_diag', '出生年月': 'birthday', '身高': 'height', '体重': 'weight'}, inplace=True)
    df_scocial['sex'] = df_scocial['sex'].map({'男': 1, '女': 0})
    df_scocial['age'] = (pd.to_datetime(df_scocial['base_time']) - pd.to_datetime(df_scocial['birthday'])).dt.days / 365
    df_scocial['BMI'] = df_scocial['weight'] / ((df_scocial['height'] / 100) ** 2)
    df_scocial['ID'] = df_scocial['ID'].str.replace(r'WH_D(\d+)', lambda m: f"D{int(m.group(1)):04d}", regex=True)
    df_scocial.columns = df_scocial.columns.str.replace(r'第(\d+)题$', r'(Q\1)', regex=True) # 将所有以 "第N题" 结尾的列名替换为 "(QN)" 格式
    prefixes = ('HAMD-17', 'HAMA', 'PHQ-9', 'GAD-7', 'PHQ-15')
    scale_cols = df_scocial.columns[df_scocial.columns.str.startswith(prefixes)].tolist()
    print(f"scale_cols: {scale_cols}")
    df_scocial = df_scocial[['ID', 'sex', 'age', 'BMI', 'height', 'weight', 'first_diag']+scale_cols]

    df2026 = reduce(lambda left, right: pd.merge(left, right, on=['ID'], how='inner'), [df2026, df_scocial])
    df2024 = reduce(lambda left, right: pd.merge(left, right, on=['ID'], how='inner'), [df2024, df_scocial])

    df2026_MDD, df2026_HC = df2026[df2026['GROUP'] == SUtils.MDD], df2026[df2026['GROUP'] == SUtils.HC]
    df2026_MDD.to_excel(data_path + "Discovery_MDD.xlsx", index=False)
    df2026_HC.to_excel(data_path + "Discovery_HC.xlsx", index=False)
    df2026.to_excel(data_path + "Discovery.xlsx", index=False)

    df2024_MDD, df2024_HC = df2024[df2024['GROUP'] == SUtils.MDD], df2024[df2024['GROUP'] == SUtils.HC]
    df2024_MDD.to_excel(data_path + "Test_MDD.xlsx", index=False)
    df2024_HC.to_excel(data_path + "Test_HC.xlsx", index=False)
    df2024.to_excel(data_path + "Test.xlsx", index=False)

    category_cols =['sex', 'first_diag']
    continue_cols = ['age', 'BMI', 'weight', 'height']+scale_cols
    social_stats('Discovery', 'GROUP', [SUtils.HC, SUtils.MDD], category_cols, continue_cols)
    social_stats('Test', 'GROUP', [SUtils.HC, SUtils.MDD], category_cols, continue_cols)











