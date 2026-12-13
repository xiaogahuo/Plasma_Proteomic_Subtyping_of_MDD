from SUtils import *
from statsmodels.stats.multitest import fdrcorrection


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
    return pvalue

def join_with_ampersand(items):
    return "&".join(items)


def format_GSEA_data(exp, cols_group, feature_name, n_components, maps):
    cluster_name = f"Cluster_Discovery_Prote"
    cluster_num = 2
    df_HC, df_MDD = pd.read_excel(data_path + f"{exp}_HC.xlsx", sheet_name=0), pd.read_excel(data_path + f"{exp}_MDD.xlsx", sheet_name=0)
    df_HC['final_cluster'] = 0
    df_Y = pd.read_csv(result_path + f"{cluster_name}/{exp}_{n_components}_components_cluster_rst_{cluster_num}.csv",low_memory=False, usecols=['ID', 'final_cluster'])
    df_MDD = pd.merge(df_MDD, df_Y, how='inner', on='ID', sort=True, suffixes=('_x', '_y'), copy=True, indicator=False)
    df = pd.concat([df_HC, df_MDD])


    for (base, comp, title) in COMPARISONS:
        sub = df[df['final_cluster'].isin([base, comp])].copy()
        results = []
        for cols, category, col_map in zip(cols_group, feature_name, maps):
            for i, col in enumerate(cols):
                print('i:{}, prote:{}'.format(i, col))
                mean_Base = sub[sub['final_cluster'] == base][col].mean()
                mean_CMP = sub[sub['final_cluster'] == comp][col].mean()
                CMP_minus_Base = mean_CMP - mean_Base
                pvalue_clst = kwtest(col, 'final_cluster', sub)

                results.append({
                    "category": category,
                    "col": col,
                    'col_name': col_map.get(col, col),
                    "foldchange": CMP_minus_Base,
                    "Base_mean": mean_Base,
                    "CMP_mean": mean_CMP,
                    "P.Value": pvalue_clst
                })
            # ---------- Convert to DataFrames ----------
            f_results = pd.DataFrame(results)
            bool_r, p_fdr = fdrcorrection(f_results['P.Value'].tolist(), alpha=0.05, method='indep', is_sorted=False)
            f_results['adj.P.Val'] = pd.Series(p_fdr)

            excel_path = result_path + f"GO_KEGG_sig_cols_{exp}_Prote_{n_components}components.xlsx"
            if not os.path.exists(excel_path):
                pd.DataFrame().to_excel(excel_path, engine="openpyxl", index=False)
            with pd.ExcelWriter(excel_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
                f_results.to_excel(writer, sheet_name=title, index=False)


if __name__ == '__main__':
    mapping = pd.read_csv(result_path + 'uniprot2symbol.csv', dtype=str)
    prote_col_map = mapping.drop_duplicates('uniprot').set_index('uniprot')['symbol'].to_dict()

    mapping = pd.read_csv(result_path + 'compound2CID.csv', dtype=str)
    metabolism_col_map = mapping.drop_duplicates('Compounds').set_index('Compounds')['cpd_ID'].to_dict()

    format_GSEA_data('Discovery', [cols_Prote, cols_Metabolism], ['Prote', 'Metabolism'], 2, [prote_col_map, metabolism_col_map])
    format_GSEA_data('Test', [cols_Prote, cols_Metabolism], ['Prote', 'Metabolism'], 2, [prote_col_map, metabolism_col_map])





