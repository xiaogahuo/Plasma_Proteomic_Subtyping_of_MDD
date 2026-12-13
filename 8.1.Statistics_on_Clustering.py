from SUtils import *
import SUtils


def Hae_Bio_statistics_subtype2(exp, category_cols, continue_cols, feature_name, n_components):
    cluster_name = f"Cluster_Discovery_{feature_name}"
    cluster_num = 2
    df_HC, df_MDD = pd.read_excel(data_path + f"{exp}_HC.xlsx", sheet_name=0), pd.read_excel(data_path + f"{exp}_MDD.xlsx", sheet_name=0)
    df_HC['final_cluster'] = 0
    df_Y = pd.read_csv(result_path + f"{cluster_name}/{exp}_{n_components}_components_cluster_rst_{cluster_num}.csv", low_memory=False, usecols=['ID', 'final_cluster'])
    df_MDD = pd.merge(df_MDD, df_Y, how='inner', on='ID', sort=True, suffixes=('_x', '_y'), copy=True, indicator=False)

    df = pd.concat([df_MDD, df_HC])
    df_Hae_Bio = pd.read_excel(data_path+"Hae_Bio.xlsx", sheet_name=0)
    df = pd.merge(df, df_Hae_Bio, how='inner', on='ID', sort=True, suffixes=('_x', '_y'), copy=True, indicator=False)

    df_1_VS_2 = df[df['final_cluster'].isin([1,2])]
    print(df_1_VS_2.columns.tolist())
    table = build_table_statistics(df_1_VS_2, 'final_cluster', [1, 2], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_Hae_bio_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_1_VS_2_clustering.xlsx')
    table.to_excel(out_file, index=False)

    df_0_VS_1 = df[df['final_cluster'].isin([0,1])]
    table = build_table_statistics(df_0_VS_1, 'final_cluster', [0, 1], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_Hae_bio_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_0_VS_1_clustering.xlsx')
    table.to_excel(out_file, index=False)

    df_0_VS_2 = df[df['final_cluster'].isin([0,2])]
    table = build_table_statistics(df_0_VS_2, 'final_cluster', [0, 2], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_Hae_bio_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_0_VS_2_clustering.xlsx')
    table.to_excel(out_file, index=False)


def social_statistics_subtype2(exp, category_cols, continue_cols, feature_name, n_components):
    cluster_name = f"Cluster_Discovery_{feature_name}"
    cluster_num = 2
    df_HC, df_MDD = pd.read_excel(data_path + f"{exp}_HC.xlsx", sheet_name=0), pd.read_excel(data_path + f"{exp}_MDD.xlsx", sheet_name=0)
    df_HC['final_cluster'] = 0
    df_Y = pd.read_csv(result_path + f"{cluster_name}/{exp}_{n_components}_components_cluster_rst_{cluster_num}.csv", low_memory=False, usecols=['ID', 'final_cluster'])
    df_MDD = pd.merge(df_MDD, df_Y, how='inner', on='ID', sort=True, suffixes=('_x', '_y'), copy=True, indicator=False)

    df = pd.concat([df_MDD, df_HC])
    df = prote_uniprotID_to_Name(df)
    df_1_VS_2 = df[df['final_cluster'].isin([1,2])]
    table = build_table_statistics(df_1_VS_2, 'final_cluster', [1, 2], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_demographics_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_1_VS_2_clustering.xlsx')
    table.to_excel(out_file, index=False)

    df_0_VS_1 = df[df['final_cluster'].isin([0,1])]
    table = build_table_statistics(df_0_VS_1, 'final_cluster', [0, 1], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_demographics_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_0_VS_1_clustering.xlsx')
    table.to_excel(out_file, index=False)

    df_0_VS_2 = df[df['final_cluster'].isin([0,2])]
    table = build_table_statistics(df_0_VS_2, 'final_cluster', [0, 2], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_demographics_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_0_VS_2_clustering.xlsx')
    table.to_excel(out_file, index=False)


def social_statistics_subtype3(exp, category_cols, continue_cols, feature_name, n_components):
    cluster_name = f"Cluster_Discovery_{feature_name}"
    cluster_num = 3
    df_HC, df_MDD = pd.read_excel(data_path + f"{exp}_HC.xlsx", sheet_name=0), pd.read_excel(data_path + f"{exp}_MDD.xlsx", sheet_name=0)
    df_HC['final_cluster'] = 0
    df_Y = pd.read_csv(result_path + f"{cluster_name}/{exp}_{n_components}_components_cluster_rst_{cluster_num}.csv", low_memory=False, usecols=['ID', 'final_cluster'])
    df_MDD = pd.merge(df_MDD, df_Y, how='inner', on='ID', sort=True, suffixes=('_x', '_y'), copy=True, indicator=False)

    df = pd.concat([df_MDD, df_HC])
    df_1_VS_2 = df[df['final_cluster'].isin([1,2])]
    table = build_table_statistics(df_1_VS_2, 'final_cluster', [1, 2], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_demographics_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_1_VS_2_clustering.xlsx')
    table.to_excel(out_file, index=False)

    df_1_VS_3 = df[df['final_cluster'].isin([1, 3])]
    table = build_table_statistics(df_1_VS_3, 'final_cluster', [1, 3], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_demographics_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_1_VS_3_clustering.xlsx')
    table.to_excel(out_file, index=False)

    df_2_VS_3 = df[df['final_cluster'].isin([2, 3])]
    table = build_table_statistics(df_2_VS_3, 'final_cluster', [2, 3], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_demographics_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_2_VS_3_clustering.xlsx')
    table.to_excel(out_file, index=False)

    df_0_VS_1 = df[df['final_cluster'].isin([0, 1])]
    table = build_table_statistics(df_0_VS_1, 'final_cluster', [0, 1], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_demographics_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_0_VS_1_clustering.xlsx')
    table.to_excel(out_file, index=False)

    df_0_VS_2 = df[df['final_cluster'].isin([0, 2])]
    table = build_table_statistics(df_0_VS_2, 'final_cluster', [0, 2], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_demographics_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_0_VS_2_clustering.xlsx')
    table.to_excel(out_file, index=False)

    df_0_VS_3 = df[df['final_cluster'].isin([0, 3])]
    table = build_table_statistics(df_0_VS_3, 'final_cluster', [0, 3], category_cols, continue_cols)
    out_file = os.path.join(result_path, f'Table_demographics_{exp}_{feature_name}_{n_components}_components_cluster_rst_{cluster_num}_0_VS_3_clustering.xlsx')
    table.to_excel(out_file, index=False)


if __name__ == '__main__':
    category_cols = ['sex', 'first_diag']
    continue_cols = ['age', 'BMI', 'weight', 'height'] + SUtils.scale_cols

    for n_components in range(2, 8):
        social_statistics_subtype2('Discovery', category_cols, continue_cols+sig_cols_Prote, 'Prote', n_components)
        social_statistics_subtype2('Test', category_cols, continue_cols+sig_cols_Prote, 'Prote', n_components)
        Hae_Bio_statistics_subtype2('Discovery', [], cols_Hae_Bio, 'Prote', n_components)

    # social_statistics_subtype2('Discovery', category_cols, continue_cols + sig_cols_Prote + sig_cols_Metabolism, 'Prote&Metabolism', 3)
    # social_statistics_subtype2('Test', category_cols, continue_cols + sig_cols_Prote + sig_cols_Metabolism, 'Prote&Metabolism', 3)

