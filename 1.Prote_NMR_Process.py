from SUtils import *
import pandas as pd
import gzip
import re


def build_Prote_uniprot_mapping(dat_file='/data/GO_KEGG_GSEA/gmt/HUMAN_9606_idmapping.dat.gz', out_csv=result_path+'uniprot2symbol.csv'):
    rows = []
    with gzip.open(dat_file, 'rt') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if len(parts) == 3 and parts[1] == 'Gene_Name':
                rows.append((parts[0], parts[2]))
    rows.append(('P0DOX7', 'IGK'))
    rows.append(('P0DOX6', 'IGM'))
    rows.append(('P0DOX8', 'IGL1'))
    rows.append(('P0DOX2', 'IGA2'))
    rows.append(('P0DOX3', 'IGD'))
    rows.append(('P0DOX5', 'IGG1'))
    df = pd.DataFrame(rows, columns=['uniprot', 'symbol']).drop_duplicates()
    df.to_csv(out_csv, index=False)


def bulid_Metabolism_compound_mapping(dat_file=source_data_path+'26042329-138-metabolism/1.Data_Assess/all_group/all_sample_data.xlsx',
        out_csv=result_path+'compound2CID.csv'):
    df = pd.read_excel(dat_file, sheet_name=0, usecols=['Compounds', 'cpd_ID'])
    df.to_csv(out_csv, index=False)


def load_excel(source_file_name, sheet_name, col_feature):
    df = pd.read_excel(source_file_name, sheet_name=sheet_name)
    pattern = r'^(WH_|WH-)?D\d+$'
    d_cols = [col for col in df.columns if re.match(pattern, str(col))]
    # 2. 选取 feature(prote or metal) + D 列
    selected_cols = [col_feature] + d_cols
    df = df[selected_cols].copy()
    # 3. 转置
    df = df.set_index(col_feature).T
    # 4. 重置索引，将原来的 D 列名变成一列 ID
    df = df.reset_index().rename(columns={'index': 'ID'})
    df['ID'] = df['ID'].str.replace(r'^(?:WH_D|WH-D)?D?(\d+)$', lambda m: f"D{int(m.group(1)):04d}", regex=True)
    print(df.shape)
    print(df.head())
    return df


def get_prote(source_file_name_no_imputation, source_file_name_imputation, result_name):
    df_NO_imput = load_excel(source_file_name_no_imputation, 'proteins', 'Accession')
    cols = df_NO_imput.columns.tolist()
    print(df_NO_imput.columns.tolist())
    print(len(cols))
    high_ratio_cols = []
    for col in cols:
        null_ratio = df_NO_imput[col].isnull().mean()
        if null_ratio <= 0.5:
            high_ratio_cols.append(col)
    print(high_ratio_cols)
    print(len(high_ratio_cols))

    df_imput = load_excel(source_file_name_imputation, 'proteins', 'Accession')
    df_imput = df_imput[high_ratio_cols]
    for col in high_ratio_cols[1:]: # ID 列不用计算
        df_imput[col] = 2 ** df_imput[col]
    df_imput.to_excel(data_path + result_name+".xlsx", index=None)


def get_Metabolism(source_file_name, result_name):
    df_Metabolism = load_excel(source_file_name, 0, 'Compounds')  # 对应 MWBD-24-212-a\1.Data_Assess\all_group\all_sample_data.xlsx
    df_Metabolism.to_excel(data_path + result_name+".xlsx", index=None)


def get_Hae_Bio():
    df = pd.read_excel(data_path + "司秋杰样本筛选_匹配血常规.xlsx", sheet_name="Sheet1")
    df.rename(columns={'患者编号': 'ID'}, inplace=True)
    df['ID'] = df['ID'].str.replace(r'^(?:WH_D|WH-D)?D?(\d+)$', lambda m: f"D{int(m.group(1)):04d}", regex=True)
    hae_bio_cols = pd.read_excel(data_path + "司秋杰样本筛选_匹配血常规.xlsx", sheet_name="注释")["缩写"]
    hae_bio_cols = hae_bio_cols.dropna().tolist()

    df2 = pd.read_excel(data_path + "司秋杰样本筛选_加生化.xlsx", sheet_name="Sheet1")
    df2.rename(columns={'患者编号': 'ID'}, inplace=True)
    df2['ID'] = df2['ID'].str.replace(r'^(?:WH_D|WH-D)?D?(\d+)$', lambda m: f"D{int(m.group(1)):04d}", regex=True)

    cols_df, cols_df2 = df.columns.tolist(), df2.columns.tolist()
    diff_cols = list(set(cols_df2) - set(cols_df))
    print("diff_cols", len(diff_cols), diff_cols)
    hae_bio_cols = hae_bio_cols+diff_cols
    hae_bio_cols.remove('ALB') # conflict with prote feature
    print("hae_bio_cols", len(hae_bio_cols), hae_bio_cols)
    df2 = df2[['ID']+diff_cols]
    df = pd.merge(df, df2, how='inner', on='ID', sort=True, suffixes=('_x', '_y'), copy=True, indicator=False)
    df = df[sorted(df.columns)]
    df.to_excel(data_path + "Hae_Bio.xlsx", index=None)


if __name__ == '__main__':
    build_Prote_uniprot_mapping()
    bulid_Metabolism_compound_mapping()

    get_Metabolism(source_data_path+'MWBD-24-212-a/1.Data_Assess/all_group/all_sample_data.xlsx', 'Metabolism_Batch2024')
    get_Metabolism(source_data_path+'26042329-138-metabolism/1.Data_Assess/all_group/all_sample_data.xlsx', 'Metabolism_Batch2026')

    get_prote(source_data_path+'24121801_MSM-10_ProjectData/1.data/supplementary/summary.proteins.xlsx',
        source_data_path+'24121801_MSM-10_ProjectData/1.data/1.quantification/summary.quantification.xlsx',
        'Prote_Batch2024')
    get_prote(source_data_path + '26040303_MSM-10_ProjectData/1.data/supplementary/summary.proteins.xlsx',
        source_data_path + '26040303_MSM-10_ProjectData/1.data/1.quantification/summary.quantification.xlsx',
        'Prote_Batch2026')

    get_Hae_Bio()


    cols = ['A0A075B6H7', 'A0A075B6I0', 'A0A075B6I9', 'A0A075B6J9', 'A0A075B6K4', 'A0A075B6K5', 'A0A075B6S5', 'A0A087WSX0', 'A0A087WSY6', 'A0A087WW87', 'A0A0A0MRZ8', 'A0A0A0MS15', 'A0A0B4J1U3', 'A0A0B4J1U7', 'A0A0B4J1V0', 'A0A0B4J1X5', 'A0A0B4J1Y8', 'A0A0B4J1Y9', 'A0A0C4DH25', 'A0A0C4DH29', 'A0A0C4DH31', 'A0A0C4DH33', 'A0A0C4DH36', 'A0A0C4DH38', 'A0A0C4DH67', 'A0A0C4DH73', 'A0A0J9YVY3', 'A1L4H1', 'A2NJV5', 'O00187', 'O00231', 'O00299', 'O00391', 'O00410', 'O00461', 'O00468', 'O00560', 'O14594', 'O14656', 'O14786', 'O14791', 'O14818', 'O14950', 'O14960', 'O15145', 'O15204', 'O15335', 'O43396', 'O43681', 'O43707', 'O43852', 'O43866', 'O60240', 'O60279', 'O60462', 'O60814', 'O75131', 'O75309', 'O75339', 'O75340', 'O75356', 'O75636', 'O75787', 'O75874', 'O75882', 'O94769', 'O94985', 'O95445', 'O95747', 'O95810', 'O95967', 'P00338', 'P00352', 'P00387', 'P00450', 'P00451', 'P00488', 'P00491', 'P00492', 'P00558', 'P00734', 'P00736', 'P00738', 'P00739', 'P00740', 'P00742', 'P00746', 'P00747', 'P00748', 'P00751', 'P01008', 'P01009', 'P01011', 'P01019', 'P01023', 'P01024', 'P01031', 'P01040', 'P01042', 'P01130', 'P01137', 'P01591', 'P01593', 'P01597', 'P01599', 'P01602', 'P01619', 'P01700', 'P01701', 'P01703', 'P01709', 'P01717', 'P01718', 'P01721', 'P01743', 'P01764', 'P01768', 'P01780', 'P01782', 'P01833', 'P01834', 'P01859', 'P01860', 'P01861', 'P01871', 'P01876', 'P01889', 'P02533', 'P02538', 'P02647', 'P02649', 'P02652', 'P02654', 'P02655', 'P02656', 'P02671', 'P02675', 'P02679', 'P02730', 'P02741', 'P02743', 'P02745', 'P02746', 'P02747', 'P02748', 'P02749', 'P02750', 'P02751', 'P02753', 'P02760', 'P02763', 'P02765', 'P02766', 'P02768', 'P02774', 'P02775', 'P02776', 'P02786', 'P02787', 'P02788', 'P02790', 'P02792', 'P03952', 'P04003', 'P04004', 'P04040', 'P04070', 'P04083', 'P04114', 'P04180', 'P04196', 'P04217', 'P04264', 'P04275', 'P04278', 'P04406', 'P04430', 'P04439', 'P04632', 'P04792', 'P04899', 'P04908', 'P05067', 'P05089', 'P05090', 'P05106', 'P05107', 'P05109', 'P05121', 'P05141', 'P05154', 'P05155', 'P05156', 'P05164', 'P05387', 'P05388', 'P05452', 'P05543', 'P05546', 'P05556', 'P06276', 'P06310', 'P06312', 'P06396', 'P06576', 'P06681', 'P06702', 'P06727', 'P06733', 'P06753', 'P06858', 'P07195', 'P07225', 'P07237', 'P07339', 'P07355', 'P07357', 'P07358', 'P07359', 'P07360', 'P07384', 'P07437', 'P07478', 'P07585', 'P07711', 'P07737', 'P07741', 'P07900', 'P07910', 'P07942', 'P07996', 'P08134', 'P08185', 'P08238', 'P08253', 'P08254', 'P08294', 'P08311', 'P08319', 'P08493', 'P08514', 'P08519', 'P08567', 'P08571', 'P08575', 'P08603', 'P08697', 'P08709', 'P08779', 'P08833', 'P09104', 'P09172', 'P09211', 'P09486', 'P09493', 'P09603', 'P09619', 'P09871', 'P0C0L4', 'P0C0L5', 'P0DJI8', 'P0DJI9', 'P0DMV8', 'P0DOX2', 'P0DOX3', 'P0DOX5', 'P0DOX6', 'P0DOX7', 'P0DOX8', 'P0DOY3', 'P0DP23', 'P0DTE1', 'P0DTE7', 'P10124', 'P10451', 'P10599', 'P10643', 'P10645', 'P10909', 'P11021', 'P11047', 'P11142', 'P11166', 'P11169', 'P11215', 'P11226', 'P11277', 'P11362', 'P11597', 'P12035', 'P12109', 'P12111', 'P12259', 'P12273', 'P12814', 'P12830', 'P12955', 'P13224', 'P13473', 'P13489', 'P13497', 'P13591', 'P13611', 'P13645', 'P13647', 'P13667', 'P13671', 'P13727', 'P13796', 'P13929', 'P14314', 'P14543', 'P14618', 'P14625', 'P14770', 'P14923', 'P15169', 'P15291', 'P15531', 'P15814', 'P15924', 'P16070', 'P16112', 'P16157', 'P16284', 'P16671', 'P16871', 'P17655', 'P17936', 'P17980', 'P18206', 'P18428', 'P18827', 'P19013', 'P19021', 'P19320', 'P19652', 'P19823', 'P19827', 'P19971', 'P20073', 'P20618', 'P20851', 'P21333', 'P21810', 'P21926', 'P21980', 'P22105', 'P22223', 'P22352', 'P22735', 'P22792', 'P22891', 'P23083', 'P23142', 'P23229', 'P23280', 'P23284', 'P23381', 'P23470', 'P23471', 'P23528', 'P24043', 'P24593', 'P24821', 'P24844', 'P24855', 'P25311', 'P25705', 'P25786', 'P25787', 'P25788', 'P25789', 'P26022', 'P26038', 'P26641', 'P26927', 'P27105', 'P27169', 'P27797', 'P27824', 'P28065', 'P28066', 'P28070', 'P28072', 'P28074', 'P29122', 'P29401', 'P29508', 'P29622', 'P30041', 'P30043', 'P30101', 'P30153', 'P31151', 'P31944', 'P32119', 'P33151', 'P33908', 'P35030', 'P35052', 'P35443', 'P35527', 'P35542', 'P35555', 'P35579', 'P35858', 'P35908', 'P36955', 'P37802', 'P37840', 'P39059', 'P39060', 'P40197', 'P40227', 'P40306', 'P40926', 'P41222', 'P42357', 'P42785', 'P43251', 'P43652', 'P48426', 'P48735', 'P48740', 'P49368', 'P49641', 'P49720', 'P49721', 'P49746', 'P49747', 'P49908', 'P49913', 'P50502', 'P51149', 'P51693', 'P51884', 'P52565', 'P53634', 'P55010', 'P55056', 'P55058', 'P55072', 'P55103', 'P55209', 'P55285', 'P55290', 'P55291', 'P55786', 'P56537', 'P58166', 'P60174', 'P60660', 'P60709', 'P60842', 'P60900', 'P60953', 'P60985', 'P61026', 'P61106', 'P61204', 'P61224', 'P61604', 'P61626', 'P61981', 'P62136', 'P62191', 'P62258', 'P62333', 'P62805', 'P62826', 'P62937', 'P63104', 'P67936', 'P68104', 'P68366', 'P68371', 'P68871', 'P69905', 'P78417', 'P78509', 'P78539', 'P80108', 'P80188', 'P80748', 'P81605', 'P98066', 'P98095', 'P98160', 'Q00610', 'Q01518', 'Q02413', 'Q02487', 'Q02818', 'Q02952', 'Q03591', 'Q04695', 'Q04721', 'Q04917', 'Q05707', 'Q06033', 'Q06481', 'Q06828', 'Q07954', 'Q07960', 'Q08188', 'Q08380', 'Q08431', 'Q08554', 'Q08830', 'Q0VD83', 'Q12797', 'Q12805', 'Q12913', 'Q12931', 'Q13103', 'Q13162', 'Q13200', 'Q13201', 'Q13228', 'Q13418', 'Q13421', 'Q13477', 'Q13509', 'Q13790', 'Q13822', 'Q13835', 'Q13867', 'Q14112', 'Q14126', 'Q14166', 'Q14393', 'Q14515', 'Q14517', 'Q14520', 'Q14574', 'Q14624', 'Q14697', 'Q14766', 'Q14974', 'Q15063', 'Q15084', 'Q15113', 'Q15165', 'Q15166', 'Q15293', 'Q15435', 'Q15485', 'Q15517', 'Q15582', 'Q15691', 'Q15942', 'Q16610', 'Q16706', 'Q16769', 'Q4LDE5', 'Q53H76', 'Q53RD9', 'Q53RT3', 'Q5D862', 'Q5JRA6', 'Q5SZK8', 'Q6E0U4', 'Q6EMK4', 'Q6KB66', 'Q6P4E1', 'Q6Q788', 'Q6UVK1', 'Q6UWD8', 'Q6UX71', 'Q6UXD5', 'Q6V0I7', 'Q6YHK3', 'Q76LX8', 'Q7LGC8', 'Q7Z5L7', 'Q7Z794', 'Q7Z7G0', 'Q86SQ4', 'Q86TH1', 'Q86UD1', 'Q86UX7', 'Q86VP6', 'Q8IUK5', 'Q8IUX7', 'Q8IW75', 'Q8IXL6', 'Q8IZF2', 'Q8IZP7', 'Q8N128', 'Q8N1N4', 'Q8N2S1', 'Q8N3T1', 'Q8NBJ4', 'Q8NBP7', 'Q8NBS9', 'Q8NEX9', 'Q8NI99', 'Q8TDL5', 'Q8TER0', 'Q8WUA8', 'Q8WUJ3', 'Q8WUM4', 'Q8WVV4', 'Q8WWA0', 'Q8WWZ8', 'Q92187', 'Q92673', 'Q92743', 'Q92820', 'Q92859', 'Q92954', 'Q96DA0', 'Q96IY4', 'Q96JQ0', 'Q96KN2', 'Q96KP4', 'Q96P63', 'Q96PD5', 'Q96QR1', 'Q99436', 'Q99542', 'Q99715', 'Q99983', 'Q9BQE3', 'Q9BRK5', 'Q9BS26', 'Q9BT78', 'Q9BUN1', 'Q9BWP8', 'Q9BXN1', 'Q9BYE9', 'Q9BYH1', 'Q9C0C9', 'Q9GZT8', 'Q9GZZ8', 'Q9H159', 'Q9H173', 'Q9H1B5', 'Q9H251', 'Q9H4B7', 'Q9H4M9', 'Q9H853', 'Q9H8L6', 'Q9HBI1', 'Q9HCL0', 'Q9HCU0', 'Q9HCY8', 'Q9HD89', 'Q9HDC9', 'Q9NPG4', 'Q9NQ79', 'Q9NQC3', 'Q9NR99', 'Q9NRA1', 'Q9NRN5', 'Q9NT62', 'Q9NY65', 'Q9NYQ6', 'Q9NZ08', 'Q9NZK5', 'Q9NZP8', 'Q9NZT1', 'Q9UBP4', 'Q9UBW5', 'Q9UBX5', 'Q9UEW3', 'Q9UGM3', 'Q9UGM5', 'Q9UHG3', 'Q9UK55', 'Q9ULI3', 'Q9ULV4', 'Q9UM47', 'Q9UNW1', 'Q9UP79', 'Q9Y240', 'Q9Y274', 'Q9Y277', 'Q9Y287', 'Q9Y2Y8', 'Q9Y490', 'Q9Y4L1', 'Q9Y5C1', 'Q9Y646', 'Q9Y6C2', 'Q9Y6E0', 'Q9Y6R7', 'Q9Y6Z7']
    mapping = pd.read_csv(result_path + 'uniprot2symbol.csv', dtype=str)
    col_map = set(mapping.drop_duplicates('uniprot')['uniprot'].tolist())
    print(list(set(cols)-col_map))



