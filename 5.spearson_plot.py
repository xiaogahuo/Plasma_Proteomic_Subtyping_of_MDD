from scipy.stats import spearmanr
from SUtils import *

df = pd.read_csv(data_path+'ALL.csv')
df_MDD = df[df['GROUP']=='MDD']
print(df.head())
print(df.columns.tolist())

if not os.path.exists(result_path + "spearmanr_pngs/"):
    os.makedirs(result_path + "spearmanr_pngs/")

cols_scales = ['HAMD-17', 'HAMA-14', 'PHQ-9', 'GAD-7', 'PHQ-15']
# for bio in c_Prote20:
#     for sc in cols_scales:
#         s_MDD, p_MDD = spearmanr(df_MDD[sc].values, df_MDD[bio].values)
#         print(bio, sc, s_MDD, p_MDD)
#         sns.lmplot(x=sc, y=bio, data=df_MDD) # lowess=True # uncomment if you would prefer a lowess curve to a linear curve
#         plt.savefig(result_path+f"spearmanr_pngs/Prote/{sc}_{bio}.png")
#         plt.close()

for bio in c_NMR20:
    for sc in cols_scales:
        s_MDD, p_MDD = spearmanr(df_MDD[sc].values, df_MDD[bio].values)
        print(bio, sc, s_MDD, p_MDD)
        sns.lmplot(x=sc, y=bio, data=df_MDD) # lowess=True # uncomment if you would prefer a lowess curve to a linear curve
        plt.savefig(result_path+f"spearmanr_pngs/NMR/{sc}_{bio}.png")
        plt.close()
#

