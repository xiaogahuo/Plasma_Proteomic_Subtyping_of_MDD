from SUtils import *


def PHQ_plot():
    df = pd.read_csv(data_path + 'ALL.csv')
    for col in c_Prote20:
        plot_violin(df, col, [col], 3, 4, ['HC', 'MDD'], 'Prote')

    for col in c_NMR20:
        plot_violin(df, col, [col], 3, 4, ['HC', 'MDD'], 'NMR')


if __name__ == '__main__':
    PHQ_plot()