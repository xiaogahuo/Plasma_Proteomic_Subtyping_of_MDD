#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Proteomics GO / KEGG Enrichment & GSEA Analysis
Input  : GO_KEGG_sig_cols_Test_Prote&Metabolism_3components.xlsx
Output : ./results/{GO,KEGG,GSEA}_*.csv  +  ./results/*.png
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gseapy as gp
from gseapy import Biomart
from SUtils import *


# 显著性阈值
PADJ_CUTOFF  = 0.05
FC_CUTOFF    = 1.0                         # |log2FC| > 1

# Enrichr 基因集库
GENE_SETS    = [
    "GO_Biological_Process_2023",
    "KEGG_2021_Human",
]

# 绘图风格
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.size"      : 10,
    "axes.titlesize" : 12,
    "figure.dpi"     : 300,
    "savefig.dpi"    : 300,
    "savefig.bbox"   : "tight",
})


# ----- 可视化：条形图 + 气泡图（每个基因集） -----
def plot_enrichment(OUT_DIR, res_df, title_prefix, fname_prefix, top_n=15):
    if res_df is None or res_df.empty:
        return
    df_plot = res_df.head(top_n).copy()
    df_plot["-log10(adj.P)"] = -np.log10(df_plot["Adjusted P-value"])
    df_plot["Term_short"] = df_plot["Term"].str.slice(0, 60)

    # 条形图
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(df_plot))))
    sns.barplot(
        data=df_plot.sort_values("-log10(adj.P)"),
        y="Term_short", x="-log10(adj.P)",
        hue="-log10(adj.P)", palette="viridis", dodge=False, ax=ax,
    )
    ax.set_title(f"{title_prefix} (Top {top_n})")
    ax.set_xlabel("-log10(Adjusted P-value)")
    ax.set_ylabel("")
    ax.legend_.remove() if ax.legend_ else None
    fig.savefig(f"{OUT_DIR}/{fname_prefix}_barplot.png")
    plt.close(fig)

    # 气泡图
    df_plot["GeneRatio_num"] = df_plot["Overlap"].str.split("/").str[0].astype(int)
    df_plot["GeneRatio_den"] = df_plot["Overlap"].str.split("/").str[1].astype(int)
    df_plot["GeneRatio"] = df_plot["GeneRatio_num"] / df_plot["GeneRatio_den"]

    fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(df_plot))))
    scatter = ax.scatter(
        df_plot["GeneRatio"], df_plot["Term_short"],
        s=df_plot["GeneRatio_num"] * 20,
        c=df_plot["-log10(adj.P)"], cmap="viridis",
        edgecolors="black", linewidth=0.5,
    )
    ax.set_title(f"{title_prefix} (Top {top_n})")
    ax.set_xlabel("Gene Ratio")
    ax.set_ylabel("")
    plt.colorbar(scatter, label="-log10(Adj. P)")
    fig.savefig(f"{OUT_DIR}/{fname_prefix}_dotplot.png")
    plt.close(fig)


def perform(INPUT_FILE, CLUSTER_NAME):
    OUT_DIR = result_path+f"{INPUT_FILE}/{CLUSTER_NAME}/Prote/"
    os.makedirs(OUT_DIR, exist_ok=True)
    # ======================== 1. 读取 & 筛选数据 ========================
    print(">>> 读取数据 ...")
    df = pd.read_excel(result_path+INPUT_FILE+".xlsx", sheet_name=CLUSTER_NAME)
    prote = df[df["category"] == "Prote"].copy()
    print(f" Prote 条目数: {len(prote)}")

    # 基本清洗：删除缺失值
    prote = prote.dropna(subset=["col", "foldchange", "P.Value", "adj.P.Val"])
    prote["col"] = prote["col"].astype(str).str.strip()

    # ======================== 2. UniProt ID → Gene Symbol ========================
    print(">>> 转换 UniProt ID → Gene Symbol ...")
    # 方法 B：手动提供映射文件（uniprot,symbol 两列）
    mapping = pd.read_csv(result_path+'uniprot2symbol.csv', dtype=str)
    mapping = mapping[["uniprot", "symbol"]].copy()
    mapping["uniprot"] = mapping["uniprot"].astype(str).str.strip()
    mapping["symbol"] = mapping["symbol"].astype(str).str.strip()

    mapping = mapping[
        (mapping["uniprot"] != "") &
        (mapping["symbol"] != "") &
        (mapping["uniprot"].str.lower() != "nan") &
        (mapping["symbol"].str.lower() != "nan")
        ]
    mapping = mapping.dropna(subset=["uniprot", "symbol"])
    mapping = mapping.drop_duplicates("uniprot", keep="first")

    prote = prote.merge(mapping, left_on="col", right_on="uniprot", how="left")
    # ======================== 3. 定义显著蛋白 & 背景 ========================
    # 显著上调/下调蛋白
    # sig_up   = prote[(prote["adj.P.Val"] < PADJ_CUTOFF) & (prote["foldchange"] >  FC_CUTOFF)]
    # sig_down = prote[(prote["adj.P.Val"] < PADJ_CUTOFF) & (prote["foldchange"] < -FC_CUTOFF)]
    sig_up   = prote[(prote["foldchange"] >  FC_CUTOFF)]
    sig_down = prote[(prote["foldchange"] < -FC_CUTOFF)]
    sig_all  = pd.concat([sig_up, sig_down]).drop_duplicates("symbol")

    background = prote["symbol"].dropna().unique().tolist()
    sig_genes  = sig_all["symbol"].dropna().unique().tolist()
    # print(f"    显著蛋白 (adj.P < {PADJ_CUTOFF} & |FC| > {FC_CUTOFF}): {len(sig_genes)}")
    print(f"    显著蛋白 (|FC| > {FC_CUTOFF}): {len(sig_genes)}")

    # 保存显著蛋白列表
    pd.DataFrame({"symbol": sig_genes, "direction": np.where(
        prote.set_index("symbol").loc[sig_genes, "foldchange"] > 0, "Up", "Down"
    )}).to_csv(f"{OUT_DIR}/significant_proteins.csv", index=False)

    # ======================== 4. GO / KEGG 富集分析 ========================
    print(">>> GO / KEGG 富集分析 ...")
    enr_results = {}
    for gs in GENE_SETS:
        try:
            enr = gp.enrichr(
                gene_list   = sig_genes,
                gene_sets   = gs,
                background  = background,
                organism    = "human",
                outdir      = None,
                cutoff      = 1.0,               # 保留所有结果，后续筛选
            )
            res = enr.results
            res = res.sort_values("Adjusted P-value")
            res = res[res["Adjusted P-value"] < PADJ_CUTOFF]
            enr_results[gs] = res
            # 保存
            fname = gs.replace(" ", "_").replace("/", "_")
            res.to_csv(f"{OUT_DIR}/{fname}_enrichment.csv", index=False)
            print(f"    {gs}: {len(res)} 显著条目")
        except Exception as e:
            print(f"    {gs} 富集失败: {e}")

    for gs, res in enr_results.items():
        prefix = gs.replace(" ", "_").replace("/", "_")
        plot_enrichment(OUT_DIR, res, f"{gs} Enrichment", f"{prefix}")

    # ======================== 5. GSEA (prerank) ========================
    print(">>> GSEA 分析 ...")

    # 构建排名向量：-log10(P) * sign(foldchange)
    prote_gsea = prote.copy()
    prote_gsea["rank_metric"] = -np.log10(prote_gsea["P.Value"]) * np.sign(prote_gsea["foldchange"])
    prote_gsea = prote_gsea.dropna(subset=["symbol", "rank_metric"])
    prote_gsea = prote_gsea.sort_values("rank_metric", ascending=False)
    rank_df = prote_gsea[["symbol", "rank_metric"]].drop_duplicates("symbol")
    rank_df = rank_df.set_index("symbol")["rank_metric"]

    # 保存排名
    rank_df.to_csv(f"{OUT_DIR}/GSEA_rank_metric.csv", header=["rank_metric"])

    gsea_results = {}
    for gs in GENE_SETS:
        try:
            gs_obj = gp.prerank(
                rnk          = rank_df,
                gene_sets    = gs,
                outdir       = None,
                permutation_num = 1000,
                min_size     = 15,
                max_size     = 500,
                seed         = 42,
                threads      = 4,
            )
            res = gs_obj.res2d
            res = res.sort_values("NES", ascending=False)
            gsea_results[gs] = res
            fname = gs.replace(" ", "_").replace("/", "_") + "_GSEA.csv"
            res.to_csv(f"{OUT_DIR}/{fname}", index=False)
            print(f"    {gs} GSEA 完成: {len(res)} 通路")
        except Exception as e:
            print(f"    {gs} GSEA 失败: {e}")

    # ----- GSEA 可视化：条形图（Top 10 正/负 NES） -----
    for gs, res in gsea_results.items():
        if res is None or res.empty:
            continue
        # 筛选显著 (FDR < 0.25)
        res_sig = res[res["FDR q-val"] < 0.25].copy()
        if res_sig.empty:
            res_sig = res.copy()   # 若无显著则用全部

        top_pos = res_sig.nlargest(10, "NES")
        top_neg = res_sig.nsmallest(10, "NES")
        top = pd.concat([top_pos, top_neg]).sort_values("NES")

        fig, ax = plt.subplots(figsize=(8, 8))
        colors = ["#d73027" if x > 0 else "#4575b4" for x in top["NES"]]
        # r'\s*\(.*?\)' 匹配可能存在的空格、左括号、任意内容、右括号
        clean_terms = top["Term"].str.replace(r'\s*\(.*?\)', '', regex=True).str.strip()
        ax.barh(clean_terms.str.slice(0, 50), top["NES"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Normalized Enrichment Score (NES)")
        # ax.set_title(f"{gs} GSEA (Top 10 Up / Top 10 Down)")
        fig.savefig(f"{OUT_DIR}/{gs.replace(' ', '_')}_GSEA_barplot.png")
        plt.close(fig)

    # ======================== 6. 打印汇总 ========================
    print("\n========== 分析完成 ==========")
    print(f"结果目录: {os.path.abspath(OUT_DIR)}")
    for gs in GENE_SETS:
        tag = gs.replace(" ", "_")
        enr_file = f"{OUT_DIR}/{tag}_enrichment.csv"
        gsea_file = f"{OUT_DIR}/{tag}_GSEA.csv"
        if os.path.exists(enr_file):
            print(f"  {gs} 富集: {enr_file}")
        if os.path.exists(gsea_file):
            print(f"  {gs} GSEA: {gsea_file}")


if __name__ == '__main__':
    INPUT_FILE = "GO_KEGG_sig_cols_Test_Prote_2components"
    perform(INPUT_FILE, 'HC_vs_Subtype1')
    perform(INPUT_FILE, 'HC_vs_Subtype2')
    perform(INPUT_FILE, 'Subtype1_vs_Subtype2')

    INPUT_FILE = "GO_KEGG_sig_cols_Discovery_Prote_2components"
    perform(INPUT_FILE, 'HC_vs_Subtype1')
    perform(INPUT_FILE, 'HC_vs_Subtype2')
    perform(INPUT_FILE, 'Subtype1_vs_Subtype2')


