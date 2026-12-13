#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Metabolomics KEGG enrichment & GSEA analysis
Input:
  - GO_KEGG_sig_cols_Discovery_Prote&Metabolism_3components.xlsx
  - compound2CID.csv
Output:
  - KEGG_enrichment_results.csv
  - GSEA_prerank_results.csv
  - kegg_enrichment_barplot.png
  - kegg_enrichment_dotplot.png
  - gsea_prerank_top_pathways.png
"""

import os
import sys
import time
import re
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import hypergeom, fisher_exact
from statsmodels.stats.multitest import multipletests
import gseapy as gp
from SUtils import *

warnings.filterwarnings("ignore")

ORGANISM = "hsa"               # 人类 KEGG 通路
KEGG_BASE = "https://rest.kegg.jp"

# KEGG API 请求间隔（秒），避免被限流
KEGG_SLEEP = 0.3
# 每次 link 请求最多 10 个条目（KEGG 限制）
KEGG_BATCH_SIZE = 10

# 显著性阈值
PADJ_CUTOFF  = 0.05
FC_CUTOFF    = 1.0                         # |log2FC| > 1


# ==================== 1. 读取数据 & CID 映射 ====================
def load_metabolism_data(excel_path: str, sheet: str) -> pd.DataFrame:
    """
    读取 Excel，筛选 category == 'Metabolism' 的行，
    保留 col(化合物名称)、foldchange、P.Value、adj.P.Val。
    """
    df = pd.read_excel(excel_path, sheet_name=sheet)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["category"].astype(str).str.strip() == "Metabolism"].copy()
    df["col"] = df["col"].astype(str).str.strip()
    df = df[df["col"] != ""].drop_duplicates(subset="col")
    return df[["col", "foldchange", "P.Value", "adj.P.Val"]].reset_index(drop=True)


def load_cid_mapping(cid_path: str) -> dict:
    """
    读取 compound2CID.csv，返回 {compound_name: CID}。
    CID 为 '-' 的不保留。
    """
    cid_df = pd.read_csv(cid_path)
    cid_df.columns = [c.strip() for c in cid_df.columns]
    # 兼容列名可能为 Compounds / cpd_ID
    name_col = [c for c in cid_df.columns if "Compound" in c or "compound" in c][0]
    id_col = [c for c in cid_df.columns if "ID" in c or "CID" in c or "cpd_ID" in c][0]
    mapping = {}
    for _, row in cid_df.iterrows():
        name = str(row[name_col]).strip()
        cid = str(row[id_col]).strip()
        if cid and cid != "-" and not pd.isna(cid):
            mapping[name] = cid
    return mapping


# ==================== 2. KEGG 通路注释（基于 CID） ====================
def kegg_link_pathway(cids: list) -> dict:
    """
    使用 KEGG REST API link/pathway 批量查询 CID 对应的通路。
    返回 {CID: set(pathway_ids)}。
    """
    cid2pathways = defaultdict(set)
    for i in range(0, len(cids), KEGG_BATCH_SIZE):
        batch = cids[i: i + KEGG_BATCH_SIZE]
        query = "+".join([f"cpd:{c}" for c in batch])
        url = f"{KEGG_BASE}/link/pathway/{query}"
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            for line in resp.text.strip().split("\n"):
                # print(f"line:{line}")
                if not line.strip():
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                cpd_full = parts[0].replace("cpd:", "").strip()
                path_full = parts[1].strip()
                # path_full 形如 path:hsa00010 / map00010
                path_id = re.sub(r"^(path:|map:|hsa)", "", path_full).strip()
                # print(f"cpd_full: {cpd_full}, path_id:{path_id}")
                cid2pathways[cpd_full].add(path_id)
        except Exception as e:
            print(f"[WARN] KEGG link 请求失败: {batch[:3]}... {e}")
        time.sleep(KEGG_SLEEP)
    return cid2pathways


def get_pathway_names(pathway_ids: set) -> dict:
    """
    获取通路 ID 对应的可读名称。
    优先从 KEGG get 请求解析，失败则返回 ID 本身。
    """
    names = {}
    # KEGG 一次最多 10 个
    pids = list(pathway_ids)
    for i in range(0, len(pids), 10):
        batch = pids[i: i + 10]
        url = f"{KEGG_BASE}/get/{'+'.join([f'path:{ORGANISM}{p}' for p in batch])}"
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            for block in resp.text.split("///"):
                lines = [l for l in block.strip().split("\n") if l.strip()]
                if not lines:
                    continue
                entry = None
                name = None
                for l in lines:
                    if l.startswith("ENTRY"):
                        entry = l.split()[1].strip()
                    if l.startswith("NAME"):
                        name = l.replace("NAME", "", 1).strip().split(";")[0].strip()
                if entry and name:
                    pid = re.sub(rf"^(path:|map:|{ORGANISM})", "", entry).strip()
                    names[pid] = name
        except Exception:
            pass
        time.sleep(KEGG_SLEEP)
    for p in pathway_ids:
        names.setdefault(p, p)
    return names


# ==================== 3. 超几何检验富集分析（ORA） ====================
def perform_kegg_enrichment(
    input_cids: list,
    cid2pathways: dict,
    pathway_names: dict,
    background_cids: set = None,
) -> pd.DataFrame:
    """
    超几何检验：
      - 输入代谢物集合：input_cids
      - 背景：所有在 KEGG 中有通路注释的 CID（或手动指定）
      - 对每个通路计算 P 值，BH-FDR 校正。
    """
    if background_cids is None:
        background_cids = set(cid2pathways.keys())

    input_set = set(input_cids) & set(background_cids)
    if not input_set:
        print("[ERROR] 输入 CID 与背景无交集，富集分析跳过。")
        return pd.DataFrame()

    # 背景中每个通路的代谢物集合
    pathway2cids = defaultdict(set)
    for cid, paths in cid2pathways.items():
        if cid not in background_cids:
            continue
        for p in paths:
            pathway2cids[p].add(cid)

    N = len(background_cids)          # 背景总数
    n = len(input_set)                 # 输入命中数

    records = []
    for pid, cids_in_path in pathway2cids.items():
        K = len(cids_in_path)
        if K == 0:
            continue
        hits = len(input_set & cids_in_path)
        if hits == 0:
            continue
        # 超几何检验：P(X >= hits)
        pval = hypergeom.sf(hits - 1, N, K, n)
        records.append({
            "Pathway_ID": pid,
            "Pathway_Name": pathway_names.get(pid, pid),
            "Input_Hits": hits,
            "Pathway_Size": K,
            "Background_Size": N,
            "Input_Size": n,
            "PValue": pval,
            "Fold_Enrichment": (hits / n) / (K / N) if K > 0 and n > 0 else np.nan,
        })

    if not records:
        return pd.DataFrame()

    res = pd.DataFrame(records)
    # BH-FDR
    _, res["FDR"], _, _ = multipletests(res["PValue"], method="fdr_bh")
    res = res.sort_values("PValue").reset_index(drop=True)
    return res


# ==================== 4. 构建 GMT 文件（KEGG 通路 → CID 集合） ====================
def build_gmt_from_cid2pathways(
    cid2pathways: dict,
    pathway_names: dict,
    gmt_path: Path,
) -> str:
    """
    将 CID 形式的通路映射写成 GMT 文件，供 gseapy.prerank 使用。
    每行格式：Pathway_Name\tDescription\tCID1\tCID2\t...
    """
    pathway2cids = defaultdict(set)
    for cid, paths in cid2pathways.items():
        for p in paths:
            pathway2cids[p].add(cid)

    with open(gmt_path, "w", encoding="utf-8") as f:
        for pid, cids in pathway2cids.items():
            if len(cids) < 2:          # GSEA 通常要求基因集至少 2 个成员
                continue
            pname = pathway_names.get(pid, pid)
            # 避免名称中的制表符破坏格式
            pname = pname.replace("\t", " ").strip()
            members = "\t".join(sorted(cids))
            f.write(f"{pname}\t{pid}\t{members}\n")
    print(f"[INFO] GMT 已写入: {gmt_path}")
    return str(gmt_path)


# ==================== 5. GSEA prerank ====================
def run_gsea_prerank(
    df_fc: pd.DataFrame,
    cid_mapping: dict,
    gmt_path: str,
    outdir: Path,
) -> pd.DataFrame:
    """
    使用 gseapy.prerank 进行基于 CID 的预排序 GSEA。
    输入 rnk：CID + foldchange，按 foldchange 降序。
    """
    # 将化合物名转为 CID
    records = []
    for _, row in df_fc.iterrows():
        name = row["col"]
        cid = cid_mapping.get(name)
        if cid:
            records.append({"CID": cid, "foldchange": row["foldchange"]})
    rnk_df = pd.DataFrame(records).drop_duplicates(subset="CID")
    rnk_df = rnk_df.sort_values("foldchange", ascending=False)
    if len(rnk_df) < 5:
        print("[WARN] 用于 GSEA 的 CID 少于 5 个，GSEA 可能无意义或报错。")

    rnk_path = outdir + "gsea_input.rnk"
    rnk_df.to_csv(rnk_path, sep="\t", header=False, index=False)

    try:
        pre_res = gp.prerank(
            rnk=str(rnk_path),
            gene_sets=gmt_path,
            outdir=str(outdir + "gsea_prerank"),
            permutation_num=1000,
            min_size=2,
            max_size=500,
            seed=123,
            verbose=False,
        )
        res_df = pre_res.res2d.copy()
    except Exception as e:
        print(f"[ERROR] GSEA prerank 失败: {e}")
        return pd.DataFrame()

    # 标准化列名
    res_df.columns = [c.strip().replace(" ", "_") for c in res_df.columns]
    return res_df


# ==================== 6. 可视化 ====================
def plot_enrichment_bar(res: pd.DataFrame, outpath: Path, top_n: int = 15):
    """KEGG 富集条形图：按 -log10(FDR) 排序。"""
    if res.empty:
        return
    plot_df = res.copy()
    plot_df["neglog10FDR"] = -np.log10(plot_df["FDR"].clip(lower=1e-300))
    plot_df = plot_df.sort_values("neglog10FDR", ascending=False).head(top_n)
    plot_df = plot_df.sort_values("neglog10FDR", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(6, 0.4 * len(plot_df))))
    colors = sns.color_palette("viridis", n_colors=len(plot_df))
    bars = ax.barh(plot_df["Pathway_Name"], plot_df["neglog10FDR"], color=colors)
    ax.set_xlabel("-log10(FDR)")
    ax.set_title("KEGG Pathway Enrichment (Metabolism)")
    ax.axvline(-np.log10(0.05), color="red", linestyle="--", linewidth=0.8, label="FDR = 0.05")
    ax.legend(loc="lower right")
    for bar, val, hits in zip(bars, plot_df["neglog10FDR"], plot_df["Input_Hits"]):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"hits={hits}", va="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] 条形图已保存: {outpath}")


def plot_enrichment_dot(res: pd.DataFrame, outpath: Path, top_n: int = 20):
    """KEGG 富集气泡图：x=Fold Enrichment, size=Input Hits, color=-log10(FDR)。"""
    if res.empty:
        return
    plot_df = res.head(top_n).copy()
    plot_df["neglog10FDR"] = -np.log10(plot_df["FDR"].clip(lower=1e-300))

    fig, ax = plt.subplots(figsize=(10, max(6, 0.4 * len(plot_df))))
    scatter = ax.scatter(
        plot_df["Fold_Enrichment"],
        plot_df["Pathway_Name"],
        s=plot_df["Input_Hits"] * 20,
        c=plot_df["neglog10FDR"],
        cmap="viridis",
        edgecolors="black",
        linewidth=0.4,
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("-log10(FDR)")
    ax.set_xlabel("Fold Enrichment")
    ax.set_title("KEGG Pathway Enrichment Dot Plot")
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] 气泡图已保存: {outpath}")


def plot_gsea_summary(gsea_res: pd.DataFrame, outpath: Path, top_n: int = 15):
    """GSEA 结果条形图：按 NES 排序，颜色区分正/负富集。"""
    if gsea_res.empty:
        return
    # 尝试识别列名
    term_col = [c for c in gsea_res.columns if c.lower() in ("term", "pathway")][0]
    nes_col = [c for c in gsea_res.columns if c.lower() in ("nes",)][0]
    fdr_col = [c for c in gsea_res.columns if "fdr" in c.lower()][0]

    plot_df = gsea_res.copy()
    plot_df["NES_num"] = pd.to_numeric(plot_df[nes_col], errors="coerce")
    plot_df = plot_df.dropna(subset=["NES_num"])
    if plot_df.empty:
        return
    plot_df = plot_df.sort_values("NES_num", ascending=False)
    # 取正、负各前 top_n/2
    half = max(top_n // 2, 1)
    top_pos = plot_df.head(half)
    top_neg = plot_df.tail(half)
    plot_df = pd.concat([top_neg, top_pos]).sort_values("NES_num")

    fig, ax = plt.subplots(figsize=(10, max(6, 0.4 * len(plot_df))))
    colors = ["#d73027" if v > 0 else "#4575b4" for v in plot_df["NES_num"]]
    ax.barh(plot_df[term_col], plot_df["NES_num"], color=colors, edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Normalized Enrichment Score (NES)")
    ax.set_title("GSEA Prerank – Top Enriched KEGG Pathways")
    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] GSEA 汇总图已保存: {outpath}")


# ==================== 7. 主流程 ====================
def perform(INPUT_FILE, CLUSTER_NAME):
    OUTPUT_DIR = result_path + f"{INPUT_FILE}/{CLUSTER_NAME}/Metabolism/"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 60)
    print(OUTPUT_DIR)
    print("代谢组学 KEGG 富集 & GSEA 分析")

    # 1) 读取数据
    print("\n[1/6] 读取 Metabolism 数据 ...")
    df_metab = load_metabolism_data(result_path+INPUT_FILE+".xlsx", CLUSTER_NAME)
    print(f"  纳入 {len(df_metab)} 个 Metabolism 化合物")
    cid_map = load_cid_mapping(result_path + "compound2CID.csv")

    print("[2/6] 加载 CID 映射 ...")
    df_metab["CID"] = df_metab["col"].map(cid_map)
    all_mapped_df = df_metab.dropna(subset=["CID"]).copy()
    all_unmapped = df_metab["CID"].isna().sum()
    print(f" ALL: 成功映射 {len(all_mapped_df)} 个，未映射 {all_unmapped} 个 for GSEA")
    all_mapped_df.to_csv(OUTPUT_DIR + "all_mapped_metabolites_with_CID.csv", index=False)
    bg_cids = all_mapped_df["CID"].unique().tolist()
    print(f"ALL:  唯一 CID 数: {len(bg_cids)}")

    # sig_up = df_metab[(df_metab["adj.P.Val"] < PADJ_CUTOFF) & (df_metab["foldchange"] > FC_CUTOFF)]
    # sig_down = df_metab[(df_metab["adj.P.Val"] < PADJ_CUTOFF) & (df_metab["foldchange"] < -FC_CUTOFF)]
    sig_up = df_metab[(df_metab["foldchange"] > FC_CUTOFF)]
    sig_down = df_metab[(df_metab["foldchange"] < -FC_CUTOFF)]
    sig_df_metab = pd.concat([sig_up, sig_down])
    sig_df_metab["CID"] = sig_df_metab["col"].map(cid_map)
    mapped_df = sig_df_metab.dropna(subset=["CID"]).copy()
    unmapped = sig_df_metab["CID"].isna().sum()
    print(f"Significant:  成功映射 {len(mapped_df)} 个，未映射 {unmapped} 个")
    mapped_df.to_csv(OUTPUT_DIR + "mapped_metabolites_with_CID.csv", index=False)
    sig_cids = set(mapped_df["CID"].unique().tolist())
    print(f"Significant:  唯一 CID 数: {len(sig_cids)}")

    if len(sig_cids) == 0:
        print("[ERROR] 没有可用的 CID，请检查 compound2CID.csv 与化合物名称的匹配。")
        return

    # 3) KEGG 通路注释
    print("\n[3/6] 通过 KEGG REST API 获取 CID → Pathway 映射 ...")
    all_cid2path = kegg_link_pathway(sorted(bg_cids))
    # 同时获取所有出现过的通路的可读名称
    all_pids = set()
    for ps in all_cid2path.values():
        all_pids |= ps
    print(f"  命中 {len(all_cid2path)} 个 CID，涉及 {len(all_pids)} 条通路")
    path_names = get_pathway_names(all_pids) if all_pids else {}

    # 保存 CID–Pathway 映射
    map_rows = []
    for cid, pids in all_cid2path.items():
        for pid in pids:
            map_rows.append({"CID": cid, "Pathway_ID": pid, "Pathway_Name": path_names.get(pid, pid)})
    pd.DataFrame(map_rows).to_csv(OUTPUT_DIR + "cid_pathway_mapping.csv", index=False)

    # 4) 超几何检验富集
    print("\n[4/6] 超几何检验 KEGG 富集分析 ...")
    # 背景：当前所有在 KEGG 中可注释的 CID（也可以传入自定义背景 CID 列表）
    # 为了更稳健，这里使用本轮所有被 KEGG 返回的 CID 作为背景近似。
    # 如需更严格背景，可先获取全部 cpd 列表或自定义背景集。
    enrich_res = perform_kegg_enrichment(
        input_cids=sig_cids,
        cid2pathways=all_cid2path,
        pathway_names=path_names,
        background_cids=bg_cids,
    )
    if not enrich_res.empty:
        enrich_res.to_csv(OUTPUT_DIR + "KEGG_enrichment_results.csv", index=False)
        print(f"  显著通路 (FDR<0.05): {(enrich_res['FDR'] < 0.05).sum()} 条")
    else:
        print("  富集结果为空。")

    print("\n[5/6] 构建 GMT 并运行 GSEA prerank ...")
    # 5) 构建 GMT & GSEA
    gmt_path = build_gmt_from_cid2pathways(all_cid2path, path_names, OUTPUT_DIR + "kegg_pathways.gmt")
    gsea_res = run_gsea_prerank(
        df_fc=all_mapped_df,
        cid_mapping=cid_map,
        gmt_path=gmt_path,
        outdir=OUTPUT_DIR,
    )
    if not gsea_res.empty:
        gsea_res.to_csv(OUTPUT_DIR + "GSEA_prerank_results.csv", index=False)
        print(f"  GSEA 返回 {len(gsea_res)} 条通路结果")
    else:
        print("  GSEA 结果为空。")

    # 6) 可视化
    print("\n[6/6] 绘制主要结果图 ...")
    if not enrich_res.empty:
        plot_enrichment_bar(enrich_res, OUTPUT_DIR + "kegg_enrichment_barplot.png")
        plot_enrichment_dot(enrich_res, OUTPUT_DIR + "kegg_enrichment_dotplot.png")
    if not gsea_res.empty:
        plot_gsea_summary(gsea_res, OUTPUT_DIR + "gsea_prerank_top_pathways.png")
    print("\n完成。结果保存在:", OUTPUT_DIR)


if __name__ == "__main__":
    INPUT_FILE = "GO_KEGG_sig_cols_Test_Prote_2components"
    perform(INPUT_FILE, 'HC_vs_Subtype1')
    perform(INPUT_FILE, 'HC_vs_Subtype2')
    perform(INPUT_FILE, 'Subtype1_vs_Subtype2')

    INPUT_FILE = "GO_KEGG_sig_cols_Discovery_Prote_2components"
    perform(INPUT_FILE, 'HC_vs_Subtype1')
    perform(INPUT_FILE, 'HC_vs_Subtype2')
    perform(INPUT_FILE, 'Subtype1_vs_Subtype2')


