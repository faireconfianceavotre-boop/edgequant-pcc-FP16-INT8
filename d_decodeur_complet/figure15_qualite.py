"""Étape D — Figure 15 : D1 PSNR des 5 décodeurs de la figure 12, pour chaque nuage (comme la figure 3 de l'article).

Ne relance aucune mesure. Toutes les valeurs viennent de NOS flux (compressés et décodés sur le même T4) :
* λ = 1e-4, les trois nuages : D1 du .ply écrit par chacun des 5 décodeurs complets (decodeur_complet.csv pour
  longdress et soldier, decodeur_complet_redandblack_2threads.csv pour redandblack ; la qualité ne dépend pas de la machine).
* longdress aux 4 autres débits (seul nuage compressé aux 5 débits pendant la campagne) :
  - auteurs : D1 du décodeur des auteurs (results/mesures.csv) ;
  - hybrides FP32 déterministe, FP32 benchmark, FP16 : D1 de la synthèse avec les mêmes réglages (resultats.jsonl) ;
  - auteurs + correctif : même calcul que les auteurs (le correctif ne retire qu'une opération vide du graphe) ;
    D1 identique vérifié à λ = 1e-5, 5e-5 et 1e-4.
Les flux des auteurs (Zenodo) ne sont pas utilisés : encodés sur un autre GPU, certains ne se décodent pas
correctement sur le T4 (blocs qui « déraillent », jusqu'à 51 dB au lieu de 74,8 dB à λ = 3e-4).

Les 5 décodeurs donnent presque le même D1 (écart ≤ 0,006 dB) : chaque méthode est légèrement décalée horizontalement
(±0,04 bpp au plus, indiqué sous la figure) pour que les 5 restent visibles. Courbe c6 publiée par les auteurs en pointillés.

    python3 d_decodeur_complet/figure15_qualite.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from commun.config import DATA_DRIVE, EQ_DRIVE, RES
from commun.style import BLEU, ENCRE, GRIS, GRIS_CLAIR, JAUNE, ORANGE, enregistrer

METHODES = ["auteurs", "auteurs_corrige", "hybride_fp32_det", "hybride_fp32_bench", "hybride_fp16"]
NOMS = {"auteurs": "auteurs (decompress_octree.py)", "auteurs_corrige": "auteurs + correctif tf.no_op()",
        "hybride_fp32_det": "hybride, synthèse FP32 déterministe", "hybride_fp32_bench": "hybride, synthèse FP32 benchmark",
        "hybride_fp16": "hybride, synthèse FP16 (lot 16)"}
STYLE = {"auteurs": dict(color=GRIS, marker="o"), "auteurs_corrige": dict(color=ENCRE, marker="s"),
         "hybride_fp32_det": dict(color=JAUNE, marker="D"), "hybride_fp32_bench": dict(color=BLEU, marker="^"),
         "hybride_fp16": dict(color=ORANGE, marker="v")}
# Les 5 D1 sont égaux à 0,006 dB près : chaque méthode est décalée horizontalement (lisibilité seulement ; le débit réel
# est le même pour toutes, celui du flux).
DECALAGE = {m: (i - 2) * 0.022 for i, m in enumerate(METHODES)}
SYNTHESE = {"hybride_fp32_det": "fp32_det_lot1", "hybride_fp32_bench": "fp32_bench_lot1", "hybride_fp16": "fp16_bench_lot16_cl"}
NUAGES = ["longdress_vox10_1300", "soldier_vox10_0690", "redandblack_vox10_1550"]


def qualite():
    """Une ligne par (nuage, λ, méthode) : débit du flux et D1 PSNR mesuré."""
    mesures = pd.read_csv(f"{RES}/mesures.csv", dtype={"lambda_": str})
    bpp = mesures.set_index(["nuage", "lambda_"]).bpp
    lignes = []
    # λ = 1e-4 : les 5 décodeurs complets
    dec = pd.read_csv(f"{EQ_DRIVE}/decodeur_complet.csv")
    dec["nuage"] = dec["nuage"].fillna("longdress_vox10_1300")
    dec = pd.concat([dec, pd.read_csv(f"{EQ_DRIVE}/decodeur_complet_redandblack_2threads.csv")], ignore_index=True)
    for (nuage, methode), g in dec.groupby(["nuage", "decodeur"]):
        lignes.append(dict(nuage=nuage, lambda_="1.00e-04", bpp=bpp[(nuage, "1.00e-04")], methode=methode, d1_psnr=g.d1_psnr.mean()))
    # longdress, autres débits
    synthese = pd.read_json(f"{EQ_DRIVE}/resultats.jsonl", lines=True).drop_duplicates(["experience", "cas"], keep="last")
    for _, m in mesures[(mesures.nuage == NUAGES[0]) & (mesures.lambda_ != "1.00e-04")].iterrows():
        valeurs = {"auteurs": m.decodeur_d1_psnr, "auteurs_corrige": m.decodeur_d1_psnr}
        for methode, experience in SYNTHESE.items():
            s = synthese[(synthese.experience == experience) & (synthese.cas == f"{m.nuage}_{m.lambda_}")]
            valeurs[methode] = float(s.d1_psnr.iloc[0])
        for methode, d1 in valeurs.items():
            lignes.append(dict(nuage=m.nuage, lambda_=m.lambda_, bpp=m.bpp, methode=methode, d1_psnr=d1))
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    q = qualite()
    q.to_csv(f"{EQ_DRIVE}/qualite_decodeurs.csv", index=False)
    print(q.pivot_table(index=["nuage", "lambda_"], columns="methode", values="d1_psnr").round(4).to_string())
    publie = pd.read_csv(f"{DATA_DRIVE}/results/data.csv")
    publie = publie[(publie.eval_id == "main") & (publie.metric == "d1_psnr") & (publie.label == "c6")]
    virgule = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, nuage in zip(axes, NUAGES):
        c6 = publie[publie.pc_name == nuage].sort_values("x")
        ax.plot(c6.x, c6.y, "--", color=GRIS_CLAIR, lw=2.5, zorder=1, label="c6 publié par les auteurs")
        for methode in METHODES:
            g = q[(q.nuage == nuage) & (q.methode == methode)].sort_values("bpp")
            st = STYLE[methode]
            ax.plot(g.bpp + DECALAGE[methode], g.d1_psnr, "-" if len(g) > 1 else "", lw=1, color=st["color"],
                    marker=st["marker"], ms=7, mfc="white", mew=1.8, label=NOMS[methode], zorder=3)
        ax.set_title(f"« {nuage} »", fontsize=10)
        ax.set_xlim(0, 1.0); ax.set_ylim(68, 76)
        ax.set_xlabel("débit (bits par point d'entrée)")
        ax.xaxis.set_major_formatter(virgule); ax.yaxis.set_major_formatter(virgule)
    axes[0].set_ylabel("D1 PSNR (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5)
    fig.text(0.5, 0.005, "Les 5 décodeurs ont le même débit (celui du flux) ; leurs points sont décalés horizontalement "
             "de ±0,04 bpp au plus pour rester visibles, car leurs D1 diffèrent de moins de 0,006 dB.",
             ha="center", va="bottom", fontsize=8.5, color=ENCRE)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    enregistrer(fig, "fig15_qualite_decodeurs")
    print("figure 15 enregistrée")
