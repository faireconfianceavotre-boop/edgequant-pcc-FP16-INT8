"""Étape D — Résultats du décodeur complet et figure 12 (notebook, sections 11.8 et 11.12). Ne relance aucune mesure.

Lit results/edgequant/decodeur_complet.csv, écrit decodeur_complet_resume.csv (moyenne, écart-type, nombre d'exécutions)
et affiche les gains d'énergie par rapport au décodeur des auteurs et au décodeur des auteurs corrigé.

    python3 d_decodeur_complet/figure12.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from commun.config import EQ_DRIVE
from commun.style import BLEU, ENCRE, ORANGE, enregistrer

ORDRE = ["auteurs", "auteurs_corrige", "hybride_fp32_det", "hybride_fp32_bench", "hybride_fp16"]
NOMS = {"auteurs": "auteurs (decompress_octree.py)", "auteurs_corrige": "auteurs + correctif tf.no_op()",
        "hybride_fp32_det": "hybride, synthèse FP32 déterministe", "hybride_fp32_bench": "hybride, synthèse FP32 benchmark",
        "hybride_fp16": "hybride, synthèse FP16 (lot 16)"}

if __name__ == "__main__":
    dec = pd.read_csv(f"{EQ_DRIVE}/decodeur_complet.csv")
    dec["nuage"] = dec["nuage"].fillna("longdress_vox10_1300")     # les premières lignes (longdress) n'avaient pas la colonne
    colonnes = ["duree_s", "energie_gpu_J", "energie_au_dessus_repos_J", "cpu_s", "d1_psnr", "points"]
    resume = dec.groupby(["nuage", "decodeur"])[colonnes].agg(["mean", "std", "count"])
    resume.to_csv(f"{EQ_DRIVE}/decodeur_complet_resume.csv")
    for nuage, g in resume.groupby(level=0):
        ref = g.loc[(nuage, "auteurs"), ("energie_gpu_J", "mean")]
        corr = g.loc[(nuage, "auteurs_corrige"), ("energie_gpu_J", "mean")]
        print(f"\n{nuage} : gain d'énergie GPU par rapport aux auteurs / aux auteurs corrigés")
        for n in ORDRE:
            e = g.loc[(nuage, n), ("energie_gpu_J", "mean")]
            print(f"   {NOMS[n]:40s} {e:6.0f} J ± {g.loc[(nuage, n), ('energie_gpu_J', 'std')]:4.0f}  "
                  f"{100 * (1 - e / ref):5.0f} %  / {100 * (1 - e / corr):5.0f} %   ({g.loc[(nuage, n), ('duree_s', 'mean')]:.1f} s)")

    # Figure 12 : énergie GPU et durée, deux nuages (moyenne de 3 exécutions, trait = écart-type)
    nuages = sorted(dec.nuage.unique())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    y = np.arange(len(ORDRE))[::-1]
    for k, (nuage, couleur) in enumerate(zip(nuages, [BLEU, ORANGE])):
        g = resume.loc[nuage].reindex(ORDRE)
        dy = 0.2 * (1 - 2 * k)
        a1.barh(y + dy, g[("energie_gpu_J", "mean")], xerr=g[("energie_gpu_J", "std")], height=0.38, color=couleur,
                edgecolor="white", linewidth=1, capsize=2, label=nuage.split("_")[0])
        a2.barh(y + dy, g[("duree_s", "mean")], xerr=g[("duree_s", "std")], height=0.38, color=couleur, edgecolor="white",
                linewidth=1, capsize=2)
        for yy, e in zip(y + dy, g[("energie_gpu_J", "mean")]):
            a1.text(e, yy, f"  {e:.0f} J", va="center", fontsize=7.5, color=ENCRE)
    a1.set_yticks(y); a1.set_yticklabels([NOMS[n] for n in ORDRE])
    a1.set_xlabel("énergie GPU pour décoder le nuage (J)"); a1.set_title("Énergie GPU, du flux au .ply"); a1.margins(x=0.2)
    a2.set_xlabel("durée (s)"); a2.set_title("Durée, démarrage des programmes compris")
    a1.legend(loc="lower right", fontsize=8.5)
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    fig.suptitle("Décodeur complet sur T4 (λ = 1e-4, 3 exécutions par décodeur) : même D1 PSNR à ±0,002 dB pour tous",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); enregistrer(fig, "fig12_decodeur_complet")
    print("figure 12 enregistrée")
