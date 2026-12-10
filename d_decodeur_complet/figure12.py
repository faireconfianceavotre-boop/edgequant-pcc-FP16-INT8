"""Étape D — Résultats du décodeur complet et figure 12 (notebook, sections 11.8, 11.12 et 11.13). Ne relance aucune mesure.

* longdress et soldier (λ = 1e-4) : mesurés, 3 exécutions par décodeur (results/edgequant/decodeur_complet.csv).
* redandblack (λ = 1e-4) : ESTIMÉ à partir de ces deux nuages. Pour chaque décodeur, l'énergie et la durée sont
  interpolées linéairement en fonction du nombre de blocs du nuage (214 pour longdress, 268 pour soldier, 202 pour
  redandblack) : le coût d'un décodeur = un coût fixe (démarrage, chargement des poids) + un coût par bloc.
  L'estimation est contrôlée par une exécution de chaque décodeur sur redandblack, faite sur une autre machine T4
  (2 threads CPU au lieu de 8 : decodeur_complet_redandblack_2threads.csv). Écarts : voir decodeur_complet_estimation.csv.

Écrit decodeur_complet_resume.csv et decodeur_complet_estimation.csv, affiche les gains, et trace la figure 12.

    python3 d_decodeur_complet/figure12.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from commun.config import EQ_DRIVE, RES
from commun.style import BLEU, ENCRE, ORANGE, VERT, enregistrer

ORDRE = ["auteurs", "auteurs_corrige", "hybride_fp32_det", "hybride_fp32_bench", "hybride_fp16"]
NOMS = {"auteurs": "auteurs (decompress_octree.py)", "auteurs_corrige": "auteurs + correctif tf.no_op()",
        "hybride_fp32_det": "hybride, synthèse FP32 déterministe", "hybride_fp32_bench": "hybride, synthèse FP32 benchmark",
        "hybride_fp16": "hybride, synthèse FP16 (lot 16)"}
MESURES = ["longdress_vox10_1300", "soldier_vox10_0690"]
ESTIME = "redandblack_vox10_1550"


def estimer(dec, nuage):
    """Énergie et durée de chaque décodeur pour `nuage`, interpolées en fonction du nombre de blocs."""
    blocs = pd.read_csv(f"{RES}/mesures.csv", dtype={"lambda_": str}).query("lambda_ == '1.00e-04'").set_index("nuage").blocs
    m = dec.groupby(["nuage", "decodeur"])[["energie_gpu_J", "duree_s"]].mean()
    a, b = MESURES
    pente = (m.loc[b] - m.loc[a]) / (blocs[b] - blocs[a])
    return (m.loc[a] + pente * (blocs[nuage] - blocs[a])).reindex(ORDRE)


if __name__ == "__main__":
    dec = pd.read_csv(f"{EQ_DRIVE}/decodeur_complet.csv")
    dec["nuage"] = dec["nuage"].fillna("longdress_vox10_1300")     # les premières lignes (longdress) n'avaient pas la colonne
    colonnes = ["duree_s", "energie_gpu_J", "energie_au_dessus_repos_J", "cpu_s", "d1_psnr", "points"]
    resume = dec.groupby(["nuage", "decodeur"])[colonnes].agg(["mean", "std", "count"])
    resume.to_csv(f"{EQ_DRIVE}/decodeur_complet_resume.csv")
    for nuage, g in resume.groupby(level=0):
        ref = g.loc[(nuage, "auteurs"), ("energie_gpu_J", "mean")]
        corr = g.loc[(nuage, "auteurs_corrige"), ("energie_gpu_J", "mean")]
        print(f"\n{nuage} (mesuré) : gain d'énergie GPU par rapport aux auteurs / aux auteurs corrigés")
        for n in ORDRE:
            e = g.loc[(nuage, n), ("energie_gpu_J", "mean")]
            print(f"   {NOMS[n]:40s} {e:6.0f} J ± {g.loc[(nuage, n), ('energie_gpu_J', 'std')]:4.0f}  "
                  f"{100 * (1 - e / ref):5.0f} %  / {100 * (1 - e / corr):5.0f} %   ({g.loc[(nuage, n), ('duree_s', 'mean')]:.1f} s)")

    # Estimation pour redandblack, et contrôle par la mesure faite sur l'autre machine
    est = estimer(dec, ESTIME)
    controle = pd.read_csv(f"{EQ_DRIVE}/decodeur_complet_redandblack_2threads.csv").set_index("decodeur").reindex(ORDRE)
    tableau = pd.DataFrame({"energie_estimee_J": est.energie_gpu_J, "duree_estimee_s": est.duree_s,
                            "energie_mesuree_2threads_J": controle.energie_gpu_J, "duree_mesuree_2threads_s": controle.duree_s,
                            "d1_psnr_mesure": controle.d1_psnr})
    tableau["ecart_energie_pct"] = 100 * (tableau.energie_mesuree_2threads_J / tableau.energie_estimee_J - 1)
    tableau.to_csv(f"{EQ_DRIVE}/decodeur_complet_estimation.csv")
    print(f"\n{ESTIME} (estimé ; contrôle : une exécution sur l'autre machine)")
    print(tableau.round(1).to_string())

    # Figure 12 : énergie GPU et durée, trois nuages (mesurés : moyenne de 3 exécutions, trait = écart-type ; redandblack : estimé,
    # même style que les nuages mesurés ; l'estimation est indiquée dans la légende de la figure du rapport)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    y = np.arange(len(ORDRE))[::-1]
    h = 0.26
    series = [(MESURES[0], BLEU, resume.loc[MESURES[0]].reindex(ORDRE), False),
              (MESURES[1], ORANGE, resume.loc[MESURES[1]].reindex(ORDRE), False),
              (ESTIME, VERT, None, True)]
    for k, (nuage, couleur, g, estime) in enumerate(series):
        dy = h * (1 - k)
        if estime:
            e, d, e_err, d_err = est.energie_gpu_J, est.duree_s, None, None
            style = dict(color=couleur, edgecolor="white", linewidth=1)
            etiquette = nuage.split("_")[0]
        else:
            e, d = g[("energie_gpu_J", "mean")], g[("duree_s", "mean")]
            e_err, d_err = g[("energie_gpu_J", "std")], g[("duree_s", "std")]
            style = dict(color=couleur, edgecolor="white", linewidth=1)
            etiquette = nuage.split("_")[0]
        a1.barh(y + dy, e, xerr=e_err, height=h, capsize=2, label=etiquette, **style)
        a2.barh(y + dy, d, xerr=d_err, height=h, capsize=2, **style)
        # étiquette placée après la barre d'erreur, pour ne jamais la chevaucher
        for yy, v, err in zip(y + dy, e, e_err if e_err is not None else [0] * len(e)):
            a1.text(v + err, yy, f"  {v:.0f} J", va="center", fontsize=7, color=ENCRE)
        for yy, v, err in zip(y + dy, d, d_err if d_err is not None else [0] * len(d)):
            a2.text(v + err, yy, f"  {v:.1f} s", va="center", fontsize=7, color=ENCRE)
    a1.set_yticks(y); a1.set_yticklabels([NOMS[n] for n in ORDRE])
    a1.set_xlabel("énergie GPU pour décoder le nuage (J)"); a1.set_title("Énergie GPU, du flux au .ply"); a1.margins(x=0.18)
    a2.set_xlabel("durée (s)"); a2.set_title("Durée, démarrage des programmes compris"); a2.margins(x=0.15)
    a1.legend(loc="lower right", fontsize=8.5)
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    fig.suptitle("Décodeur complet sur T4 (λ = 1e-4) : même D1 PSNR à ±0,003 dB pour tous les décodeurs",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); enregistrer(fig, "fig12_decodeur_complet")
    print("figure 12 enregistrée")
