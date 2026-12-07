"""Étape B.3 — Figures 7, 8 et 9 : quelle étape du codec coûte le plus d'énergie ? (notebook, section 10.3)

    Figure 7  énergie de chaque étape du PCC pour un nuage (longdress, λ = 1e-4) ; ★ = réseau de neurones (quantifiable)
    Figure 8  réseaux et codage entropique, par bloc, sur les 8 cas (point = moyenne, trait = min à max)
    Figure 9  couche par couche : énergie GPU estimée et multiplications-accumulations (MAC)

    python3 b_energie_parties/figures.py      (relit results/parties/ ; ne relance aucune mesure)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt

from b_energie_parties.analyse import main as analyser
from commun.style import BLEU, ENCRE, GRIS, JAUNE, ORANGE, VERT, enregistrer

COULEUR_PARTIE = {"analyse": BLEU, "hyper_analyse": VERT, "hyper_synthese": JAUNE, "synthese": ORANGE}
NOMS = {"lecture_ply": "lecture du .ply", "partition_octree": "partition octree", "densification_blocs": "densification des blocs",
        "analyse": "analyse ★", "hyper_analyse": "hyper-analyse ★", "codage_z": "codage entropique de z",
        "decodage_z": "décodage entropique de z", "hyper_synthese": "hyper-synthèse ★", "codage_y": "codage entropique de y",
        "decodage_y": "décodage entropique de y", "synthese": "synthèse ★", "recherche_seuil": "recherche du seuil",
        "evaluation_nuage_encodeur": "évaluation D1 du nuage", "ecriture_flux": "écriture du flux", "lecture_flux": "lecture du flux",
        "seuillage_decodeur": "seuillage", "reconstruction_ecriture_ply": "reconstruction + écriture .ply"}


def figure7(pipeline):
    cas0 = pipeline[(pipeline.nuage == "longdress_vox10_1300") & (pipeline.lambda_ == "1.00e-04")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, cote in zip(axes, ("compression", "decompression")):
        d = cas0[cas0.cote == cote].sort_values("ordre", ascending=False)
        noms = d.etape.map(NOMS)
        ax.barh(noms, d.energie_gpu_calcul_J, color=BLEU, height=0.62, edgecolor="white", linewidth=1.5, label="GPU : calcul (mesuré)")
        ax.barh(noms, d.energie_cpu_estimee_nuage_J, left=d.energie_gpu_calcul_J, color=GRIS, height=0.62, edgecolor="white",
                linewidth=1.5, label="CPU (estimé : temps CPU × 2,9 W par thread)")
        for y, (v, pct) in enumerate(zip(d.energie_etape_J, d.part_etape_pct)):
            ax.text(v, y, f"  {v:,.0f} J ({pct:.1f} %)".replace(",", " "), va="center", fontsize=8.5, color=ENCRE)
        ax.set_title(f"{'Compression' if cote == 'compression' else 'Décompression'} d'un nuage : {d.energie_etape_J.sum() / 1000:.2f} kJ de calcul\n"
                     f"(+ {d.energie_gpu_attente_J.sum() / 1000:.1f} kJ de GPU allumé en attente, non attribué)", fontsize=10)
        ax.set_xlabel("énergie de l'étape pour un nuage (J)"); ax.grid(axis="y", visible=False); ax.margins(x=0.3)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.5)
    fig.suptitle("Coût énergétique de chaque étape du PCC (longdress, λ = 1e-4, T4) — ★ réseau de neurones, seul visé par la quantification",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); enregistrer(fig, "fig7_energie_pipeline")


def figure8(parties):
    ordre = ["analyse", "hyper_analyse", "codage_z", "decodage_z", "hyper_synthese", "codage_y", "decodage_y", "synthese"]
    s = parties[parties.etape.isin(ordre)].groupby("etape").agg(
        e_moy=("energie_gpu_au_dessus_par_appel_J", "mean"), e_min=("energie_gpu_au_dessus_par_appel_J", "min"),
        e_max=("energie_gpu_au_dessus_par_appel_J", "max"),
        t_moy=("temps_par_appel_ms", "mean"), t_min=("temps_par_appel_ms", "min"), t_max=("temps_par_appel_ms", "max")).reindex(ordre[::-1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    couleurs = [COULEUR_PARTIE.get(n, GRIS) for n in s.index]
    for ax, col, echelle, titre, unite in ((a1, "e", 1000, "Énergie GPU au-dessus du plancher, par bloc", "mJ par bloc"),
                                          (a2, "t", 1, "Temps par bloc", "ms par bloc")):
        ax.barh([NOMS[n] for n in s.index], s[f"{col}_moy"] * echelle, color=couleurs, height=0.6, edgecolor="white", linewidth=1.5)
        ax.errorbar(s[f"{col}_moy"] * echelle, range(len(s)),
                    xerr=[(s[f"{col}_moy"] - s[f"{col}_min"]) * echelle, (s[f"{col}_max"] - s[f"{col}_moy"]) * echelle],
                    fmt="none", ecolor=ENCRE, elinewidth=1.2, capsize=3)
        for y, v in enumerate(s[f"{col}_moy"] * echelle):
            ax.text(v, y, f"  {v:.1f}", va="center", fontsize=8.5, color=ENCRE)
        ax.set_title(titre); ax.set_xlabel(unite); ax.grid(axis="y", visible=False); ax.margins(x=0.15)
    fig.suptitle(f"Réseaux (couleur) et codage entropique (gris), moyenne sur {parties.nuage.str.cat(parties.lambda_).nunique()} cas, "
                 "trait = min à max", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); enregistrer(fig, "fig8_parties_par_bloc")


def figure9(couches):
    c0 = couches[(couches.nuage == "longdress_vox10_1300") & (couches.lambda_ == "1.00e-04")]
    c = c0[c0.type.notna()].sort_values("ordre", ascending=False)
    etiquettes = [f"{p.replace('_', '-')} · {l.split('/')[-1]} {n}" for p, l, n in zip(c.partie, c.couche, c.noyau)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 0.32 * len(c) + 1.8), sharey=True)
    a1.barh(etiquettes, c.energie_estimee_mJ_par_bloc, color=[COULEUR_PARTIE[p] for p in c.partie], height=0.68, edgecolor="white", linewidth=1)
    a1.set_title("Énergie GPU estimée par bloc (part du temps × énergie mesurée de la partie)"); a1.set_xlabel("mJ par bloc")
    a2.barh(etiquettes, c.mac / 1e9, color=[COULEUR_PARTIE[p] for p in c.partie], height=0.68, edgecolor="white", linewidth=1)
    a2.set_title("Multiplications-accumulations par bloc"); a2.set_xlabel("milliards de MAC (GMAC)")
    for a in (a1, a2):
        a.grid(axis="y", visible=False); a.tick_params(axis="y", labelsize=8)
    poignees = [plt.Rectangle((0, 0), 1, 1, color=v) for v in COULEUR_PARTIE.values()]
    fig.legend(poignees, ["analyse", "hyper-analyse", "hyper-synthèse", "synthèse"], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    fig.suptitle("Couche par couche (longdress, λ = 1e-4, T4) — ordre d'exécution de haut en bas", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); enregistrer(fig, "fig9_couches")


if __name__ == "__main__":
    parties, pipeline, couches = analyser()
    figure7(pipeline)
    figure8(parties)
    figure9(couches)
    print("figures 7, 8 et 9 enregistrées")
