"""Étape D — Figure 16 : soldier (λ = 1e-4) après chacun des 5 décodeurs de la figure 12, comme la figure 4 de l'article.

Ne relance aucun décodage. Rangée du haut : (a) nuage original, puis le nuage décodé par chaque décodeur, coloré avec la
couleur du point original le plus proche (le codec ne transmet que la géométrie). Rangée du bas : erreur D1 au carré de
chaque point décodé (distance au carré au plus proche point original), sur l'échelle de l'article (0 à 3, tronquée à 3).
Sous chaque décodeur : D1 PSNR et énergie GPU du décodeur complet (moyenne de 3 exécutions, decodeur_complet.csv).

Nuages : notre flux de soldier à λ = 1e-4 (0,616 bpp), décodé sur le T4 (results/soldier_visuel/, notebook 11.14) :
* décodeur FP16 : son propre nuage (…_fp16.ply) ;
* les 4 décodeurs FP32 (auteurs, auteurs + correctif, hybrides FP32 déterministe et benchmark) donnent le même nuage
  (même nombre de points et même D1 dans decodeur_complet.csv ; 0 point différent pour les hybrides FP32 dans
  resultats.jsonl, une exécution du FP32 benchmark ayant donné 1 point de plus) : …_fp32_auteurs.ply.

    python3 d_decodeur_complet/figure16_soldier.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from scipy.spatial import cKDTree

from a_reproduction.rendus import cadre, lire_ply, rendu
from commun.config import DATA_DRIVE, EQ_DRIVE, RES
from commun.style import enregistrer

PC, LAM = "soldier_vox10_0690", "1.00e-04"
VIS = f"{RES}/soldier_visuel"
DECODEURS = [("auteurs", "auteurs\n(decompress_octree.py)", "fp32_auteurs"),
             ("auteurs_corrige", "auteurs + correctif\ntf.no_op()", "fp32_auteurs"),
             ("hybride_fp32_det", "hybride, synthèse\nFP32 déterministe", "fp32_auteurs"),
             ("hybride_fp32_bench", "hybride, synthèse\nFP32 benchmark", "fp32_auteurs"),
             ("hybride_fp16", "hybride, synthèse\nFP16 (nous)", "fp16")]
ERREUR_MAX = 3.0                       # échelle de la figure 4 de l'article
CARTE = plt.get_cmap("magma")


def decoder(p0, rgb0, fichier):
    """Rendu coloré, rendu de l'erreur, D1 PSNR (pire des deux sens, crête 1023)."""
    p1, _ = lire_ply(fichier)
    d_ba, idx = cKDTree(p0).query(p1, workers=-1)
    d_ab, _ = cKDTree(p1).query(p0, workers=-1)
    d1 = 10 * np.log10(3 * 1023 ** 2 / max((d_ab ** 2).mean(), (d_ba ** 2).mean()))
    couleurs = (CARTE(Normalize(0, ERREUR_MAX, clip=True)(d_ba ** 2))[:, :3] * 255).astype(np.uint8)
    return rendu(p1, rgb0[idx]), rendu(p1, couleurs), d1


if __name__ == "__main__":
    p0, rgb0 = lire_ply(f"{DATA_DRIVE}/original/{PC}.ply")
    lignes, cols = cadre(p0, marge=8)
    energie = pd.read_csv(f"{EQ_DRIVE}/decodeur_complet.csv").query("nuage == @PC").groupby("decodeur").energie_gpu_J.mean()
    nuages = {cle: decoder(p0, rgb0, f"{VIS}/{PC}_{LAM}_{cle}.ply") for cle in ("fp32_auteurs", "fp16")}

    hauteur = (lignes.stop - lignes.start) / (cols.stop - cols.start)
    fig = plt.figure(figsize=(15, 2 * 2.1 * hauteur + 1.3))
    gs = GridSpec(2, 7, figure=fig, width_ratios=[1] * 6 + [0.12], wspace=0.04, hspace=0.16,
                  left=0.005, right=0.96, top=0.93, bottom=0.07)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(rendu(p0, rgb0)[lignes, cols], interpolation="nearest"); ax.axis("off")
    ax.set_title("(a) original", fontsize=9.5)
    ax.text(0.5, -0.02, f"{len(p0):,} points".replace(",", " "), transform=ax.transAxes, ha="center", va="top", fontsize=8.5)
    ax = fig.add_subplot(gs[1, 0]); ax.axis("off")
    ax.text(0.5, 0.5, "en bas :\nerreur D1 au carré\nde chaque point décodé\n(voxels², tronquée à 3)",
            transform=ax.transAxes, ha="center", va="center", fontsize=9)
    for j, (nom, titre, cle) in enumerate(DECODEURS):
        image, erreur, d1 = nuages[cle]
        haut = fig.add_subplot(gs[0, j + 1])
        haut.imshow(image[lignes, cols], interpolation="nearest"); haut.axis("off")
        haut.set_title(f"({chr(98 + j)}) {titre}", fontsize=9.5)
        haut.text(0.5, -0.02, f"D1 {d1:.2f} dB · {energie[nom]:.0f} J".replace(".", ","), transform=haut.transAxes,
                  ha="center", va="top", fontsize=9, fontweight="bold" if nom == "hybride_fp16" else "normal")
        bas = fig.add_subplot(gs[1, j + 1])
        bas.imshow(erreur[lignes, cols], interpolation="nearest"); bas.axis("off")
        print(f"{nom:20s} D1 {d1:.4f} dB, {energie[nom]:.0f} J")
    barre = fig.colorbar(plt.cm.ScalarMappable(Normalize(0, ERREUR_MAX), CARTE), cax=fig.add_subplot(gs[:, 6]))
    barre.set_ticks([0, 0.5, 1, 1.5, 2, 2.5, 3]); barre.set_ticklabels(["0,0", "0,5", "1,0", "1,5", "2,0", "2,5", "3,0+"])
    fig.text(0.48, 0.005, "soldier_vox10_0690, λ = 1e-4 (0,616 bpp). Énergie : GPU du décodeur complet, du flux au .ply, "
             "moyenne de 3 exécutions (figure 12).", ha="center", va="bottom", fontsize=8.5)
    enregistrer(fig, "fig16_soldier_visuel")
    print("figure 16 enregistrée")
