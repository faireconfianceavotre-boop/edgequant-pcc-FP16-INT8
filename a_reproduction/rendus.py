"""Étape A.5 — Rendus : nuage original, nuage reconstruit et cartes d'erreur (notebook, sections 7 et 7 bis).

Le codec ne traite que la géométrie : pour l'affichage, chaque point reconstruit reçoit la couleur du point original le
plus proche (comme map_color.py des auteurs). Rendu par projection orthographique, sans bibliothèque 3D.
Quatre panneaux par cas : original, reconstruit, points en trop, points manquants
(gris = position exacte ; du jaune au rouge sombre = erreur de 1 à 3 voxels et plus).

    python3 a_reproduction/rendus.py      (après campagne.py ; les nuages décodés doivent être sur le disque local)
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial import cKDTree

from a_reproduction.codec import chemins
from commun.config import CLOUDS, FIG, LAMBDAS

# Échelle d'erreur : gris = exact, puis une seule teinte du clair au foncé (distance en voxels)
PALETTE_ERREUR = np.array([[205, 204, 198], [250, 178, 25], [236, 131, 90], [208, 59, 59], [90, 15, 25]], np.uint8)


def lire_ply(chemin):
    """Coordonnées entières (N, 3) et couleurs (N, 3) si le fichier en contient."""
    v = PlyData.read(chemin)["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.int32)
    rgb = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.uint8) if "red" in v.data.dtype.names else None
    return xyz, rgb


def rendu(xyz, rgb, axe=2, sens=1, taille=1024):
    """Projection orthographique le long d'un axe : le point le plus proche de la caméra l'emporte sur chaque pixel."""
    horizontal = 0 if axe != 0 else 2
    ordre = np.argsort(sens * xyz[:, axe], kind="stable")          # du plus loin au plus proche
    p, image = xyz[ordre], np.full((taille, taille, 3), 255, np.uint8)
    image[taille - 1 - p[:, 1], p[:, horizontal]] = rgb[ordre]
    return image


def couleur_erreur(d2):
    """Couleur selon le carré de la distance : 0, 1, 2 à 3 (√2, √3), 4 à 8 (2 à 2,8), 9 et plus (3 voxels et plus)."""
    return PALETTE_ERREUR[np.digitize(d2, [0.5, 1.5, 3.5, 8.5])]


def cadre(xyz, marge=12):
    """Rectangle (lignes, colonnes) qui contient le nuage dans l'image de face."""
    return (slice(max(1023 - xyz[:, 1].max() - marge, 0), min(1023 - xyz[:, 1].min() + marge, 1024)),
            slice(max(xyz[:, 0].min() - marge, 0), min(xyz[:, 0].max() + marge, 1024)))


def comparer(pc, lam, zoom=None, enregistrer_sous=None):
    """Figure à 4 panneaux pour un cas ; zoom = (y_min, y_max, x_min, x_max) en voxels pour un détail."""
    c = chemins(pc, lam)
    p0, rgb0 = lire_ply(c["original"])
    p1, _ = lire_ply(c["decode"])
    d_ba, plus_proche = cKDTree(p0).query(p1)                      # reconstruit -> original
    d_ab, _ = cKDTree(p1).query(p0)                                # original -> reconstruit
    images = [rendu(p0, rgb0), rendu(p1, rgb0[plus_proche]),
              rendu(p1, couleur_erreur(d_ba ** 2)), rendu(p0, couleur_erreur(d_ab ** 2))]
    lignes, colonnes = cadre(p0)
    if zoom:
        lignes, colonnes = slice(1023 - zoom[1], 1023 - zoom[0]), slice(zoom[2], zoom[3])
    ev = json.load(open(f"{c['dossier']}/evaluation.json"))
    titres = [f"Original\n{len(p0):,} points".replace(",", " "),
              f"Reconstruit (λ={float(lam):.0e})\n{len(p1):,} points, {ev['bpp']:.3f} bpp, D1 {ev['decodeur_d1_psnr']:.2f} dB".replace(",", " "),
              f"Erreur : points en trop\n{100 * (d_ba > 0).mean():.1f} % des points reconstruits hors position",
              f"Erreur : points manquants\n{100 * (d_ab > 0).mean():.1f} % des points originaux non retrouvés"]
    hauteur = (lignes.stop - lignes.start) / (colonnes.stop - colonnes.start)
    fig, axes = plt.subplots(1, 4, figsize=(15, 15 / 4 * hauteur + 0.9))
    for ax, image, titre in zip(axes, images, titres):
        ax.imshow(image[lignes, colonnes], interpolation="nearest")
        ax.set_title(titre, fontsize=9.5)
        ax.axis("off")
    legende = [plt.Rectangle((0, 0), 1, 1, color=PALETTE_ERREUR[i] / 255) for i in range(5)]
    fig.legend(legende, ["exact", "1 voxel", "√2 à √3", "2 à 2,8", "3 voxels et plus"], loc="lower right", ncol=5,
               fontsize=9, frameon=False, title="distance au plus proche voisin")
    fig.suptitle(f"{pc}" + (" (détail)" if zoom else ""), x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    if enregistrer_sous:
        os.makedirs(FIG, exist_ok=True)
        fig.savefig(f"{FIG}/{enregistrer_sous}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    comparer("longdress_vox10_1300", "1.00e-04", enregistrer_sous="rendu_longdress_1e-04")
    # Détail du visage : une erreur d'un voxel ne se voit pas à l'échelle du corps. Fenêtre de 260 × 260 voxels autour
    # de la tête, calculée à partir du nuage original (pas choisie à la main), pour chacun des 5 débits.
    xyz0, _ = lire_ply(chemins("longdress_vox10_1300", "1.00e-04")["original"])
    y_haut = int(xyz0[:, 1].max())
    x_tete = int(np.median(xyz0[xyz0[:, 1] > y_haut - 120][:, 0]))          # centre horizontal de la tête
    zoom = (y_haut - 250, y_haut + 10, x_tete - 130, x_tete + 130)
    print("fenêtre du détail (y_min, y_max, x_min, x_max) :", zoom)
    for lam in LAMBDAS:
        comparer("longdress_vox10_1300", lam, zoom=zoom, enregistrer_sous=f"detail_longdress_{lam}")
    for pc in CLOUDS[1:]:
        comparer(pc, "1.00e-04", enregistrer_sous=f"rendu_{pc.split('_')[0]}_1e-04")
    # Copies JPEG réduites (pour le rapport) à côté des PNG
    for f in sorted(glob.glob(f"{FIG}/*.png")):
        if "rendu_" in f or "detail_" in f:
            im = Image.open(f).convert("RGB")
            im.thumbnail((1800, 1800))
            im.save(f[:-4] + ".jpg", quality=85)
            print(os.path.basename(f)[:-4] + ".jpg", os.path.getsize(f[:-4] + ".jpg") // 1000, "ko")
