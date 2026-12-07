"""Étape A.6 — Tableau récapitulatif et figures 1 à 6 (notebook, section 8).

Ne relance aucune mesure : relit results/mesures.csv, results/blocs.csv et les fichiers par cas enregistrés sur Drive.

    Tableau   une ligne par cas, nos valeurs à côté de celles publiées par les auteurs
    Figure 1  débit-distorsion (D1 PSNR en fonction du débit), nos points sur ceux des auteurs, avec G-PCC pour situer
    Figure 2  décomposition du temps de compression et de décompression
    Figure 3  contenu du flux (y, z) et seuils choisis par bloc
    Figure 4  erreur géométrique par point
    Figure 5  énergie par exécution (GPU mesuré, CPU estimé)
    Figure 6  puissance du GPU au cours d'une compression et d'une décompression

    python3 a_reproduction/figures.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from commun.config import CLOUDS, CPU_W_PAR_THREAD, DATA_DRIVE, RES
from commun.style import BLEU, ENCRE, GRIS, ORANGE, VERT, enregistrer


def charger():
    mesures = pd.read_csv(f"{RES}/mesures.csv", dtype={"lambda_": str})
    blocs = pd.read_csv(f"{RES}/blocs.csv", dtype={"lambda": str})
    auteurs = pd.read_csv(f"{DATA_DRIVE}/results/data.csv")
    auteurs = auteurs[(auteurs.eval_id == "main") & (auteurs.metric == "d1_psnr")]
    mesures["court"] = mesures.nuage.str.split("_").str[0]
    mesures["cas"] = mesures.court + "  λ=" + mesures.lambda_.astype(float).map(lambda v: f"{v:.0e}")
    mesures["ecart_d1_dB"] = mesures.decodeur_d1_psnr - mesures.auteurs_d1_psnr
    mesures["ecart_taille_octets"] = mesures.taille_octets - mesures.auteurs_taille_octets
    mesures["compression_reste_s"] = mesures.compression_temps_s - mesures.compression_reseau_total_s - mesures.compression_seuil_total_s
    mesures["decompression_reste_s"] = mesures.decompression_temps_s - mesures.decompression_reseau_total_s
    # Énergie : GPU mesuré (nvidia-smi) ; CPU seulement estimé (hypothèse dans commun/config.py)
    for etape in ("compression", "decompression"):
        mesures[f"{etape}_cpu_s"] = mesures[f"{etape}_cpu_user_s"] + mesures[f"{etape}_cpu_sys_s"]
        mesures[f"{etape}_cpu_energie_estimee_J"] = mesures[f"{etape}_cpu_s"] * CPU_W_PAR_THREAD
    return mesures, blocs, auteurs


def tableau(mesures):
    t = pd.DataFrame({
        "Nuage": mesures.court, "λ": mesures.lambda_, "Blocs": mesures.blocs,
        "Taille (octets)": mesures.taille_octets, "Taille auteurs": mesures.auteurs_taille_octets,
        "Débit (bpp)": mesures.bpp.round(4), "D1 PSNR (dB)": mesures.decodeur_d1_psnr.round(4),
        "D1 PSNR auteurs": mesures.auteurs_d1_psnr.round(4), "Écart (dB)": mesures.ecart_d1_dB.round(4),
        "D1 MSE": mesures.decodeur_d1_mse.round(5), "Points décodés": mesures.decodeur_points,
        "Décodeur = encodeur": mesures.decodeur_egal_encodeur,
        "Compression (s)": mesures.compression_temps_s.round(1), "Décompression (s)": mesures.decompression_temps_s.round(1),
        "Énergie GPU compr. (kJ)": (mesures.compression_gpu_energie_J / 1000).round(2),
        "Énergie GPU décompr. (kJ)": (mesures.decompression_gpu_energie_J / 1000).round(2)})
    t.to_csv(f"{RES}/tableau_recapitulatif.csv", index=False)
    mesures.to_csv(f"{RES}/mesures_enrichies.csv", index=False)
    print(t.to_string(index=False))


def figure1(mesures, auteurs):
    """Courbes débit-distorsion, une case par nuage (mêmes axes partout)."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharex=True, sharey=True)
    for ax, pc in zip(axes, CLOUDS):
        ref = auteurs[auteurs.pc_name == pc]
        for label, style in (("G-PCC octree", ":"), ("G-PCC trisoup", "--")):
            g = ref[ref.label == label].sort_values("x")
            ax.plot(g.x, g.y, style, color=GRIS, lw=1.5, label=f"{label} (auteurs)")
        g = ref[ref.label == "c6"].sort_values("x")
        ax.plot(g.x, g.y, "-o", color=ORANGE, lw=2, ms=8, mfc="white", mew=2, label="c6 publié par les auteurs")
        m = mesures[mesures.nuage == pc].sort_values("bpp")
        ax.plot(m.bpp, m.decodeur_d1_psnr, "x", color=BLEU, ms=9, mew=2.5, label="notre reproduction (T4)", zorder=5)
        ax.set_title(pc.split("_")[0]); ax.set_xlabel("débit (bits par point d'entrée)"); ax.set_xlim(0, 1.0); ax.set_ylim(57.5, 76)
    axes[0].set_ylabel("D1 PSNR (dB)")
    fig.suptitle("Débit-distorsion : nos mesures et les points publiés par les auteurs", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=9)
    enregistrer(fig, "fig1_debit_distorsion")


def figure2(mesures):
    """Où part le temps (barres empilées, une ligne par cas)."""
    m = mesures.iloc[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 0.42 * len(m) + 1.6), sharey=True)
    gauche = np.zeros(len(m))
    for col, nom, couleur in (("compression_seuil_total_s", "recherche du seuil par bloc (CPU)", BLEU),
                              ("compression_reseau_total_s", "réseau + codage entropique (GPU + CPU)", ORANGE),
                              ("compression_reste_s", "reste : démarrage TensorFlow, lecture, octree, écriture", VERT)):
        a1.barh(m.cas, m[col], left=gauche, color=couleur, label=nom, height=0.62, edgecolor="white", linewidth=1.5)
        gauche += m[col].to_numpy()
    for y, v in enumerate(m.compression_temps_s):
        a1.text(v + 6, y, f"{v:.0f} s", va="center", fontsize=9, color=ENCRE)
    a1.set_title("Compression"); a1.set_xlabel("temps mur (s)"); a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8.5, ncol=1)
    gauche = np.zeros(len(m))
    for col, nom, couleur in (("decompression_reseau_total_s", "décodage entropique + réseau (GPU + CPU)", ORANGE),
                              ("decompression_reste_s", "reste : démarrage TensorFlow, lecture, écriture", VERT)):
        a2.barh(m.cas, m[col], left=gauche, color=couleur, label=nom, height=0.62, edgecolor="white", linewidth=1.5)
        gauche += m[col].to_numpy()
    for y, v in enumerate(m.decompression_temps_s):
        a2.text(v + 1, y, f"{v:.0f} s", va="center", fontsize=9, color=ENCRE)
    a2.set_title("Décompression"); a2.set_xlabel("temps mur (s)"); a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8.5)
    for a in (a1, a2):
        a.grid(axis="y", visible=False); a.margins(x=0.12)
    fig.suptitle("Temps de compression et de décompression sur T4 (échelles différentes)", x=0.01, ha="left", fontweight="bold")
    enregistrer(fig, "fig2_temps")


def figures3_4(mesures, blocs):
    """Contenu du flux et seuils (fig. 3), erreur par point (fig. 4), pour le nuage qui a tous les débits."""
    pc_complet = mesures.groupby("nuage").size().idxmax()
    m = mesures[mesures.nuage == pc_complet].sort_values("bpp")
    b = blocs[blocs.nuage == pc_complet]
    x = np.arange(len(m))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 3.6))
    a1.bar(x, m.octets_y / 1000, color=BLEU, width=0.6, edgecolor="white", linewidth=1.5, label="latents y (codés avec σ)")
    a1.bar(x, m.octets_z / 1000, bottom=m.octets_y / 1000, color=ORANGE, width=0.6, edgecolor="white", linewidth=1.5, label="hyper-latents z")
    for xi, (t, d) in enumerate(zip(m.taille_octets, m.bpp)):
        a1.text(xi, (m.octets_y.iloc[xi] + m.octets_z.iloc[xi]) / 1000, f"{t / 1000:.1f} ko\n{d:.2f} bpp", ha="center", va="bottom", fontsize=8.5, color=ENCRE)
    a1.set_xticks(x); a1.set_xticklabels([f"λ={float(l):.0e}" for l in m.lambda_]); a1.set_ylabel("kilo-octets (avant gzip)"); a1.margins(y=0.2)
    a1.set_title(f"Contenu du flux ({pc_complet.split('_')[0]}) ; étiquette : fichier final"); a1.legend(loc="upper left", fontsize=8.5); a1.grid(axis="x", visible=False)
    donnees = [b[b["lambda"] == l].indice_seuil / 255 for l in m.lambda_]
    a2.boxplot(donnees, positions=x, widths=0.5, patch_artist=True, medianprops=dict(color=ENCRE, lw=2),
               boxprops=dict(facecolor="#cde2fb", edgecolor=BLEU), whiskerprops=dict(color=BLEU), capprops=dict(color=BLEU),
               flierprops=dict(marker="o", ms=3, mfc=GRIS, mec="none"))
    a2.axhline(0.5, color=GRIS, ls="--", lw=1.2); a2.text(len(m) - 0.5, 0.5, " seuil fixe 0,5", va="bottom", ha="right", fontsize=8.5, color=ENCRE)
    a2.set_xticks(x); a2.set_xticklabels([f"λ={float(l):.0e}" for l in m.lambda_]); a2.set_ylabel("seuil choisi par bloc (0 à 1)")
    a2.set_title("Seuillage adaptatif : seuils retenus par l'encodeur"); a2.grid(axis="x", visible=False)
    fig.tight_layout(); enregistrer(fig, "fig3_flux_et_seuils")

    # Figure 4 : part des points originaux selon leur distance au nuage décodé
    classes = [("exact (0)", 0, 0), ("1 voxel", 1, 1), ("√2 à √3", 2, 3), ("2 voxels et plus", 4, 10 ** 9)]
    rampe = ["#cde2fb", "#86b6ef", "#2a78d6", "#0d366b"]          # une seule teinte, du clair (bon) au foncé (mauvais)
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    bas = np.zeros(len(m))
    for (nom, d_min, d_max), couleur in zip(classes, rampe):
        parts = []
        for l in m.lambda_:
            d = np.load(f"{RES}/cas/{pc_complet}/{l}/evaluation.erreurs.npz")["d_ab"]
            parts.append(100 * ((d >= d_min) & (d <= d_max)).mean())
        ax.bar(x, parts, bottom=bas, color=couleur, width=0.6, edgecolor="white", linewidth=1.5, label=nom)
        for xi, (p, b0) in enumerate(zip(parts, bas)):
            if p > 6:
                ax.text(xi, b0 + p / 2, f"{p:.0f} %", ha="center", va="center", fontsize=8.5, color="white" if couleur in rampe[2:] else "#0b0b0b")
        bas += np.array(parts)
    ax.set_xticks(x); ax.set_xticklabels([f"λ={float(l):.0e}\n{d:.2f} bpp" for l, d in zip(m.lambda_, m.bpp)]); ax.set_ylabel("part des points originaux (%)")
    ax.set_title(f"Distance de chaque point original au nuage décodé ({pc_complet.split('_')[0]})"); ax.grid(axis="x", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.5, title="distance")
    fig.tight_layout(); enregistrer(fig, "fig4_erreur_par_point")


def figure5(mesures):
    """Énergie par exécution : GPU mesuré ; CPU estimé (hachuré)."""
    m = mesures.iloc[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 0.42 * len(m) + 1.4), sharey=True)
    for ax, etape, titre in ((a1, "compression", "Compression"), (a2, "decompression", "Décompression")):
        g, c = m[f"{etape}_gpu_energie_J"] / 1000, m[f"{etape}_cpu_energie_estimee_J"] / 1000
        ax.barh(m.cas, g, color=BLEU, height=0.62, edgecolor="white", linewidth=1.5, label="GPU, mesuré (nvidia-smi, repos compris)")
        ax.barh(m.cas, c, left=g, color="white", height=0.62, edgecolor=ORANGE, linewidth=1.2, hatch="////", label="CPU, estimé (temps CPU × 2,9 W)")
        for y, (gv, cv) in enumerate(zip(g, c)):
            ax.text(gv + cv, y, f"  {gv:.1f} + {cv:.1f} kJ", va="center", fontsize=8.5, color=ENCRE)
        ax.set_title(titre); ax.set_xlabel("énergie (kJ)"); ax.grid(axis="y", visible=False); ax.margins(x=0.25)
    a1.legend(loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=8.5, ncol=2)
    fig.suptitle("Énergie par exécution : GPU mesuré, CPU seulement estimé (échelles différentes)", x=0.01, ha="left", fontweight="bold")
    enregistrer(fig, "fig5_energie")


def figure6():
    """Puissance du GPU pendant une compression puis une décompression (longdress, λ = 1e-4)."""
    repos_W = json.load(open(f"{RES}/machine.json"))["gpu_repos_W"]
    cas = f"{RES}/cas/longdress_vox10_1300/1.00e-04/longdress_vox10_1300_1.00e-04"
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.2), sharey=True, gridspec_kw=dict(width_ratios=[3, 1]))
    for ax, etape, titre in zip(axes, ("compression", "decompression"), ("Compression", "Décompression")):
        g = pd.read_csv(f"{cas}_{etape}.gpu.csv", skipinitialspace=True)
        g.columns = ["t", "W", "util", "mem"]
        t = pd.to_datetime(g.t).astype("int64") / 1e9
        t = t - t.iloc[0]
        ax.plot(t, g.W, color=BLEU, lw=1.2)
        ax.axhline(repos_W, color=GRIS, ls="--", lw=1.2); ax.text(t.iloc[-1], repos_W, "repos ", ha="right", va="bottom", fontsize=8.5, color=ENCRE)
        ax.set_title(f"{titre} : moyenne {g.W.mean():.0f} W"); ax.set_xlabel("temps (s)")
    axes[0].set_ylabel("puissance GPU (W)"); axes[0].set_ylim(0)
    fig.suptitle("Puissance du T4, longdress λ=1e-4 (échantillonnée toutes les 200 ms)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); enregistrer(fig, "fig6_puissance_gpu")


if __name__ == "__main__":
    mesures, blocs, auteurs = charger()
    tableau(mesures)
    figure1(mesures, auteurs)
    figure2(mesures)
    figures3_4(mesures, blocs)
    figure5(mesures)
    figure6()
    print("figures 1 à 6 enregistrées")
