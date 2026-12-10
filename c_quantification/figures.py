"""Étape C.6 — Figures 10, 11, 13 et 14 (notebook, sections 11.6 et 11.11). Relit les résultats ; ne mesure rien.

    Figure 10  énergie par bloc et perte de qualité de chaque configuration de la synthèse
    Figure 11  INT8 sélectif (simulé, v1) : sensibilité de chaque couche, puis cumul
    Figure 13  latence et énergie par bloc, moyenne ± écart-type de 3 répétitions, deux nuages
    Figure 14  coût (énergie GPU mesurée) et qualité des 5 configurations principales de la figure 13

    python3 c_quantification/figures.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from c_quantification.analyse import ordre_int8_v1, resultats, synthese_resultats, variabilite
from commun.config import BUDGET_DB, CAS_TEST, EQ_DRIVE, PARTIES_DIR
from commun.style import BLEU, ENCRE, GRIS, ORANGE, VERT, enregistrer

ETIQUETTES = {"fp32_det_lot1": "FP32, cuDNN déterministe (auteurs)", "fp32_bench_lot1": "FP32, cuDNN benchmark",
              "fp32_bench_lot16": "FP32, benchmark, lot 16", "trt_fp32_lot4": "TensorRT FP32, lot 4",
              "fp16_bench_lot1": "FP16, benchmark", "fp16_bench_lot4_cl": "FP16, lot 4, channels_last",
              "fp16_bench_lot16_cl": "FP16, lot 16, channels_last", "trt_fp16_lot4": "TensorRT FP16, lot 4",
              "trt_fp16_lot16": "TensorRT FP16, lot 16", "trt_int8_toutes_lot4": "TensorRT « INT8 » toutes couches *",
              "trt_mixte_fp16_int8_5couches_lot4": "TensorRT FP16 + « INT8 » 5 couches *"}
COULEUR_FAMILLE = {"PyTorch FP32": GRIS, "PyTorch FP16": BLEU, "TensorRT": ORANGE}


def famille(nom):
    if nom.startswith("v2_"):
        return "INT8 v2 (couches choisies sur la validation)"
    if nom.startswith("trt_"):
        return "TensorRT"
    return "PyTorch FP16" if nom.startswith("fp16") else ("PyTorch FP32" if nom.startswith("fp32") else "autre")


def mac_synthese():
    """MAC des 10 couches de la synthèse (s0 … s9), mesurés à l'étape B."""
    d = pd.read_csv(f"{PARTIES_DIR}/longdress_vox10_1300_1.00e-04/couches.csv")
    return d[d.partie == "synthese"].mac.to_numpy()


def figure10(tableau):
    e = tableau[tableau.energie_par_bloc_mJ.notna()].copy()
    e = e[~e.index.str.match(r"rep\d_")]
    e["famille"] = e.index.map(famille)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1, 1.15]})
    for f, g in e.groupby("famille"):
        a1.scatter(g.energie_par_bloc_mJ, g.perte_max_dB, s=60, color=COULEUR_FAMILLE.get(f, VERT), label=f, zorder=3,
                   edgecolor="white", linewidth=1.5)
    a1.axhline(-BUDGET_DB, color=ENCRE, lw=1, ls="--")
    a1.text(e.energie_par_bloc_mJ.max(), -BUDGET_DB, "budget −0,1 dB ", ha="right", va="bottom", fontsize=8.5, color=ENCRE)
    for nom, (dx, dy, ha) in {"trt_int8_toutes_lot4": (8, -2, "left"), "trt_mixte_fp16_int8_5couches_lot4": (8, -2, "left"),
                              "fp32_det_lot1": (-6, 6, "right")}.items():
        l = e.loc[nom]
        a1.annotate(ETIQUETTES[nom].replace(" *", "*").replace("toutes couches", "toutes\ncouches").replace("+ ", "+\n"),
                    (l.energie_par_bloc_mJ, l.perte_max_dB), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=7.5, color=ENCRE)
    a1.set_xscale("log"); a1.xaxis.set_minor_formatter(plt.NullFormatter()); a1.set_xticks([200, 300, 500, 1000, 2000, 3000], ["200", "300", "500", "1000", "2000", "3000"]); a1.set_xlabel("énergie GPU par bloc (mJ, échelle log)"); a1.set_ylabel("perte de D1 PSNR, pire des 6 cas (dB)")
    a1.set_title("Énergie et qualité de chaque configuration"); a1.legend(loc="center left", fontsize=8.5); a1.margins(x=0.25)
    b = e.loc[[n for n in ETIQUETTES if n in e.index]].sort_values("energie_par_bloc_mJ", ascending=False)
    a2.barh([ETIQUETTES[n] for n in b.index], b.energie_par_bloc_mJ, color=[COULEUR_FAMILLE.get(famille(n), VERT) for n in b.index],
            height=0.62, edgecolor="white", linewidth=1.5)
    for y, (v, t, ok) in enumerate(zip(b.energie_par_bloc_mJ, b.temps_par_bloc_ms, b.dans_budget)):
        a2.text(v, y, f"  {v:.0f} mJ, {t:.1f} ms" + ("" if ok else "  hors budget"), va="center", fontsize=8, color=ENCRE)
    a2.set_xlabel("énergie GPU par bloc (mJ)"); a2.set_title("Énergie et temps par bloc")
    a2.grid(axis="y", visible=False); a2.margins(x=0.4); a2.tick_params(axis="y", labelsize=8)
    fig.suptitle("Synthèse du décodeur sur T4 (énergie : longdress λ = 1e-4 ; qualité : 6 cas)   * calcul en FP32 : pas de noyau INT8 3D",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout(); enregistrer(fig, "fig10_energie_qualite")


def figure11(tableau):
    ordre = ordre_int8_v1(tableau)
    seule = tableau[tableau.index.str.startswith("int8sim_seule_")].copy()
    seule.index = seule.index.str.replace("int8sim_seule_", "")
    cumul = tableau[tableau.index.str.startswith("mixte_fp16_int8_")].copy()
    cumul["k"] = cumul.index.str.extract(r"(\d+)couches", expand=False).astype(int).values
    cumul = cumul.sort_values("k")
    mac_par_couche = dict(zip([f"s{i}" for i in range(10)], mac_synthese()))
    couches = [f"s{i}" for i in range(10)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    a1.bar(couches, -seule.loc[couches].perte_max_dB, color=[BLEU if v > -BUDGET_DB else ORANGE for v in seule.loc[couches].perte_max_dB],
           width=0.62, edgecolor="white", linewidth=1.5)
    a1.axhline(BUDGET_DB, color=ENCRE, lw=1, ls="--"); a1.text(9.4, BUDGET_DB, "budget", ha="right", va="bottom", fontsize=8.5, color=ENCRE)
    a1.set_ylabel("perte de D1, pire des 6 cas (dB)"); a1.set_xlabel("couche de la synthèse passée seule en INT8 (simulé)")
    a1.set_title("Sensibilité de chaque couche à l'INT8"); a1.grid(axis="x", visible=False)
    a2.plot(cumul.k, -cumul.perte_max_dB, "-o", color=BLEU, lw=2, ms=8, mfc="white", mew=2, label="simulation PyTorch (activations non signées)")
    for k, v in zip(cumul.k, -cumul.perte_max_dB):
        part_mac = 100 * sum(mac_par_couche[c] for c in ordre[:k]) / sum(mac_par_couche.values())
        a2.annotate(f"+{ordre[k - 1]}\n{part_mac:.0f} % des MAC", (k, v), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=7.5, color=ENCRE)
    if "trt_mixte_fp16_int8_5couches_lot4" in tableau.index:
        a2.plot([5], [-tableau.loc["trt_mixte_fp16_int8_5couches_lot4", "perte_max_dB"]], "s", color=ORANGE, ms=9,
                label="même choix compilé par TensorRT (INT8 signé)")
    a2.axhline(BUDGET_DB, color=ENCRE, lw=1, ls="--")
    a2.set_xlabel("nombre de couches en INT8 (les moins sensibles d'abord), le reste en FP16"); a2.set_ylabel("perte de D1, pire des 6 cas (dB)")
    a2.set_title("Quantification sélective cumulée"); a2.margins(y=0.25); a2.legend(loc="upper left", fontsize=8)
    fig.suptitle("INT8 sélectif (TensorRT 11.4 n'a pas de noyau INT8 pour les convolutions 3D sur T4 : effet sur la qualité seulement)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); enregistrer(fig, "fig11_int8_selectif")


# Les 5 configurations principales (mesurées 3 fois), communes aux figures 13 et 14
PRINCIPALES = ["fp32_det_lot1", "fp32_bench_lot1", "fp16_bench_lot1", "fp16_bench_lot16_cl", "trt_fp16_lot4"]
NOMS_PRINCIPALES = {"fp32_det_lot1": "FP32, cuDNN déterministe (auteurs)", "fp32_bench_lot1": "FP32, cuDNN benchmark",
                    "fp16_bench_lot1": "FP16, PyTorch", "fp16_bench_lot16_cl": "FP16, PyTorch, lot 16, channels_last",
                    "trt_fp16_lot4": "FP16, TensorRT, lot 4"}
COULEURS_PRINCIPALES = dict(zip(PRINCIPALES, [GRIS, ENCRE, BLEU, VERT, ORANGE]))


def figure13(var):
    fig, ax = plt.subplots(figsize=(9, 5))
    for cfg in PRINCIPALES:
        for cas, marque in (("longdress_vox10_1300_1.00e-04", "o"), ("soldier_vox10_0690_1.00e-04", "s")):
            if (cfg, cas) not in var.index:
                continue
            v = var.loc[(cfg, cas)]
            ax.errorbar(v.temps_ms, v.energie_mJ, xerr=v.temps_ecart, yerr=v.energie_ecart, fmt=marque, color=COULEURS_PRINCIPALES[cfg],
                        ms=8, mfc="white", mew=2, capsize=3, label=NOMS_PRINCIPALES[cfg] if cas.startswith("longdress") else None)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("latence de la synthèse par bloc (ms, échelle log)"); ax.set_ylabel("énergie GPU par bloc (mJ, échelle log)")
    ax.set_title("Latence et énergie : ○ longdress, □ soldier (λ = 1e-4) ; moyenne ± écart-type de 3 exécutions")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(); enregistrer(fig, "fig13_latence_energie")


def figure14(res, tableau):
    """Coût (énergie GPU mesurée) et qualité des 5 configurations principales.
    Énergie : moyenne des 3 répétitions sur longdress et soldier (6 mesures, écart-type ≤ 4 %).
    Qualité : pire perte de D1 PSNR sur les 6 cas de test. Chaque point porte son étiquette (pas de légende)."""
    from matplotlib.ticker import FuncFormatter
    rep = res[res.experience.str.match(r"rep\d_") & res.energie_par_bloc_mJ.notna()].copy()
    rep["configuration"] = rep.experience.str.replace(r"^rep\d_", "", regex=True)
    energie = rep.groupby("configuration").energie_par_bloc_mJ.mean()
    virgule = lambda v, d: f"{v:.{d}f}".replace(".", ",").replace("-", "−")
    # Étiquette de chaque point : (énergie, perte) du texte, alignements horizontal et vertical, trait de rappel ou non.
    # Les deux FP16 à ~230 mJ se superposent : l'une est étiquetée au-dessus, l'autre en dessous, avec un trait court.
    etiquettes = {"trt_fp16_lot4": (190, 0.005, "left", "bottom", True),
                  "fp16_bench_lot16_cl": (190, -0.026, "left", "top", True),
                  "fp16_bench_lot1": (315, -0.009, "left", "top", False),
                  "fp32_bench_lot1": (660, 0.005, "center", "bottom", False),
                  "fp32_det_lot1": (3700, 0.005, "right", "bottom", False)}
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.axhspan(-0.125, -BUDGET_DB, color="#f3d2c7", alpha=0.5, lw=0)
    ax.axhline(-BUDGET_DB, color=ENCRE, lw=1, ls="--")
    ax.text(4300, -BUDGET_DB - 0.003, "hors budget (perte > 0,1 dB)", ha="right", va="top", fontsize=8.5, color=ENCRE)
    for cfg, marque in zip(PRINCIPALES, ["o", "s", "D", "^", "v"]):
        e, perte = energie.loc[cfg], tableau.loc[cfg, "perte_max_dB"]
        couleur = COULEURS_PRINCIPALES[cfg]
        ax.plot(e, perte, marque, color=couleur, ms=9, mfc="white", mew=2, zorder=3)
        x, y, ha, va, trait = etiquettes[cfg]
        texte = f"{NOMS_PRINCIPALES[cfg]}\n{e:.0f} mJ, " + ("0 dB" if abs(perte) < 5e-4 else f"{virgule(perte, 3)} dB")
        fleche = dict(arrowstyle="-", color=couleur, lw=1.2, shrinkA=1, shrinkB=9,
                      relpos=(0.12, 0 if va == "bottom" else 1)) if trait else None
        ax.annotate(texte, (e, perte), xytext=(x, y), ha=ha, va=va, fontsize=8.5, color=ENCRE, arrowprops=fleche)
    ax.set_xscale("log"); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([200, 300, 500, 1000, 2000, 3000], ["200", "300", "500", "1000", "2000", "3000"])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: virgule(v, 2)))
    ax.set_xlim(170, 4500); ax.set_ylim(-0.125, 0.02)
    ax.set_xlabel("énergie GPU par bloc (mJ, échelle log ; moyenne de 6 mesures : 3 répétitions × 2 nuages)")
    ax.set_ylabel("perte de D1 PSNR, pire des 6 cas de test (dB)")
    ax.set_title("Coût et qualité des 5 configurations principales de la synthèse (T4)")
    fig.tight_layout(); enregistrer(fig, "fig14_qualite_cout")


def table_qualite_cout(res):
    """Toutes les expériences complètes sur le test : pire perte de D1 et coût de calcul théorique
    (BOPs = Σ MAC × bits des poids × bits des activations, rapporté au FP32). Écrit qualite_cout.csv."""
    mac = mac_synthese()
    bits = {"fp32": 32, "fp16": 16, "int8": 8}

    def bops(modes):
        m = json.loads(modes)
        return sum(mac[i] * bits[m[f"s{i}"]] ** 2 for i in range(10)) / (mac.sum() * 32 ** 2)

    test_noms = {f"{pc}_{lam}" for pc, lam in CAS_TEST}
    qt = res[res.cas.isin(test_noms) & res.modes.notna()]
    qt = qt[~qt.experience.str.match(r"rep\d_")]
    q = qt.groupby("experience").agg(cas=("cas", "count"), perte_dB=("delta_d1_psnr_dB", "min"), modes=("modes", "first"),
                                     backend=("backend", "first"))
    q = q[q.cas == len(CAS_TEST)]
    q["cout_relatif"] = q.modes.map(bops)
    q["procedure"] = np.where(q.index.str.startswith("v2_"), "v2 (sélection sur validation)", "v1")
    q.sort_values("cout_relatif").to_csv(f"{EQ_DRIVE}/qualite_cout.csv")


if __name__ == "__main__":
    brut, tableau = synthese_resultats()
    figure10(tableau)
    figure11(tableau)
    figure13(variabilite(resultats()))
    figure14(resultats(), tableau)
    table_qualite_cout(resultats())
    print("figures 10, 11, 13 et 14 enregistrées")
