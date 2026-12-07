"""Étape C.6 — Figures 10, 11, 13 et 14 (notebook, sections 11.6 et 11.11). Relit les résultats ; ne mesure rien.

    Figure 10  énergie par bloc et perte de qualité de chaque configuration de la synthèse
    Figure 11  INT8 sélectif (simulé, v1) : sensibilité de chaque couche, puis cumul
    Figure 13  latence et énergie par bloc, moyenne ± écart-type de 3 répétitions, deux nuages
    Figure 14  qualité et coût de calcul théorique (BOPs = Σ MAC × bits des poids × bits des activations, % du FP32)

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


def figure13(var):
    ordre = ["fp32_det_lot1", "fp32_bench_lot1", "fp16_bench_lot1", "fp16_bench_lot16_cl", "trt_fp16_lot4"]
    noms = {"fp32_det_lot1": "FP32, cuDNN déterministe (auteurs)", "fp32_bench_lot1": "FP32, cuDNN benchmark",
            "fp16_bench_lot1": "FP16, PyTorch", "fp16_bench_lot16_cl": "FP16, PyTorch, lot 16, channels_last",
            "trt_fp16_lot4": "FP16, TensorRT, lot 4"}
    couleurs = dict(zip(ordre, [GRIS, ENCRE, BLEU, VERT, ORANGE]))
    fig, ax = plt.subplots(figsize=(9, 5))
    for cfg in ordre:
        for cas, marque in (("longdress_vox10_1300_1.00e-04", "o"), ("soldier_vox10_0690_1.00e-04", "s")):
            if (cfg, cas) not in var.index:
                continue
            v = var.loc[(cfg, cas)]
            ax.errorbar(v.temps_ms, v.energie_mJ, xerr=v.temps_ecart, yerr=v.energie_ecart, fmt=marque, color=couleurs[cfg], ms=8,
                        mfc="white", mew=2, capsize=3, label=noms[cfg] if cas.startswith("longdress") else None)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("latence de la synthèse par bloc (ms, échelle log)"); ax.set_ylabel("énergie GPU par bloc (mJ, échelle log)")
    ax.set_title("Latence et énergie : ○ longdress, □ soldier (λ = 1e-4) ; moyenne ± écart-type de 3 exécutions")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(); enregistrer(fig, "fig13_latence_energie")


def figure14(res):
    mac = mac_synthese()
    bits = {"fp32": 32, "fp16": 16, "int8": 8}

    def bops(modes):
        """Opérations binaires de la synthèse rapportées au FP32 : Σ MAC × bits poids × bits activations."""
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
    fig, ax = plt.subplots(figsize=(9, 5))
    groupes = {"FP32 / FP16 (PyTorch)": q[(q.backend == "pytorch") & ~q.modes.str.contains("int8")],
               "INT8 simulé, v1 (choix fait sur le test, à écarter)": q[q.modes.str.contains("int8") & (q.procedure == "v1") & (q.backend == "pytorch")],
               "INT8 simulé, v2 (choix sur la validation)": q[q.modes.str.contains("int8") & (q.procedure != "v1") & (q.backend == "pytorch")],
               "TensorRT": q[q.backend == "tensorrt"]}
    for (etiquette, g), couleur, marque in zip(groupes.items(), [BLEU, GRIS, VERT, ORANGE], ["o", "x", "D", "s"]):
        ax.scatter(100 * g.cout_relatif, g.perte_dB, color=couleur, marker=marque, s=45, label=etiquette, zorder=3)
    for nom in ("v2_signe_choix_final", "v2_non_signe_choix_final"):
        if nom in q.index:
            ax.annotate(nom.replace("v2_", "").replace("_choix_final", " : choix final"),
                        (100 * q.loc[nom, "cout_relatif"], q.loc[nom, "perte_dB"]), xytext=(6, -10), textcoords="offset points",
                        fontsize=8, color=ENCRE)
    ax.axhline(-BUDGET_DB, color=ENCRE, lw=1, ls="--"); ax.text(100, -BUDGET_DB, "budget −0,1 dB ", ha="right", va="bottom", fontsize=8.5)
    ax.set_xlabel("coût de calcul de la synthèse (opérations binaires, % du FP32)"); ax.set_ylabel("perte de D1, pire des 6 cas de test (dB)")
    ax.set_title("Qualité et coût de calcul (INT8 simulé : coût théorique, non exécuté en INT8 sur le T4)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); enregistrer(fig, "fig14_qualite_cout")
    q.sort_values("cout_relatif").to_csv(f"{EQ_DRIVE}/qualite_cout.csv")
    print(q.sort_values("cout_relatif")[["perte_dB", "cout_relatif", "backend"]].round(4).to_string())


if __name__ == "__main__":
    brut, tableau = synthese_resultats()
    figure10(tableau)
    figure11(tableau)
    figure13(variabilite(resultats()))
    figure14(resultats())
    print("figures 10, 11, 13 et 14 enregistrées")
