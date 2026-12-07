"""Étape C.5 — Tableau de synthèse, choix INT8 et variabilité (notebook, sections 11.6, 11.9 et 11.11).

Ne relance aucune mesure : relit results/edgequant/resultats.jsonl (PyTorch) et resultats_trt.jsonl (TensorRT).

* Tableau de synthèse : une ligne par expérience ; qualité = pire perte de D1 sur les 6 cas de test, coût (énergie,
  latence, mémoire) sur longdress λ = 1e-4 ; « dans_budget » si la perte reste ≥ −0,1 dB sur les 6 cas.
* Choix INT8 v2 (sélection sur la validation) et sa mesure finale sur le test.
* Variabilité : 3 répétitions des configurations principales, sur longdress et soldier.

    python3 c_quantification/analyse.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from commun.config import BUDGET_DB, CAS_TEST, EQ_DRIVE


def resultats():
    """Toutes les mesures (PyTorch + TensorRT réussies) ; pour une même expérience et un même cas, la dernière compte."""
    r = pd.read_json(f"{EQ_DRIVE}/resultats.jsonl", lines=True).assign(backend="pytorch")
    if os.path.exists(f"{EQ_DRIVE}/resultats_trt.jsonl"):
        t = pd.read_json(f"{EQ_DRIVE}/resultats_trt.jsonl", lines=True)
        r = pd.concat([r, t[t.statut == "ok"].assign(backend="tensorrt")], ignore_index=True)
    return r.drop_duplicates(["experience", "cas"], keep="last")


def synthese_resultats():
    """Une ligne par expérience. Référence des gains : FP32, cuDNN déterministe, lot 1 (réglage des auteurs).
    Les répétitions (rep1_ … rep3_, énergie sur deux nuages) sont résumées à part, par variabilite()."""
    r = resultats()
    q = r[~r.experience.str.match(r"rep\d_")]
    q = q.groupby("experience").agg(backend=("backend", "first"), cas=("cas", "count"), perte_max_dB=("delta_d1_psnr_dB", "min"),
                                    delta_moyen_dB=("delta_d1_psnr_dB", "mean"), points_diff_max=("points_differents", "max"))
    e = r[r.temps_par_bloc_ms.notna()].set_index("experience")[["temps_par_bloc_ms", "energie_par_bloc_mJ", "puissance_W", "memoire_max_Mio"]]
    s = q.join(e)
    ref = s.loc["fp32_det_lot1"]
    s["gain_energie_pct"] = 100 * (1 - s.energie_par_bloc_mJ / ref.energie_par_bloc_mJ)
    s["acceleration"] = ref.temps_par_bloc_ms / s.temps_par_bloc_ms
    s["dans_budget"] = (s.perte_max_dB >= -BUDGET_DB) & (s.cas == len(CAS_TEST))
    return r, s.sort_values("energie_par_bloc_mJ")


def ordre_int8_v1(tableau):
    """Ordre de sensibilité INT8 de la v1 (mesuré SUR LE TEST : procédure écartée, gardée pour la traçabilité)."""
    s = tableau[tableau.index.str.startswith("int8sim_seule_")]
    return [i.replace("int8sim_seule_", "") for i in s.sort_values("perte_max_dB", ascending=False).index]


def variabilite(res):
    """Moyenne et écart-type des 3 répétitions, par configuration et par nuage."""
    rep = res[res.experience.str.match(r"rep\d_") & res.temps_par_bloc_ms.notna()].copy()
    rep["configuration"] = rep.experience.str.replace(r"^rep\d_", "", regex=True)
    var = rep.groupby(["configuration", "cas"]).agg(
        n=("temps_par_bloc_ms", "count"), temps_ms=("temps_par_bloc_ms", "mean"), temps_ecart=("temps_par_bloc_ms", "std"),
        energie_mJ=("energie_par_bloc_mJ", "mean"), energie_ecart=("energie_par_bloc_mJ", "std"),
        puissance_W=("puissance_W", "mean"), perte_dB=("delta_d1_psnr_dB", "min"))
    var["energie_cv_pct"] = 100 * var.energie_ecart / var.energie_mJ
    return var


def choix_int8(res):
    """Choix des couches INT8 sur la validation (pilote.py) et mesure finale sur le test."""
    if not os.path.exists(f"{EQ_DRIVE}/choix_int8_validation.json"):
        return
    for fmt, c in json.load(open(f"{EQ_DRIVE}/choix_int8_validation.json")).items():
        print(f"{fmt:10s} ordre (validation) : {c['ordre']} | retenues : {c['couches_retenues']}")
        print("           sensibilité seule (dB) :", {k: round(v, 4) for k, v in c["sensibilite_validation"].items()})
    v2 = res[res.experience.str.startswith("v2_")]
    print(v2[v2.experience.str.contains("cumul")].groupby("experience").delta_d1_psnr_dB.min().round(4).to_string())
    print(v2[v2.experience.str.contains("choix_final")][["experience", "cas", "delta_d1_psnr_dB", "points_differents",
                                                          "temps_par_bloc_ms", "energie_par_bloc_mJ"]].round(4).to_string())


if __name__ == "__main__":
    brut, tableau = synthese_resultats()
    tableau.to_csv(f"{EQ_DRIVE}/tableau_synthese.csv")
    brut.to_csv(f"{EQ_DRIVE}/resultats_bruts.csv", index=False)
    pd.set_option("display.width", 250)
    print(tableau.round({"perte_max_dB": 4, "delta_moyen_dB": 4, "temps_par_bloc_ms": 2, "energie_par_bloc_mJ": 0,
                         "puissance_W": 1, "memoire_max_Mio": 0, "gain_energie_pct": 1, "acceleration": 2}).to_string())
    choix_int8(brut)
    var = variabilite(brut)
    var.to_csv(f"{EQ_DRIVE}/variabilite.csv")
    print(var.round(2).to_string())
