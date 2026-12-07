"""Étape B.2 — Où part l'énergie : tables par appel, par nuage et par couche (notebook, section 10.3).

Ne relance aucune mesure : relit les fichiers de results/parties/<cas>/. Pour chaque cas :

* par appel (un bloc, ou un nuage pour les étapes faites une fois) : temps, énergie GPU mesurée, puissance, temps CPU ;
* plancher : dès qu'un contexte CUDA existe, le GPU reste dans un état actif même sans calcul (puissance mesurée
  pendant « session_ouverte_repos »). L'énergie GPU est séparée en plancher (payé tant que la session est ouverte) et
  au-dessus du plancher (ce que le calcul ajoute, la seule partie qu'une quantification peut réduire) ;
* pour un nuage complet : énergie par appel × nombre d'appels d'une vraie (dé)compression. La recherche du seuil,
  mesurée sur un bloc sur quatre, est extrapolée à tous les blocs ;
* énergie d'une étape (figure 7) = GPU au-dessus du plancher (seulement pour les étapes qui appellent le GPU)
  + CPU estimé. Le GPU allumé qui attend n'est attribué à aucune étape : c'est un coût de l'organisation du pipeline ;
* couches : part du temps GPU de chaque couche dans sa partie (trace TensorFlow) ; son énergie est une ESTIMATION
  = cette part × énergie mesurée de la partie.

Tables écrites dans results/parties/ : parties_par_appel.csv, pipeline_par_nuage.csv, couches_energie.csv,
operations_par_partie.csv.

    python3 b_energie_parties/analyse.py
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from commun.config import CPU_W_PAR_THREAD, PARTIES_DIR

# Étapes appelées une fois par bloc (les autres : une fois par nuage)
PAR_BLOC = ["densification_blocs", "analyse", "hyper_analyse", "codage_z", "decodage_z", "hyper_synthese", "codage_y",
            "decodage_y", "synthese", "recherche_seuil", "seuillage_decodeur", "encodeur_complet", "decodeur_complet",
            "auteurs_decodeur_complet", "temoin_sess_run_vide", "temoin_envoi_bloc", "temoin_retour_bloc"]
# Étapes réelles d'une compression et d'une décompression, dans l'ordre
ENCODEUR = ["lecture_ply", "partition_octree", "densification_blocs", "analyse", "hyper_analyse", "codage_z", "decodage_z",
            "hyper_synthese", "codage_y", "decodage_y", "synthese", "recherche_seuil", "evaluation_nuage_encodeur", "ecriture_flux"]
DECODEUR = ["lecture_flux", "decodage_z", "hyper_synthese", "decodage_y", "synthese", "seuillage_decodeur", "reconstruction_ecriture_ply"]
RESEAUX = ["analyse", "hyper_analyse", "hyper_synthese", "synthese"]          # les réseaux de neurones (quantifiables)
SANS_GPU = ["lecture_ply", "partition_octree", "densification_blocs", "recherche_seuil", "evaluation_nuage_encodeur",
            "ecriture_flux", "lecture_flux", "seuillage_decodeur", "reconstruction_ecriture_ply"]


def dossiers_cas():
    return [d for d in sorted(glob.glob(f"{PARTIES_DIR}/*_*")) if os.path.exists(f"{d}/controle.json")]


def par_appel(dossier):
    """Une ligne par étape mesurée : valeurs par appel, plancher séparé, et totaux pour un nuage complet."""
    e = pd.read_csv(f"{dossier}/etapes.csv")
    n_blocs = len(pd.read_csv(f"{dossier}/controle_blocs.csv"))
    puissance = lambda nom: float((e.energie_gpu_J / e.duree_s)[e.etape == nom].iloc[0])
    p_repos, p_plancher = puissance("repos_avant_tensorflow"), puissance("session_ouverte_repos")
    m = e[e.appels.fillna(0) > 0].copy()
    m["puissance_moy_W"] = m.energie_gpu_J / m.duree_s
    m["temps_par_appel_ms"] = 1000 * m.duree_s / m.appels
    m["energie_gpu_par_appel_J"] = m.energie_gpu_J / m.appels
    m["energie_gpu_plancher_par_appel_J"] = p_plancher * m.duree_s / m.appels
    m["energie_gpu_au_dessus_par_appel_J"] = m.energie_gpu_par_appel_J - m.energie_gpu_plancher_par_appel_J
    m["cpu_par_appel_s"] = m.cpu_s / m.appels
    m["appels_par_nuage"] = np.where(m.etape.isin(PAR_BLOC), n_blocs, 1)
    for col in ("energie_gpu", "energie_gpu_plancher", "energie_gpu_au_dessus"):
        m[f"{col}_nuage_J"] = m[f"{col}_par_appel_J"] * m.appels_par_nuage
    m["temps_nuage_s"] = m.temps_par_appel_ms / 1000 * m.appels_par_nuage
    m["cpu_nuage_s"] = m.cpu_par_appel_s * m.appels_par_nuage
    m["energie_cpu_estimee_nuage_J"] = m.cpu_nuage_s * CPU_W_PAR_THREAD
    pc, lam = os.path.basename(dossier).rsplit("_", 1)
    m.insert(0, "lambda_", lam)
    m.insert(0, "nuage", pc)
    m["blocs"], m["gpu_repos_W"], m["gpu_plancher_W"] = n_blocs, p_repos, p_plancher
    return m


def pipeline_par_nuage(parties):
    """Chaque étape réelle de la compression et de la décompression d'un nuage, avec sa part d'énergie."""
    pipeline = pd.concat([parties[parties.etape.isin(liste)].assign(cote=cote, ordre=parties.etape.map({n: i for i, n in enumerate(liste)}))
                          for cote, liste in (("compression", ENCODEUR), ("decompression", DECODEUR))], ignore_index=True)
    groupe = ["nuage", "lambda_", "cote"]
    pipeline["part_energie_gpu_pct"] = 100 * pipeline.energie_gpu_nuage_J / pipeline.groupby(groupe).energie_gpu_nuage_J.transform("sum")
    pipeline["part_energie_au_dessus_pct"] = 100 * pipeline.energie_gpu_au_dessus_nuage_J / pipeline.groupby(groupe).energie_gpu_au_dessus_nuage_J.transform("sum")
    # Énergie propre d'une étape (figure 7) : ce que son calcul ajoute
    pipeline["energie_gpu_calcul_J"] = np.where(pipeline.etape.isin(SANS_GPU), 0.0, pipeline.energie_gpu_au_dessus_nuage_J.clip(lower=0))
    pipeline["energie_gpu_attente_J"] = pipeline.energie_gpu_nuage_J - pipeline.energie_gpu_calcul_J
    pipeline["energie_etape_J"] = pipeline.energie_gpu_calcul_J + pipeline.energie_cpu_estimee_nuage_J
    pipeline["part_etape_pct"] = 100 * pipeline.energie_etape_J / pipeline.groupby(groupe).energie_etape_J.transform("sum")
    return pipeline.sort_values(["nuage", "lambda_", "cote", "ordre"])


def controles(parties):
    """Somme des parties contre l'appel complet, et notre décodeur contre celui des auteurs."""
    for d in dossiers_cas():
        m = parties[parties.nuage + "_" + parties.lambda_ == os.path.basename(d)].set_index("etape")
        enc = m.loc[["analyse", "hyper_analyse", "codage_z", "decodage_z", "hyper_synthese", "codage_y", "decodage_y", "synthese"]]
        dec = m.loc[["decodage_z", "hyper_synthese", "decodage_y", "synthese"]]
        print(f"{os.path.basename(d):32s} somme des parties / appel complet : encodeur temps "
              f"{enc.temps_par_appel_ms.sum() / m.loc['encodeur_complet', 'temps_par_appel_ms']:.2f}, "
              f"énergie {enc.energie_gpu_par_appel_J.sum() / m.loc['encodeur_complet', 'energie_gpu_par_appel_J']:.2f} | décodeur temps "
              f"{dec.temps_par_appel_ms.sum() / m.loc['decodeur_complet', 'temps_par_appel_ms']:.2f}, "
              f"énergie {dec.energie_gpu_par_appel_J.sum() / m.loc['decodeur_complet', 'energie_gpu_par_appel_J']:.2f}"
              f" | décodeur des auteurs : {m.loc['auteurs_decodeur_complet', 'temps_par_appel_ms']:.1f} ms, "
              f"{m.loc['auteurs_decodeur_complet', 'energie_gpu_par_appel_J']:.2f} J par bloc")


def couches_energie(dossier, parties):
    """Couche par couche : temps GPU (trace TensorFlow, noyaux CUDA réellement exécutés), part dans sa partie,
    énergie estimée = part × énergie mesurée de la partie. MAC et statistiques depuis couches.csv."""
    desc = pd.read_csv(f"{dossier}/couches.csv")
    t = pd.read_csv(f"{dossier}/trace_operations.csv.gz")
    n_profil = t.bloc.nunique()
    t["operation"] = t.noeud.str.split(":").str[0]
    t["noyau_cuda"] = t.noeud.str.split("@@").str[-1].str[:80]
    gpu = t[t.appareil == "/device:GPU:0/stream:all"].copy()
    prefixes = sorted(desc.couche, key=len, reverse=True)

    def couche_de(op):
        for p in prefixes:
            if op.startswith(p + "/"):
                return p
        return "autre (addition résiduelle, codage entropique, copies…)"

    gpu["couche"] = gpu.operation.map(couche_de)
    m = parties[parties.nuage + "_" + parties.lambda_ == os.path.basename(dossier)].set_index("etape")
    lignes = []
    for partie in RESEAUX:
        g = gpu[gpu.etape == partie]
        total_us = g.duree_us.sum() / n_profil
        for couche, h in g.groupby("couche"):
            us = h.duree_us.sum() / n_profil
            lignes.append(dict(partie=partie, couche=couche, temps_gpu_us_par_bloc=us, part_du_temps_gpu_pct=100 * us / total_us,
                               energie_estimee_mJ_par_bloc=1000 * us / total_us * m.loc[partie, "energie_gpu_par_appel_J"],
                               energie_au_dessus_estimee_mJ_par_bloc=1000 * us / total_us * m.loc[partie, "energie_gpu_au_dessus_par_appel_J"],
                               noyaux_cuda=" | ".join(h.groupby("noyau_cuda").duree_us.sum().sort_values(ascending=False).index[:3])))
    r = pd.DataFrame(lignes).merge(desc, on=["partie", "couche"], how="left")
    r["ordre"] = r.couche.map({c: i for i, c in enumerate(desc.couche)}).fillna(999)
    pc, lam = os.path.basename(dossier).rsplit("_", 1)
    r.insert(0, "lambda_", lam)
    r.insert(0, "nuage", pc)
    # Toutes les opérations (GPU et CPU) regroupées par partie et par type, utile pour les parties entropiques
    ops = t[t.appareil.isin(["/device:GPU:0/stream:all", "/job:localhost/replica:0/task:0/device:CPU:0"])]
    ops = ops.assign(type_op=ops.libelle.fillna("").str.extract(r"= (\w+)\(", expand=False)
                     .fillna(ops.noeud.str.split(":").str[1].str.split("#").str[0]))
    ops = (ops.groupby(["etape", "appareil", "type_op"]).duree_us.sum() / n_profil).rename("temps_us_par_bloc").reset_index()
    ops.insert(0, "lambda_", lam)
    ops.insert(0, "nuage", pc)
    return r.sort_values(["ordre", "couche"]), ops


def main():
    parties = pd.concat([par_appel(d) for d in dossiers_cas()], ignore_index=True)
    parties.to_csv(f"{PARTIES_DIR}/parties_par_appel.csv", index=False)
    pipeline = pipeline_par_nuage(parties)
    pipeline.to_csv(f"{PARTIES_DIR}/pipeline_par_nuage.csv", index=False)
    controles(parties)
    resultats = [couches_energie(d, parties) for d in dossiers_cas()]
    couches = pd.concat([r for r, _ in resultats], ignore_index=True)
    couches.to_csv(f"{PARTIES_DIR}/couches_energie.csv", index=False)
    pd.concat([o for _, o in resultats], ignore_index=True).to_csv(f"{PARTIES_DIR}/operations_par_partie.csv", index=False)

    cas0 = pipeline[(pipeline.nuage == "longdress_vox10_1300") & (pipeline.lambda_ == "1.00e-04")]
    print(cas0[["cote", "etape", "appels_par_nuage", "temps_par_appel_ms", "energie_gpu_par_appel_J", "energie_gpu_calcul_J",
                "energie_cpu_estimee_nuage_J", "energie_etape_J", "part_etape_pct"]].round(2).to_string(index=False))
    c0 = couches[(couches.nuage == "longdress_vox10_1300") & (couches.lambda_ == "1.00e-04")]
    print(c0[["partie", "couche", "type", "noyau", "forme_sortie", "mac", "temps_gpu_us_par_bloc", "part_du_temps_gpu_pct",
              "energie_estimee_mJ_par_bloc"]].round(1).to_string(index=False))
    return parties, pipeline, couches


if __name__ == "__main__":
    main()
