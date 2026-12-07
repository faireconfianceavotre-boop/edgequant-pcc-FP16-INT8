"""Étape B.0 — Première répartition de l'énergie, à partir des seules mesures de l'étape A (notebook, section 10.1).

Le journal des auteurs horodate chaque bloc et la puissance du GPU a été échantillonnée toutes les 200 ms. On répartit
donc l'énergie GPU de chaque exécution entre : l'appel réseau (un seul sess.run par bloc, qui contient tout le réseau ET
le codage entropique), la recherche du seuil (CPU), et le reste (démarrage, octree, écriture).
Limite : l'appel réseau dure ~0,1 s par bloc, moins qu'un échantillon ; seule la somme sur les blocs a un sens.
C'est cette limite qui a motivé la mesure détaillée (lancer_mesures.py).

    python3 b_energie_parties/phases_campagne.py
"""
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from commun.config import RES

PHASES = {"compression": [("appel_reseau", "Compress block: run session", "Compress block: session done"),
                          ("recherche_seuil", "compute optimal thresholds", "Compress block: done")],
          "decompression": [("appel_reseau", ": run session", ": session done")]}


def instants(journal, motif):
    lignes = [l[:23] for l in open(journal, errors="ignore") if motif in l and re.match(r"\d{4}-\d\d-\d\d \d\d:", l)]
    return pd.to_datetime(lignes).astype("int64").to_numpy() / 1e9


if __name__ == "__main__":
    lignes = []
    for dossier in sorted(glob.glob(f"{RES}/cas/*/*")):
        pc, lam = dossier.split("/")[-2:]
        for etape, phases in PHASES.items():
            base = f"{dossier}/{pc}_{lam}_{etape}"
            g = pd.read_csv(base + ".gpu.csv", skipinitialspace=True)
            t = pd.to_datetime(g.iloc[:, 0]).astype("int64").to_numpy() / 1e9
            grille = np.arange(t[0], t[-1], 0.01)                    # grille de 10 ms, puissance interpolée
            puissance = np.interp(grille, t, g.iloc[:, 1].to_numpy())
            pris = np.zeros(len(grille), bool)
            for phase, debut, fin in phases:
                masque = np.zeros(len(grille), bool)
                for a, b in zip(instants(base + ".log", debut), instants(base + ".log", fin)):
                    masque |= (grille >= a) & (grille < b)
                pris |= masque
                lignes.append(dict(nuage=pc, lambda_=lam, etape=etape, phase=phase, duree_s=masque.sum() * 0.01,
                                   energie_gpu_J=puissance[masque].sum() * 0.01, puissance_moy_W=puissance[masque].mean()))
            lignes.append(dict(nuage=pc, lambda_=lam, etape=etape, phase="reste", duree_s=(~pris).sum() * 0.01,
                               energie_gpu_J=puissance[~pris].sum() * 0.01, puissance_moy_W=puissance[~pris].mean()))
    phases = pd.DataFrame(lignes)
    phases["part_energie_pct"] = 100 * phases.energie_gpu_J / phases.groupby(["nuage", "lambda_", "etape"]).energie_gpu_J.transform("sum")
    phases.to_csv(f"{RES}/phases_campagne.csv", index=False)
    print(phases.groupby(["etape", "phase"])[["duree_s", "energie_gpu_J", "puissance_moy_W", "part_energie_pct"]].mean().round(1).to_string())
