"""Étape A.3 — Campagne de reproduction : compression → décompression → évaluation (notebook, sections 3 à 6).

* Étape A : longdress aux 5 débits (courbe débit-distorsion complète) et les 3 autres nuages à λ = 1e-4 (8 cas).
* Étape B : les 12 cas restants (option --complet).

Environ 11 minutes par cas sur T4, dont 9 pour la recherche des seuils (CPU). Après chaque cas, tout est copié sur Drive :

    results/mesures.csv        une ligne par cas : taille, débit, D1 (décodeur, encodeur, auteurs), temps, CPU, mémoire, énergie GPU
    results/blocs.csv          une ligne par bloc : octets de y et de z, seuil choisi, temps réseau, temps de recherche du seuil
    results/cas/<nuage>/<λ>/   flux, nuage décodé, erreurs par point, journaux, trace de puissance GPU
    results/machine.json       description du runtime

Relançable : un cas déjà fait est relu, pas recalculé.

    python3 a_reproduction/campagne.py [--complet]
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from a_reproduction.codec import chemins, compresser, decompresser, detail_par_bloc, evaluer, horodatages, puissance_repos_gpu
from commun.config import CLOUDS, LAMBDAS, MODEL, MODEL_CONFIG, RES, WORK
from commun.outils import decrire_machine

ETAPE_A = [("longdress_vox10_1300", l) for l in LAMBDAS] + [(pc, "1.00e-04") for pc in CLOUDS[1:]]
ETAPE_B = [(pc, l) for pc in CLOUDS[1:] for l in LAMBDAS if l != "1.00e-04"]


def duree_journal(journal):
    """Durée entre la première et la dernière ligne horodatée d'un journal des auteurs."""
    t = horodatages(journal, " INFO ")
    return float(t[-1] - t[0]) if len(t) > 1 else None


def cas_complet(pc, lam):
    """Compression, décompression, évaluation et sauvegarde d'un cas ; renvoie (ligne de mesures, détail par bloc)."""
    mc, md = compresser(pc, lam), decompresser(pc, lam)
    ev = evaluer(pc, lam)
    blocs, entete = detail_par_bloc(pc, lam)
    c = chemins(pc, lam)
    ligne = dict(nuage=pc, modele=MODEL, config=MODEL_CONFIG, lambda_=lam, **entete,
                 **{f"compression_{k}": v for k, v in mc.items()}, **{f"decompression_{k}": v for k, v in md.items()}, **ev,
                 compression_reseau_total_s=blocs.compression_reseau_s.sum(), compression_seuil_total_s=blocs.compression_seuil_s.sum(),
                 decompression_reseau_total_s=blocs.decompression_reseau_s.sum(),
                 octets_y=int(blocs.octets_y.sum()), octets_z=int(blocs.octets_z.sum()),
                 auteurs_compression_s=duree_journal(f"{c['ref']}/compress.log"))   # eux : D1 et D2 en une passe, GTX 1080 Ti
    # Copie sur Drive de tout ce qui concerne le cas
    cible = f"{RES}/cas/{pc}/{lam}"
    os.makedirs(cible, exist_ok=True)
    for f in [c["flux"], c["flux"] + ".enc.metric.json", c["decode"], f"{c['dossier']}/evaluation.json",
              f"{c['dossier']}/evaluation.erreurs.npz"]:
        shutil.copy(f, cible)
    for etape in ("compression", "decompression"):
        for ext in ("log", "gpu.csv", "mesure.json"):
            shutil.copy(f"{WORK}/logs/{pc}_{lam}_{etape}.{ext}", cible)
    return ligne, blocs


def main(cas):
    os.makedirs(RES, exist_ok=True)
    machine = decrire_machine(python_env="3.6", tensorflow="1.15.0", tensorflow_compression="1.3", cudatoolkit="10.0",
                              cudnn="7.6", gpu_repos_W=puissance_repos_gpu(), TF_CUDNN_DETERMINISTIC="1")
    json.dump(machine, open(f"{RES}/machine.json", "w"), indent=1)
    print(machine["gpu"], f"| repos {machine['gpu_repos_W']:.1f} W\n" + machine["cpu"])

    lignes, tous_blocs = [], []
    debut = time.time()
    for i, (pc, lam) in enumerate(cas):
        ligne, blocs = cas_complet(pc, lam)
        lignes.append(ligne)
        tous_blocs.append(blocs)
        pd.DataFrame(lignes).to_csv(f"{RES}/mesures.csv", index=False)
        pd.concat(tous_blocs).to_csv(f"{RES}/blocs.csv", index=False)
        print(f"[{i + 1}/{len(cas)}] {pc} λ={lam} : {ligne['taille_octets']} octets, {ligne['bpp']:.4f} bpp, "
              f"D1 {ligne['decodeur_d1_psnr']:.3f} dB (auteurs {ligne['auteurs_d1_psnr']:.3f} à {ligne['auteurs_bpp']:.4f} bpp), "
              f"compression {ligne['compression_temps_s']:.0f} s, décompression {ligne['decompression_temps_s']:.0f} s, "
              f"décodeur = encodeur : {ligne['decodeur_egal_encodeur']}  [{(time.time() - debut) / 60:.0f} min]", flush=True)
        print(f"   par bloc (médiane) : réseau à l'encodage {blocs.compression_reseau_s.median() * 1000:.0f} ms, "
              f"recherche du seuil {blocs.compression_seuil_s.median() * 1000:.0f} ms, "
              f"réseau au décodage {blocs.decompression_reseau_s.median() * 1000:.0f} ms")
    print("campagne terminée :", len(lignes), "cas")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--complet", action="store_true", help="ajoute les 12 cas de l'étape B (les 4 courbes complètes)")
    main(ETAPE_A + ETAPE_B if p.parse_args().complet else ETAPE_A)
