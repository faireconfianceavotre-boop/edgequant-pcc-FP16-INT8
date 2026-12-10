"""Étape D — Mesure du décodeur complet, du flux binaire au fichier .ply (notebook, sections 11.8 et 11.12).

Chaque exécution part du flux binaire et finit par un .ply écrit sur disque : démarrage des programmes et chargement des
poids compris. Cinq décodeurs, 3 exécutions chacun en ordre alterné :

    auteurs              decompress_octree.py des auteurs, tel quel (TF 1.15, FP32, cuDNN déterministe)
    auteurs_corrige      le même avec le correctif tf.no_op() (corriger_depot.py)
    hybride_fp32_det     décodeur en deux programmes (ci-dessous), synthèse FP32, cuDNN déterministe
    hybride_fp32_bench   idem, synthèse FP32, cuDNN benchmark
    hybride_fp16         idem, synthèse FP16, lot de 16 blocs, channels_last

Décodeur hybride : le décodage entropique des auteurs est une opération TensorFlow 1.15 et PyTorch tourne dans un autre
Python. 1) decodeur_etape1.py (TF, cuDNN déterministe) : flux → décodage entropique de z, hyper-synthèse, décodage
entropique de y → ŷ écrit en mémoire (/dev/shm). 2) decodeur_etape2.py (PyTorch) : synthèse, seuillage, écriture du .ply.

Mesures par exécution : énergie GPU (compteur NVML) et énergie au-dessus du repos mesuré juste avant (15 s d'attente
puis 5 s de mesure), durée, temps CPU des programmes, D1 PSNR du .ply réellement écrit.
Résultats ajoutés à results/edgequant/decodeur_complet.csv.

Note : longdress a été mesuré en deux fois dans le notebook (11.8 : 4 décodeurs ; puis auteurs_corrige), soldier en une
fois avec cette fonction (11.12). Mêmes commandes, même protocole.

    python3 d_decodeur_complet/mesurer_decodeurs.py soldier_vox10_0690 1.00e-04
    python3 d_decodeur_complet/mesurer_decodeurs.py redandblack_vox10_1550 1.00e-04 1 \\
        /content/drive/MyDrive/pcc_edgequant/results/edgequant/decodeur_complet_redandblack_2threads.csv
"""
import os
import resource
import subprocess
import sys
import time

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ICI))
sys.path.insert(0, os.path.join(os.path.dirname(ICI), "c_quantification"))
import numpy as np
import pandas as pd
import pynvml
from plyfile import PlyData

import edgequant
from commun.config import DATA, DEPOT, DEPOT_CORRIGE, ENV_TF, EQ, EQ_DRIVE, MODEL, MODEL_CONFIG, PY_TF, RES, SHM
from d_decodeur_complet.corriger_depot import creer_copie_corrigee

pynvml.nvmlInit()
_GPU = pynvml.nvmlDeviceGetHandleByIndex(0)


def energie():
    """Compteur d'énergie du GPU, en joules."""
    return pynvml.nvmlDeviceGetTotalEnergyConsumption(_GPU) / 1000


def lire_ply(chemin):
    v = PlyData.read(chemin)["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)


def decodeurs(pc, lam):
    """Commandes (et environnement) de chaque décodeur pour un cas."""
    flux, ckpt, poids = f"{RES}/cas/{pc}/{lam}/{pc}_d1.ply.bin", f"{DATA}/models/{MODEL}/{lam}", f"{EQ}/donnees/poids_{lam}.npz"
    etape1 = f"{PY_TF} {ICI}/decodeur_etape1.py --flux {flux} --checkpoint {ckpt} --sortie {SHM}/y.npz"
    etape2 = lambda o: f"python3 {ICI}/decodeur_etape2.py --entree {SHM}/y.npz --poids {poids} --sortie {SHM}/sortie.ply {o}"
    auteurs = lambda depot: (f"cd {depot}/src && {PY_TF} decompress_octree.py --input_files {flux} --output_files {SHM}/sortie.ply "
                             f"--checkpoint_dir {ckpt} --model_config {MODEL_CONFIG}")
    return {"auteurs": [(auteurs(DEPOT), ENV_TF)],
            "auteurs_corrige": [(auteurs(DEPOT_CORRIGE), ENV_TF)],
            "hybride_fp32_det": [(etape1, ENV_TF), (etape2("--precision fp32 --cudnn deterministe --lot 1"), os.environ)],
            "hybride_fp32_bench": [(etape1, ENV_TF), (etape2("--precision fp32 --cudnn benchmark --lot 1"), os.environ)],
            "hybride_fp16": [(etape1, ENV_TF), (etape2("--precision fp16 --cudnn benchmark --lot 16 --memoire channels_last"), os.environ)]}


def mesurer_decodeurs(pc, lam, repetitions=3, fichier=f"{EQ_DRIVE}/decodeur_complet.csv"):
    creer_copie_corrigee(refaire=False)
    os.makedirs(SHM, exist_ok=True)
    cmds = decodeurs(pc, lam)
    original = np.load(f"{EQ}/donnees/test_{pc}_{lam}.original.npy")     # écrit par edgequant.py (étape C)
    lignes = []
    for r in range(repetitions):
        for nom in (list(cmds) if r % 2 == 0 else list(cmds)[::-1]):    # ordre alterné
            subprocess.run(f"rm -f {SHM}/*", shell=True)
            time.sleep(15)                                                # retour du GPU au repos (aucun contexte CUDA)
            e0 = energie(); time.sleep(5); repos_W = (energie() - e0) / 5
            ligne = dict(nuage=pc, decodeur=nom, repetition=r, repos_W=repos_W)
            cpu0 = resource.getrusage(resource.RUSAGE_CHILDREN)
            e_debut, t_debut = energie(), time.time()
            for i, (cmd, env) in enumerate(cmds[nom]):
                e_i, t_i = energie(), time.time()
                sortie = subprocess.run(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                assert sortie.returncode == 0, sortie.stdout[-2000:]
                ligne[f"etape{i + 1}_s"], ligne[f"etape{i + 1}_J"] = time.time() - t_i, energie() - e_i
            ligne["duree_s"], ligne["energie_gpu_J"] = time.time() - t_debut, energie() - e_debut
            cpu1 = resource.getrusage(resource.RUSAGE_CHILDREN)
            ligne["cpu_s"] = (cpu1.ru_utime + cpu1.ru_stime) - (cpu0.ru_utime + cpu0.ru_stime)
            ligne["energie_au_dessus_repos_J"] = ligne["energie_gpu_J"] - repos_W * ligne["duree_s"]
            nuage = lire_ply(f"{SHM}/sortie.ply")
            ligne.update(d1_psnr=edgequant.d1_psnr(original, nuage)["d1_psnr"], points=len(nuage))
            lignes.append(ligne)
            ancien = pd.read_csv(fichier) if os.path.exists(fichier) else pd.DataFrame()
            pd.concat([ancien, pd.DataFrame([ligne])], ignore_index=True).to_csv(fichier, index=False)
            print(f"{pc[:9]} {nom:20s} rép. {r} : {ligne['duree_s']:6.1f} s, {ligne['energie_gpu_J']:7.0f} J GPU, "
                  f"CPU {ligne['cpu_s']:6.1f} s, D1 {ligne['d1_psnr']:.4f}", flush=True)
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    # NUAGE LAMBDA [RÉPÉTITIONS] [FICHIER.csv] ; le contrôle de redandblack (section 11.13) : 1 répétition,
    # fichier decodeur_complet_redandblack_2threads.csv, pour ne pas le mélanger aux mesures de la figure 12.
    pc, lam = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    d = mesurer_decodeurs(pc, lam, reps, sys.argv[4]) if len(sys.argv) > 4 else mesurer_decodeurs(pc, lam, reps)
    print(d.groupby("decodeur")[["duree_s", "energie_gpu_J", "cpu_s", "d1_psnr"]].agg(["mean", "std"]).round(2).to_string())
