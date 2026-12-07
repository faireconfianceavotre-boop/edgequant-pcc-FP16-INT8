"""Étape A.2 — Exécuter le codec des auteurs et le mesurer (notebook, sections 3, 4 et 5).

On utilise les scripts officiels sans les modifier :

* compress_octree.py : découpe le nuage en blocs 64³ (octree niveau 4), puis pour chaque bloc analyse → y,
  hyper-analyse → z, codage entropique de z puis de y ; il décode ensuite le bloc et cherche, parmi 256 seuils,
  celui qui minimise l'erreur D1 du bloc (seuillage adaptatif, la partie lente) ; il écrit le flux (gzip).
* decompress_octree.py : à partir du seul flux et du checkpoint, décodage entropique de z, hyper-synthèse → σ,
  décodage entropique de y, synthèse → probabilité d'occupation, seuillage avec le seuil transmis.

Pour chaque exécution, lancer() enregistre le temps mur, le temps CPU, la mémoire maximale et la puissance du GPU
(nvidia-smi toutes les 200 ms). Colab ne mesure pas l'énergie du CPU.

Ce module est importé par campagne.py et controles.py.
"""
import gzip
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from commun.config import DATA, ENV_TF, MODEL, MODEL_CONFIG, PY_TF, SRC, WORK

EVALUER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluer.py")


def lancer(nom, arguments, env=ENV_TF, refaire=False):
    """Exécute un script du dépôt dans l'environnement des auteurs et renvoie les mesures de l'exécution.

    Les mesures sont gardées dans NOM.mesure.json : une exécution déjà faite n'est pas relancée (sauf refaire=True).
    """
    log, gpu_csv, fiche = f"{WORK}/logs/{nom}.log", f"{WORK}/logs/{nom}.gpu.csv", f"{WORK}/logs/{nom}.mesure.json"
    os.makedirs(os.path.dirname(log), exist_ok=True)
    if os.path.exists(fiche) and not refaire:
        return json.load(open(fiche))
    sonde = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,power.draw,utilization.gpu,memory.used",
                              "--format=csv,nounits", "-lms", "200", "-f", gpu_csv])
    debut = time.time()
    with open(log, "w") as sortie:
        processus = subprocess.Popen([PY_TF] + arguments, cwd=SRC, env=env, stdout=sortie, stderr=subprocess.STDOUT)
        _, statut, usage = os.wait4(processus.pid, 0)
    duree = time.time() - debut
    sonde.terminate()
    sonde.wait()
    gpu = pd.read_csv(gpu_csv, skipinitialspace=True)
    gpu.columns = ["horodatage", "puissance_W", "utilisation_pct", "memoire_MiB"]
    instants = pd.to_datetime(gpu["horodatage"]).astype("int64") / 1e9
    mesure = dict(code_retour=os.waitstatus_to_exitcode(statut), temps_s=duree, debut_unix=debut,
                  cpu_user_s=usage.ru_utime, cpu_sys_s=usage.ru_stime, ram_max_Mo=usage.ru_maxrss / 1024,
                  gpu_energie_J=float(np.trapezoid(gpu["puissance_W"], instants)),
                  gpu_puissance_moy_W=float(gpu["puissance_W"].mean()), gpu_puissance_max_W=float(gpu["puissance_W"].max()),
                  gpu_utilisation_moy_pct=float(gpu["utilisation_pct"].mean()),
                  gpu_memoire_max_MiB=float(gpu["memoire_MiB"].max()), journal=log)
    assert mesure["code_retour"] == 0, f"échec de {nom} : voir {log}"
    json.dump(mesure, open(fiche, "w"), indent=1)
    return mesure


def chemins(pc, lam):
    """Emplacements des fichiers d'un couple (nuage, λ)."""
    dossier = f"{WORK}/out/{pc}/{MODEL}/{lam}"
    os.makedirs(dossier, exist_ok=True)
    return dict(original=f"{DATA}/original/{pc}.ply", checkpoint=f"{DATA}/models/{MODEL}/{lam}", dossier=dossier,
                flux=f"{dossier}/{pc}_d1.ply.bin", decode_encodeur=f"{dossier}/{pc}_d1.ply.bin.enc.ply",
                decode=f"{dossier}/{pc}_d1.ply.bin.ply", ref=f"{DATA}/{pc}/{MODEL}/{lam}")


def compresser(pc, lam):
    """Compression officielle : seuils optimisés sur D1 (comme les auteurs), blocs 64³ (octree niveau 4)."""
    c = chemins(pc, lam)
    return lancer(f"{pc}_{lam}_compression", [
        "compress_octree.py", "--input_files", c["original"], "--output_files", c["flux"],
        "--dec_files", c["decode_encodeur"],            # reconstruction calculée par l'encodeur, pour contrôle
        "--checkpoint_dir", c["checkpoint"], "--model_config", MODEL_CONFIG,
        "--opt_metrics", "d1_mse", "--resolution", "1024", "--octree_level", "4"])


def decompresser(pc, lam, env=ENV_TF, suffixe=""):
    """Décompression officielle, à partir du flux binaire seul.

    Les auteurs (ev_experiment.py) évaluent la reconstruction faite par l'encodeur ; ici on exécute vraiment le décodeur.
    """
    c = chemins(pc, lam)
    return lancer(f"{pc}_{lam}_decompression{suffixe}", [
        "decompress_octree.py", "--input_files", c["flux"], "--output_files", c["decode"] + suffixe,
        "--checkpoint_dir", c["checkpoint"], "--model_config", MODEL_CONFIG], env=env)


def puissance_repos_gpu(n=15):
    """Puissance du GPU au repos (moyenne de n lectures nvidia-smi), pour pouvoir la retrancher."""
    valeurs = []
    for _ in range(n):
        valeurs.append(float(subprocess.run("nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits",
                                            shell=True, capture_output=True, text=True).stdout.strip()))
        time.sleep(0.2)
    return float(np.mean(valeurs))


def evaluer(pc, lam):
    """Métriques officielles du décodage (evaluer.py) + valeurs publiées par les auteurs pour le même cas."""
    c = chemins(pc, lam)
    sortie = f"{c['dossier']}/evaluation.json"
    r = subprocess.run([PY_TF, EVALUER, c["original"], c["decode"], c["decode_encodeur"], c["flux"], sortie],
                       env=ENV_TF, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    resultat = json.load(open(sortie))
    ref = json.load(open(f"{c['ref']}/report_d1.json"))           # rapport des auteurs (mesuré avec pc_error MPEG)
    resultat.update(auteurs_taille_octets=ref["pos_total_size_in_bytes"], auteurs_bpp=ref["pos_bits_per_input_point"],
                    auteurs_d1_psnr=ref["d1_psnr"], auteurs_d1_mse=ref["d1_mse"], auteurs_d2_psnr=ref.get("d2_psnr"))
    return resultat


def horodatages(journal, motif):
    """Instants (en secondes) des lignes du journal des auteurs qui contiennent un motif."""
    lignes = [l for l in open(journal, errors="ignore") if motif in l and re.match(r"\d{4}-\d\d-\d\d \d\d:", l)]
    return pd.to_datetime([l[:23] for l in lignes]).astype("int64").to_numpy() / 1e9


def detail_par_bloc(pc, lam):
    """Une ligne par bloc : octets des deux chaînes codées, seuil choisi, temps réseau et temps de recherche du seuil.

    Le flux est relu avec la même syntaxe que model_syntax.py ; les temps viennent des horodatages du journal.
    """
    c = chemins(pc, lam)
    with gzip.open(c["flux"], "rb") as f:
        lire = lambda n, t: np.frombuffer(f.read(np.dtype(t).itemsize * n), dtype=t)
        resolution, niveau, n_blocs = lire(1, np.uint16)[0], lire(1, np.uint8)[0], lire(1, np.uint16)[0]
        n_chaines, n_octree = lire(1, np.uint8)[0], lire(1, np.uint16)[0]
        lire(n_octree, np.uint8)
        blocs = []
        for b in range(n_blocs):
            seuil = int(lire(1, np.uint8)[0])
            tailles = []
            for _ in range(n_chaines):
                n = int(lire(1, np.uint16)[0])
                f.read(n)
                tailles.append(n)
            blocs.append(dict(bloc=b, indice_seuil=seuil, octets_y=tailles[0], octets_z=tailles[1]))
    blocs = pd.DataFrame(blocs)
    jc, jd = f"{WORK}/logs/{pc}_{lam}_compression.log", f"{WORK}/logs/{pc}_{lam}_decompression.log"
    blocs["compression_reseau_s"] = horodatages(jc, "Compress block: session done") - horodatages(jc, "Compress block: run session")
    blocs["compression_seuil_s"] = horodatages(jc, "Compress block: done") - horodatages(jc, "Compress block: compute optimal thresholds")
    blocs["decompression_reseau_s"] = horodatages(jd, ": session done") - horodatages(jd, ": run session")
    blocs.insert(0, "lambda", lam)
    blocs.insert(0, "nuage", pc)
    return blocs, dict(octets_octree=int(n_octree), blocs=int(n_blocs))
