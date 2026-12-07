"""Étape B.1 — Lancer la mesure de chaque partie du codec (notebook, section 10.2).

Pourquoi : pour choisir où quantifier, il faut savoir quelle partie du pipeline consomme le plus. Le script des
auteurs exécute toutes les parties dans un seul appel TensorFlow par bloc ; mesure_parties.py reconstruit le même
graphe en gardant une poignée sur chaque tenseur intermédiaire, et mesure chaque partie seule (≥ 30 s chacune,
compteur d'énergie NVML), les étapes CPU, et le profil couche par couche.

    python3 b_energie_parties/lancer_mesures.py essai      # essai court (quelques secondes par étape) + contrôles
    python3 b_energie_parties/lancer_mesures.py campagne   # les 8 cas, ~15 min chacun, en arrière-plan

Résultats sur Drive dans results/parties/<nuage>_<λ>/ ; journal dans results/parties/journal.log.
"""
import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from commun.config import CLOUDS, DATA, ENV_TF, LAMBDAS, MODEL, PARTIES_DIR, PY_TF, RES
from commun.outils import decrire_machine, lancer_detache

MESURE_PARTIES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mesure_parties.py")
# Les 8 cas de l'étape A : longdress aux 5 λ, les trois autres nuages à λ = 1e-4
CAS_PARTIES = [("longdress_vox10_1300", "1.00e-04")] + [("longdress_vox10_1300", l) for l in LAMBDAS if l != "1.00e-04"] \
              + [(pc, "1.00e-04") for pc in CLOUDS[1:]]


def commande_parties(pc, lam, sortie, **options):
    """Ligne de commande de mesure_parties.py pour un cas. Le flux de référence est celui de la campagne (étape A)."""
    arguments = [PY_TF, MESURE_PARTIES,
                 "--original", f"{DATA}/original/{pc}.ply", "--checkpoint", f"{DATA}/models/{MODEL}/{lam}",
                 "--flux_ref", f"{RES}/cas/{pc}/{lam}/{pc}_d1.ply.bin", "--sortie", sortie]
    for cle, valeur in options.items():
        arguments += [f"--{cle}", str(valeur)]
    return " ".join(shlex.quote(a) for a in arguments)


def essai():
    """Deux essais rapides (résultats jetables) pour vérifier que tout s'enchaîne, puis les contrôles :
    parties exécutées séparément = appel complet, et décodeur des auteurs = notre décodeur, sur tous les blocs."""
    dossier = "/content/pcc/parties_essai"
    shutil.rmtree(dossier, ignore_errors=True)
    t0 = time.time()
    r = subprocess.run(commande_parties("longdress_vox10_1300", "1.00e-04", dossier, duree=2, pause=1, pas_seuil=60, blocs_profil=2),
                       shell=True, env=ENV_TF, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print("\n".join(l for l in r.stdout.splitlines() if "WARNING" not in l and "deprecat" not in l.lower())[-6000:])
    print(f"code retour {r.returncode}, {time.time() - t0:.0f} s")
    e, c = pd.read_csv(f"{dossier}/etapes.csv"), pd.read_csv(f"{dossier}/controle_blocs.csv")
    print(e[["etape", "duree_s", "energie_gpu_J", "cpu_s", "passes"]].round(2).to_string())
    print(c[["chaines_identiques_au_complet", "x_hat_identique_au_complet", "x_hat_decodeur_identique",
             "chaines_identiques_au_flux_campagne"]].sum().to_dict(), "sur", len(c), "blocs")
    print(c[["x_hat_ecart_max_complet", "x_hat_ecart_max_decodeur"]].max().to_dict())

    # Partie « couches » seule, avec une limite de temps (pour ne jamais bloquer)
    dossier2 = "/content/pcc/parties_essai_couches"
    shutil.rmtree(dossier2, ignore_errors=True)
    try:
        r = subprocess.run(commande_parties("longdress_vox10_1300", "1.00e-04", dossier2, blocs_profil=2) + " --couches_seulement",
                           shell=True, env=ENV_TF, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=420)
        sortie = r.stdout
    except subprocess.TimeoutExpired as ex:
        sortie = ex.stdout.decode() if isinstance(ex.stdout, bytes) else (ex.stdout or "")
        subprocess.run("pkill -f mesure_parties.py", shell=True)
        print("ARRÊTÉ APRÈS 420 s")
    print("\n".join(l for l in sortie.splitlines() if re.match(r"\d\d:\d\d:\d\d ", l) or "Error" in l)[-3000:])
    print(pd.read_csv(f"{dossier2}/couches.csv")[["partie", "couche", "type", "noyau", "forme_sortie", "mac"]].to_string())


def campagne():
    """Les 8 cas l'un après l'autre, dans un processus détaché (on repart de zéro)."""
    for ancien in glob.glob(f"{PARTIES_DIR}/*"):
        shutil.rmtree(ancien) if os.path.isdir(ancien) else os.remove(ancien)
    os.makedirs(PARTIES_DIR, exist_ok=True)
    json.dump(decrire_machine(), open(f"{PARTIES_DIR}/machine.json", "w"), indent=1)
    processus = lancer_detache([commande_parties(pc, lam, f"{PARTIES_DIR}/{pc}_{lam}") for pc, lam in CAS_PARTIES],
                               f"{PARTIES_DIR}/journal.log")
    print("lancé, pid", processus.pid, "|", len(CAS_PARTIES), "cas :", CAS_PARTIES)
    return processus


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["essai", "campagne"])
    {"essai": essai, "campagne": campagne}[p.parse_args().action]()
