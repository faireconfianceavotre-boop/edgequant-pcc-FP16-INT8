"""Outils communs : lancer un programme en arrière-plan, suivre son journal, décrire la machine."""
import os
import platform
import re
import shlex
import subprocess
import time

from commun.config import ENV_TF, DEPOT


def lancer_detache(commandes, journal, env=ENV_TF):
    """Lance une suite de commandes shell, l'une après l'autre, dans un processus détaché.

    Le processus continue même si le notebook se déconnecte ; la sortie de chaque commande est ajoutée au journal.
    Les mesures longues sont toujours lancées ainsi, et leurs résultats écrits sur Drive au fil de l'eau.
    """
    script = " ; ".join(f"{c} >> {shlex.quote(journal)} 2>&1" for c in commandes)
    return subprocess.Popen(["bash", "-c", script], env=env, start_new_session=True)


def attendre(processus, max_s=1560):
    """Attend la fin d'un processus détaché (au plus max_s secondes ; à rappeler si besoin)."""
    t0 = time.time()
    while processus.poll() is None and time.time() - t0 < max_s:
        time.sleep(20)
    print(time.strftime("%H:%M:%S"), "actif :", processus.poll() is None)


def suivre(journal, motif=r"\d\d:\d\d:\d\d |\S+\s+\S+_vox10_\d+_\S+\s+D1|Error|Traceback|ÉCHEC", n=12):
    """Affiche les dernières lignes utiles du journal d'une campagne détachée."""
    lignes = [l.rstrip() for l in open(journal, errors="ignore") if re.search(motif, l)]
    print("\n".join(lignes[-n:]))


def commande(texte):
    """Sortie d'une commande shell (texte)."""
    return subprocess.run(texte, shell=True, capture_output=True, text=True).stdout.strip()


def decrire_machine(**autres):
    """Description du runtime, à enregistrer avec toute mesure de temps ou d'énergie."""
    return dict(
        gpu=commande("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
        cpu=commande("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|MHz|L3'"),
        threads=os.cpu_count(),
        ram_Go=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
        noyau=platform.release(),
        depot=commande(f"git -C {DEPOT} rev-parse HEAD"),
        energie_cpu_mesurable=os.path.exists("/sys/class/powercap/intel-rapl"),
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        **autres)
