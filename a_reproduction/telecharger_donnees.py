"""Étape A.1 — Checkpoints officiels, références des auteurs et nuages de test (notebook, section 2).

* Checkpoints : archive Zenodo des auteurs (un zip de 5,5 Go, doi 10.5281/zenodo.18507162). On n'en télécharge que les
  fichiers utiles, par requêtes HTTP partielles (remotezip) : modèle c4-ws aux 5 λ, et pour chaque nuage les flux,
  métriques et journaux des auteurs (les valeurs auxquelles on se compare).
* Nuages : les quatre nuages de l'article (8i Voxelized Full Bodies, 10 bits), extraits des archives JPEG Pleno.

Tout est gardé sur Drive (DATA_DRIVE), puis copié sur le disque local (DATA).
Si la copie Drive est déjà complète, Zenodo n'est pas contacté (le serveur a répondu « erreur 500 » le 18 novembre).

    python3 a_reproduction/telecharger_donnees.py
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from remotezip import RemoteZip

from commun.config import CLOUDS, DATA, DATA_DRIVE, LAMBDAS, MODEL

ZENODO = "https://zenodo.org/api/records/18507162/files/pcc_geo_cnn_v2.zip/content"
RACINE = "pcc_geo_cnn_v2/"
# Le nom plenodb.jpeg.org ne se résout pas toujours depuis Colab : on essaie aussi l'adresse directe du stockage.
HOTES_PLENO = ["http://plenodb.jpeg.org", "http://plenodb.jpeg.org.website-eu-central-1.linodeobjects.com"]


def utile(nom):
    """Fichiers utiles de l'archive Zenodo : checkpoints, références des auteurs, tableau de résultats."""
    if nom.endswith("/") or "tfevents" in nom:
        return False
    if nom.startswith(f"{RACINE}models/{MODEL}/"):
        return True
    if nom == f"{RACINE}results/data.csv":
        return True
    for pc in CLOUDS:
        if nom.startswith(f"{RACINE}{pc}/{MODEL}/"):
            return nom.endswith(("_d1.ply.bin", ".json", ".log", "_d1.ply.bin.ply.pc_error"))
    return False


def telecharger_zenodo():
    complet = all(os.path.exists(f"{DATA_DRIVE}/models/{MODEL}/{lam}/checkpoint") for lam in LAMBDAS) \
        and os.path.exists(f"{DATA_DRIVE}/results/data.csv")
    if complet:
        print("copie Drive complète : téléchargement Zenodo inutile")
        return
    t0 = time.time()
    with RemoteZip(ZENODO) as archive:
        a_faire = [i for i in archive.infolist() if utile(i.filename)]
        for info in a_faire:
            cible = os.path.join(DATA_DRIVE, info.filename[len(RACINE):])
            if os.path.exists(cible) and os.path.getsize(cible) == info.file_size:
                continue
            os.makedirs(os.path.dirname(cible), exist_ok=True)
            with archive.open(info) as src, open(cible, "wb") as dst:
                dst.write(src.read())
    print(f"Zenodo : {len(a_faire)} fichiers, {sum(i.file_size for i in a_faire) / 1e6:.0f} Mo ({time.time() - t0:.0f} s)")


def telecharger_nuages():
    """Une image par séquence, extraite du zip de la séquence."""
    os.makedirs(f"{DATA_DRIVE}/original", exist_ok=True)
    for pc in CLOUDS:
        cible = f"{DATA_DRIVE}/original/{pc}.ply"
        if not os.path.exists(cible):
            for hote in HOTES_PLENO:
                try:
                    archive = RemoteZip(f"{hote}/pc/8ilabs/{pc.split('_')[0]}.zip")
                    break
                except Exception as erreur:
                    print("  hôte indisponible :", hote, type(erreur).__name__)
            with archive:
                membre = [i for i in archive.infolist() if i.filename.endswith(pc + ".ply")][0]
                with archive.open(membre) as src, open(cible, "wb") as dst:
                    dst.write(src.read())
        print(f"original {pc} : {os.path.getsize(cible) / 1e6:.1f} Mo")


if __name__ == "__main__":
    t0 = time.time()
    telecharger_zenodo()
    telecharger_nuages()
    os.makedirs(DATA, exist_ok=True)
    subprocess.run(f"cp -ru {DATA_DRIVE}/. {DATA}/", shell=True, check=True)
    print(subprocess.run(f"du -sh {DATA}/models {DATA}/original", shell=True, capture_output=True, text=True).stdout)
    print(f"données prêtes ({time.time() - t0:.0f} s)")
