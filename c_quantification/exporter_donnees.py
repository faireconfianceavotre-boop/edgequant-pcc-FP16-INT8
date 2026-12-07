"""Étape C.1 — Exporter les entrées de la synthèse, ses poids et les données de calibration (notebook, section 11.1).

Lance exporter.py (environnement des auteurs, TensorFlow FP32, cuDNN déterministe) pour les trois jeux séparés,
comme le demande le sujet (« séparer réglage, validation et test ; ne jamais optimiser sur le test ») :

    calibration (bornes INT8)            loot, à chaque λ
    validation (choix des couches INT8)  redandblack à λ = 1e-4 (flux de la campagne)
    test (résultats rapportés)           longdress aux 5 λ et soldier à λ = 1e-4

Fichiers écrits dans /content/pcc/edgequant/donnees/ (poids_<λ>.npz, calib_<nuage>_<λ>.npz, test_<nuage>_<λ>.npz).

    python3 c_quantification/exporter_donnees.py      (après a_reproduction/campagne.py)
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from commun.config import CALIBRATION, CAS_TEST, CAS_VALIDATION, DATA, ENV_TF, EQ, EQ_DRIVE, LAMBDAS, MODEL, PY_TF, RES

EXPORTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exporter.py")


def exporter(mode, lam, entree, sortie):
    if os.path.exists(sortie):
        return "déjà fait"
    r = subprocess.run([PY_TF, EXPORTER, mode, "--checkpoint", f"{DATA}/models/{MODEL}/{lam}", "--sortie", sortie]
                       + (["--entree", entree] if entree else []),
                       env=ENV_TF, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    return r.stdout.strip().splitlines()[-1]


if __name__ == "__main__":
    for d in (f"{EQ}/donnees", EQ_DRIVE):
        os.makedirs(d, exist_ok=True)
    t0 = time.time()
    for lam in LAMBDAS:
        print("poids", lam, ":", exporter("poids", lam, None, f"{EQ}/donnees/poids_{lam}.npz")[:80])
        for pc in CALIBRATION:
            print("calibration", pc, lam, ":", exporter("calibration", lam, f"{DATA}/original/{pc}.ply", f"{EQ}/donnees/calib_{pc}_{lam}.npz"))
    for pc, lam in CAS_TEST + CAS_VALIDATION:
        print("test/validation", pc, lam, ":",
              exporter("test", lam, f"{RES}/cas/{pc}/{lam}/{pc}_d1.ply.bin", f"{EQ}/donnees/test_{pc}_{lam}.npz"))
    print(f"export terminé en {time.time() - t0:.0f} s")
