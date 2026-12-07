"""Étape C — Premiers essais TensorRT et précision réellement exécutée, couche par couche (notebook, section 11.5).

1. La synthèse complète en FP16, puis en « INT8 » sur toutes les couches (qualité seulement, longdress λ = 1e-4).
2. L'inspecteur du moteur donne, pour chaque couche, le format des données et le noyau CUDA (« tactique ») choisis.
3. Variante : une seule échelle INT8 par noyau au lieu d'une par canal — TensorRT choisit-il alors l'INT8 ?
Constat sur T4 : les déconvolutions 3D tournent en FP32/FP16 même avec les nœuds Q/DQ.

    python3 c_quantification/tests_tensorrt/essais_trt.py      (après exporter_donnees.py)
"""
import json
import os
import subprocess
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(ICI)))
import pandas as pd

from c_quantification.experiences import experience
from commun.config import EQ

QUANT = os.path.dirname(ICI)
SORTIE = f"{EQ}/essai_trt"


def lancer_trt(config):
    r = subprocess.run(f"cd {QUANT} && python3 edgequant_trt.py --config {config} --sortie {SORTIE}", shell=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1200)
    print("\n".join(l for l in r.stdout.splitlines() if "ÉCHEC" in l or " D1 " in l))


def precisions_moteur(nom):
    """Table des couches du moteur TensorRT d'une expérience (nom, type, formats d'entrée et de sortie, tactique)."""
    for l in open(f"{SORTIE}/moteurs_trt.jsonl"):
        m = json.loads(l)
        if m["experience"] == nom and m["couches_moteur"] and not m["couches_moteur"].startswith("indisponible"):
            t = pd.DataFrame(json.loads(m["couches_moteur"]))
            t["nom"] = t["nom"].str[:60]
            t["tactique"] = t.get("tactique", pd.Series(dtype=str)).astype(str).str[:45]
            return t


if __name__ == "__main__":
    os.makedirs(SORTIE, exist_ok=True)
    subprocess.run(f"rm -f {SORTIE}/*.jsonl", shell=True)
    un_cas = [("longdress_vox10_1300", "1.00e-04")]
    for p in ("fp16", "int8"):
        lancer_trt(experience(f"essai_trt_{p}", cas=un_cas, precision=p, lot=4, energie_sur=[]))
        print(f"\nessai_trt_{p}")
        print(precisions_moteur(f"essai_trt_{p}").to_string())
    lancer_trt(experience("essai_trt_int8_poids_tenseur", cas=un_cas, precision="int8", int8_poids="tenseur", lot=4, energie_sur=[]))
    t = precisions_moteur("essai_trt_int8_poids_tenseur")
    print(t[t.type.str.contains("Deconv|Conv", na=False)][["nom", "tactique"]].to_string())
