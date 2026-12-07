"""Étape D — Correctif d'une ligne du décodeur des auteurs, appliqué à une COPIE du dépôt (notebook, section 11.8).

Défaut : dans src/model_types.py (révision b7a4ae2), decompress_blocks() écrit, à l'intérieur de la boucle sur les blocs,
    fetches = [self.x_hat, self.debug_tensors if debug else tf.no_op()]        (ligne 229)
tf.no_op() CRÉE une nouvelle opération dans le graphe TensorFlow à chaque appel : le graphe grossit d'un nœud par bloc,
et TensorFlow doit le retraiter à chaque sess.run (~285 ms par bloc au lieu de ~50).
compress_blocks() fait correctement « no_op = tf.no_op() » une seule fois avant sa boucle (lignes 191 et 197).
Correctif : créer le no_op une fois avant la boucle de decompress_blocks(), comme dans compress_blocks().
Même nuage décodé (D1 identique), −65 % d'énergie GPU pour le décodeur complet. Preuve : preuve_no_op.py.

    python3 d_decodeur_complet/corriger_depot.py      (affiche le diff)
"""
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from commun.config import DEPOT, DEPOT_CORRIGE

AVANT = "        dec_blocks = []\n        debug_t_list = []\n        for i, (strings, best_threshold_idx) in enumerate(blocks):"
APRES = ("        dec_blocks = []\n        debug_t_list = []\n"
         "        no_op = tf.no_op()                      # correctif : un seul nœud, créé avant la boucle\n"
         "        for i, (strings, best_threshold_idx) in enumerate(blocks):")
LIGNE_FAUTIVE = "self.debug_tensors if debug else tf.no_op()]"
LIGNE_CORRIGEE = "self.debug_tensors if debug else no_op]"


def creer_copie_corrigee(refaire=True):
    """Copie le dépôt des auteurs dans DEPOT_CORRIGE et y applique le correctif (l'original n'est pas modifié)."""
    if os.path.exists(DEPOT_CORRIGE) and not refaire:
        return
    shutil.rmtree(DEPOT_CORRIGE, ignore_errors=True)
    shutil.copytree(DEPOT, DEPOT_CORRIGE)
    chemin = f"{DEPOT_CORRIGE}/src/model_types.py"
    code = open(chemin).read()
    assert code.count(AVANT) == 1 and code.count(LIGNE_FAUTIVE) == 1, "le code ne correspond pas à la révision b7a4ae2"
    open(chemin, "w").write(code.replace(AVANT, APRES).replace(LIGNE_FAUTIVE, LIGNE_CORRIGEE))


if __name__ == "__main__":
    creer_copie_corrigee()
    print(subprocess.run(["diff", "-u", f"{DEPOT}/src/model_types.py", f"{DEPOT_CORRIGE}/src/model_types.py"],
                         capture_output=True, text=True).stdout)
