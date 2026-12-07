# Étape D — Preuve du défaut dans le code d'origine (notebook, section 11.9, cellule « preuve »).
# S'exécute dans l'environnement des auteurs (Python 3.6, TensorFlow 1.15).
#
# src/model_types.py, révision b7a4ae2 :
#   - compress_blocks()   ligne 191 : no_op = tf.no_op()   créé UNE fois avant la boucle, puis réutilisé ligne 197 ;
#   - decompress_blocks() ligne 229 : fetches = [self.x_hat, self.debug_tensors if debug else tf.no_op()]
#     -> tf.no_op() est appelé À CHAQUE BLOC : chaque appel ajoute une opération au graphe TensorFlow.
# On appelle la fonction des auteurs, NON MODIFIÉE, et on compte les opérations du graphe avant et après ;
# puis la même boucle avec le correctif.
# Résultat (longdress λ = 1e-4) : +214 opérations pour 214 blocs, ~285 ms par bloc ; avec le correctif : +0.
#
#   python preuve_no_op.py FLUX.bin DOSSIER_CHECKPOINT
import gzip, sys, time, logging
sys.path.insert(0, "/content/pcc_geo_cnn_v2/src")
logging.disable(logging.CRITICAL)

# Les lignes concernées, lues dans le fichier des auteurs
lignes = open("/content/pcc_geo_cnn_v2/src/model_types.py").read().splitlines()
for debut, fin in ((186, 200), (220, 232)):
    for n in range(debut, fin + 1):
        print(f"    {n:4d}  {lignes[n - 1]}")
    print()

import numpy as np, tensorflow.compat.v1 as tf
from model_configs import ModelConfigType
from model_syntax import load_compressed_file
flux, ckpt = sys.argv[1], sys.argv[2]
with gzip.open(flux, "rb") as f:
    resolution, niveau, binstr, blocs = load_compressed_file(f)
x_shape = np.array([resolution] * 3, dtype=np.uint32) // 2 ** niveau
model = ModelConfigType["c3p"].build(); model.decompress()
config = tf.ConfigProto(); config.gpu_options.allow_growth = True
sess = tf.Session(config=config); tf.train.Saver().restore(sess, tf.train.latest_checkpoint(ckpt))
graphe = tf.get_default_graph()
model.decompress_blocks(sess, blocs[:4], x_shape)                 # échauffement
for essai in range(2):
    n0, t0 = len(graphe.get_operations()), time.time()
    model.decompress_blocks(sess, blocs, x_shape)                 # fonction des auteurs, telle quelle
    print(f"fonction des auteurs, passage {essai + 1} : {len(blocs)} blocs, opérations du graphe {n0} -> {len(graphe.get_operations())} "
          f"(+{len(graphe.get_operations()) - n0}), {1000 * (time.time() - t0) / len(blocs):.0f} ms par bloc")
# Même boucle avec le correctif (un seul tf.no_op() créé avant la boucle)
no_op = tf.no_op()
n0, t0 = len(graphe.get_operations()), time.time()
for chaines, idx in blocs:
    sess.run([model.x_hat, no_op], {model.x_shape_t: x_shape, **dict(zip(model.strings_t, [[s] for s in chaines]))})
print(f"avec le correctif            : {len(blocs)} blocs, opérations du graphe {n0} -> {len(graphe.get_operations())} "
      f"(+{len(graphe.get_operations()) - n0}), {1000 * (time.time() - t0) / len(blocs):.0f} ms par bloc")
