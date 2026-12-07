# Étape D — Décodeur complet (notebook, section 11.8).
#
# Décodeur hybride, étape 1 (environnement des auteurs, TensorFlow 1.15, cuDNN déterministe) :
# flux binaire -> décodage entropique de z, hyper-synthèse, décodage entropique de y -> ŷ de chaque bloc.
# C'est le graphe model.decompress() des auteurs, dont on ne demande que ŷ (TensorFlow n'exécute pas la synthèse).
#   python decodeur_etape1.py --flux F.bin --checkpoint DIR --sortie Y.npz
import argparse, gzip, sys
sys.path.insert(0, "/content/pcc_geo_cnn_v2/src")
import numpy as np
p = argparse.ArgumentParser()
p.add_argument("--flux", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--sortie", required=True)
args = p.parse_args()
import tensorflow.compat.v1 as tf
from model_configs import ModelConfigType
from model_syntax import load_compressed_file
from utils.octree_coding import departition_octree

with gzip.open(args.flux, "rb") as f:
    resolution, niveau, binstr, blocs = load_compressed_file(f)
model = ModelConfigType["c3p"].build()
model.decompress()
config = tf.ConfigProto(); config.gpu_options.allow_growth = True
sess = tf.Session(config=config)
tf.train.Saver().restore(sess, tf.train.latest_checkpoint(args.checkpoint))
forme = (np.array([resolution] * 3, dtype=np.uint32) // 2 ** niveau).astype(np.int32)
y_hat = np.stack([sess.run(model.debug_tensors["y_hat"], {model.x_shape_t: forme, **dict(zip(model.strings_t, [[s] for s in chaines]))})[0]
                  for chaines, _ in blocs])
origines = np.vstack(departition_octree([np.zeros((1, 3))] * len(blocs), binstr, [0, 0, 0], [resolution] * 3, niveau)).astype(np.int32)
seuils = model.thresholds[[int(i) for _, i in blocs]]
np.savez(args.sortie, y_hat=y_hat, origines=origines, seuils=seuils)