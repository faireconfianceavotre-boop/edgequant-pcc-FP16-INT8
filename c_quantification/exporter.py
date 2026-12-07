# Étape C.1 — Export des entrées de la synthèse et de ses poids (notebook, section 11.1).
# S'exécute dans l'environnement des auteurs (Python 3.6, TensorFlow 1.15) ; lancé par exporter_donnees.py.
#
# Exporte, avec le code et le checkpoint des auteurs (TensorFlow 1.15, FP32, cuDNN déterministe), tout ce qu'il faut
# pour exécuter la synthèse ailleurs (PyTorch) :
#   - mode "test"        : depuis un flux compressé : latents décodés ŷ de chaque bloc (entrée de la synthèse),
#                          seuil transmis, origine du bloc, nuage décodé de référence, et x̂ FP32 de 16 blocs (contrôle) ;
#   - mode "calibration" : depuis un nuage original : ŷ de chaque bloc (pas de recherche de seuil), pour calibrer l'INT8
#                          sur des nuages différents de ceux du test ;
#   - mode "poids"       : noyaux et biais des 10 couches de la synthèse.
#   python exporter.py MODE --checkpoint DIR --entree FICHIER --sortie FICHIER.npz
import argparse, gzip, os, sys
sys.path.insert(0, "/content/pcc_geo_cnn_v2/src")
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["test", "calibration", "poids"])
p.add_argument("--checkpoint", required=True)
p.add_argument("--entree", default=None)
p.add_argument("--sortie", required=True)
args = p.parse_args()

import tensorflow.compat.v1 as tf
from model_configs import ModelConfigType
from model_types import sparse_to_dense
from model_syntax import load_compressed_file
from utils import pc_io
from utils.octree_coding import partition_octree, departition_octree

ckpt = tf.train.latest_checkpoint(args.checkpoint)
PREFIXE = "synthesis_transform_progressive_v2/"
COUCHES = ["synthesis_block/conv3d_transpose", "synthesis_block/conv3d_transpose_1", "synthesis_block/conv3d_transpose_2",
           "synthesis_block_1/conv3d_transpose_3", "synthesis_block_1/conv3d_transpose_4", "synthesis_block_1/conv3d_transpose_5",
           "synthesis_block_2/conv3d_transpose_6", "synthesis_block_2/conv3d_transpose_7", "synthesis_block_2/conv3d_transpose_8",
           "conv3d_transpose_9"]

if args.mode == "poids":
    lecteur = tf.train.load_checkpoint(ckpt)
    poids = {}
    for i, nom in enumerate(COUCHES):
        poids[f"s{i}_noyau"] = lecteur.get_tensor(PREFIXE + nom + "/kernel")    # (k, k, k, Cout, Cin)
        poids[f"s{i}_biais"] = lecteur.get_tensor(PREFIXE + nom + "/bias")
    np.savez(args.sortie, noms=np.array(COUCHES), checkpoint=ckpt, **poids)
    print("poids :", {k: v.shape for k, v in poids.items() if k.endswith("noyau")})
    sys.exit(0)

config = tf.ConfigProto()
config.gpu_options.allow_growth = True
model = ModelConfigType["c3p"].build()

if args.mode == "test":
    with gzip.open(args.entree, "rb") as f:
        resolution, niveau, binstr, blocs = load_compressed_file(f)
    model.decompress()
    sess = tf.Session(config=config)
    tf.train.Saver().restore(sess, ckpt)
    forme = (np.array([resolution] * 3, dtype=np.uint32) // 2 ** niveau).astype(np.int32)
    y_hat, seuils, points, x_ref = [], [], [], []
    for i, (chaines, indice) in enumerate(blocs):
        yh, xh = sess.run([model.debug_tensors["y_hat"], model.x_hat],
                          {model.x_shape_t: forme, **dict(zip(model.strings_t, [[s] for s in chaines]))})
        y_hat.append(yh[0]); seuils.append(int(indice))
        points.append(np.argwhere(xh[0, 0] > model.thresholds[indice]).astype(np.float32))   # comme decompress_blocks()
        if i < 16:
            x_ref.append(xh[0])
    origines = np.vstack(departition_octree([np.zeros((1, 3))] * len(blocs), binstr, [0, 0, 0], [resolution] * 3, niveau))
    nuage = np.vstack(departition_octree(points, binstr, [0, 0, 0], [resolution] * 3, niveau)).astype(np.int32)
    np.savez(args.sortie, y_hat=np.stack(y_hat), indices_seuil=np.array(seuils), seuils=model.thresholds,
             origines=origines.astype(np.int32), nuage_reference=nuage, x_hat_reference_16=np.stack(x_ref), checkpoint=ckpt)
    print(f"{len(blocs)} blocs, ŷ {np.stack(y_hat).shape}, nuage de référence {nuage.shape[0]} points")
else:
    points = pc_io.load_pc(args.entree)
    _, _, forme = pc_io.get_shape_data(1024, "channels_first")
    blocs, _ = partition_octree(points, [0, 0, 0], forme[1:].copy(), 4)
    forme[1:] = forme[1:] // 2 ** 4
    x_shape = np.concatenate(((1,), forme))
    model.compress(x_shape)
    sess = tf.Session(config=config)
    tf.train.Saver().restore(sess, ckpt)
    y_hat = [sess.run(model.debug_tensors["y_hat"], {model.x: sparse_to_dense(b.astype(np.uint32), x_shape, "channels_first")})[0]
             for b in blocs]
    np.savez(args.sortie, y_hat=np.stack(y_hat), checkpoint=ckpt)
    print(f"{len(blocs)} blocs de calibration, ŷ {np.stack(y_hat).shape}")