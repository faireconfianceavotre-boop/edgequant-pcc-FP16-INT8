# Étape A — Variables d'un checkpoint, regroupées par transformée (notebook, section 9).
# S'exécute dans l'environnement des auteurs (TensorFlow 1.15).
#
#   python lister_checkpoint.py DOSSIER_CHECKPOINT SORTIE.json
import sys, json, collections
import numpy as np
import tensorflow.compat.v1 as tf

# On ignore les variables de l'optimiseur (Adam) et le compteur d'itérations.
variables = [(n, s) for n, s in tf.train.list_variables(sys.argv[1]) if "Adam" not in n and "_power" not in n and n != "global_step"]
groupes = collections.OrderedDict()
for nom, forme in variables:
    groupes.setdefault(nom.split("/")[0], []).append((nom, forme, int(np.prod(forme)) if forme else 1))
json.dump(groupes, open(sys.argv[2], "w"), indent=1)
