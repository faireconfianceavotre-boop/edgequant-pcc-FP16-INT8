"""Paramètres communs à toutes les étapes : emplacements, modèle, nuages, découpage des données, budget de qualité.

Tout le reste du code importe ses chemins et ses constantes d'ici : pour changer d'emplacement ou de cas,
il suffit de modifier ce fichier.
"""
import os

# ---------------------------------------------------------------------------------------------------------------
# Emplacements
# ---------------------------------------------------------------------------------------------------------------
# Stockage persistant (Google Drive). La variable PCC_DRIVE permet de relire les résultats sur une autre machine,
# par exemple pour refaire les figures sur un PC à partir d'une copie du dossier Drive.
DRIVE = os.environ.get("PCC_DRIVE", "/content/drive/MyDrive/pcc_edgequant")
RES = f"{DRIVE}/results"                 # mesures (CSV, JSON, journaux)
FIG = f"{DRIVE}/figures"                 # figures (PNG + PDF)
DATA_DRIVE = f"{DRIVE}/data"             # checkpoints et nuages, copie de sauvegarde

WORK = "/content/pcc"                    # disque local de Colab : rapide, perdu en fin de session
DATA = f"{WORK}/data"                    # checkpoints et nuages, copie de travail

PARTIES_DIR = f"{RES}/parties"           # étape B : énergie de chaque partie du codec
EQ = f"{WORK}/edgequant"                 # étape C : entrées exportées (ŷ, poids), locales
EQ_DRIVE = f"{RES}/edgequant"            # étape C et D : résultats
CONFIGS = f"{EQ_DRIVE}/configs"          # étape C : un fichier JSON par expérience
SHM = "/dev/shm/pcc"                     # étape D : fichiers intermédiaires du décodeur, en mémoire

# Dossier de ce code (pour lancer les programmes des différentes étapes)
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------------------------------------------
# Code des auteurs et environnements Python
# ---------------------------------------------------------------------------------------------------------------
DEPOT = "/content/pcc_geo_cnn_v2"                  # dépôt officiel mauriceqch/pcc_geo_cnn_v2 (révision b7a4ae2)
SRC = f"{DEPOT}/src"
DEPOT_CORRIGE = "/content/pcc_geo_cnn_v2_corrige"  # copie avec le correctif tf.no_op() (étape D)

# Environnement des auteurs : Python 3.6, TensorFlow 1.15, CUDA 10.0, cuDNN 7.6 (installé par installation/).
PY_TF = "/content/pcc_env/bin/python"
# LD_LIBRARY_PATH : pilote NVIDIA de Colab + CUDA 10 de l'environnement.
# TF_CUDNN_DETERMINISTIC=1 : noyaux cuDNN déterministes, indispensables au décodage entropique (voir a_reproduction/controles.py).
ENV_TF = dict(os.environ, LD_LIBRARY_PATH="/usr/lib64-nvidia:/content/pcc_env/lib", TF_CUDNN_DETERMINISTIC="1")
# Le banc PyTorch / TensorRT tourne dans le Python de Colab (« python3 »).

# ---------------------------------------------------------------------------------------------------------------
# Modèle et nuages
# ---------------------------------------------------------------------------------------------------------------
MODEL = "c4-ws"            # configuration finale de l'article (appelée c6 dans ses tableaux)
MODEL_CONFIG = "c3p"       # nom de son architecture dans model_configs.py
LAMBDAS = ["1.00e-05", "2.00e-05", "5.00e-05", "1.00e-04", "3.00e-04"]
CLOUDS = ["longdress_vox10_1300", "loot_vox10_1200", "redandblack_vox10_1550", "soldier_vox10_0690"]

# ---------------------------------------------------------------------------------------------------------------
# Règles de l'étude (sujet S4), fixées AVANT les mesures
# ---------------------------------------------------------------------------------------------------------------
# Trois jeux séparés : on ne choisit jamais rien sur le test.
CALIBRATION = ["loot_vox10_1200"]                                                  # bornes des activations INT8
CAS_VALIDATION = [("redandblack_vox10_1550", "1.00e-04")]                          # choix des couches INT8
CAS_TEST = [("longdress_vox10_1300", l) for l in LAMBDAS] + [("soldier_vox10_0690", "1.00e-04")]   # résultats rapportés
CAS_ENERGIE = [("longdress_vox10_1300", "1.00e-04")]                               # cas où l'énergie est mesurée

# Budget de qualité : une configuration est acceptée si, sur CHAQUE cas de test, la perte de D1 PSNR
# par rapport au décodeur FP32 des auteurs est d'au plus 0,1 dB.
BUDGET_DB = 0.1

# Énergie CPU : Colab ne la mesure pas. Estimation = temps CPU × puissance par thread.
# Hypothèse (non confirmée) : Xeon Skylake 28 cœurs / 56 threads, 165 W, soit ~2,9 W par thread chargé.
CPU_W_PAR_THREAD = 165 / 56
