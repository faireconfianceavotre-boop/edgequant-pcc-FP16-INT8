# Étape B — Mesure séparée de chaque partie du codec (notebook, section 10.2).
# S'exécute dans l'environnement des auteurs (Python 3.6, TensorFlow 1.15) ; lancé par lancer_mesures.py.
#
# Mesure séparée de chaque partie du codec (temps, énergie GPU, temps CPU) et profil couche par couche.
# Le graphe est construit exactement comme CompressionModelV2.compress() des auteurs (model_types.py),
# mais on garde une poignée sur chaque tenseur intermédiaire pour pouvoir exécuter chaque partie seule.
# On vérifie aussi le décodeur tel que l'exécute decompress_octree.py (graphe model.decompress()) : même sortie, même coût.
#   python mesure_parties.py --original O.ply --checkpoint DIR --flux_ref F.bin --sortie DOSSIER
import argparse, json, os, resource, subprocess, sys, time
sys.path.insert(0, "/content/pcc_geo_cnn_v2/src")
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--original", required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--flux_ref", required=True)          # flux produit par compress_octree.py pendant la campagne
p.add_argument("--sortie", required=True)            # dossier de résultats (sur Drive)
p.add_argument("--duree", type=float, default=30)    # durée minimale de mesure de chaque partie (s)
p.add_argument("--pause", type=float, default=10)    # pause GPU inactif après chaque partie (s)
p.add_argument("--pas_seuil", type=int, default=4)   # recherche du seuil sur un bloc sur N (elle dure ~2 s par bloc)
p.add_argument("--blocs_profil", type=int, default=24)
p.add_argument("--couches_seulement", action="store_true")   # seulement la passe de référence et la partie 5 (couches)
args = p.parse_args()
os.makedirs(args.sortie, exist_ok=True)
LOCAL = "/content/pcc/parties_tmp/" + os.path.basename(os.path.normpath(args.sortie))
os.makedirs(LOCAL, exist_ok=True)
debut_script = time.time()

def journal(*m):
    print(time.strftime("%H:%M:%S"), *m, flush=True)

# ---------- 1. Sondes : nvidia-smi toutes les 100 ms + compteur d'énergie du GPU (NVML) ----------
CHAMPS = ["timestamp", "power.draw", "power.draw.instant", "utilization.gpu", "utilization.memory", "memory.used",
          "clocks.sm", "clocks.mem", "temperature.gpu", "pstate"]
def champs_ok(champs):
    return subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(champs), "--format=csv"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 0
if not champs_ok(CHAMPS):
    CHAMPS.remove("power.draw.instant")
sonde = subprocess.Popen(["nvidia-smi", "--query-gpu=" + ",".join(CHAMPS), "--format=csv,nounits",
                          "-lms", "100", "-f", f"{LOCAL}/gpu.csv"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
import atexit
atexit.register(sonde.terminate)                      # la sonde s'arrête aussi si le script échoue
try:
    import pynvml
    pynvml.nvmlInit()
    GPU = pynvml.nvmlDeviceGetHandleByIndex(0)
    pynvml.nvmlDeviceGetTotalEnergyConsumption(GPU)
    energie_mJ = lambda: float(pynvml.nvmlDeviceGetTotalEnergyConsumption(GPU))
except Exception as e:
    journal("compteur d'énergie NVML indisponible :", repr(e))
    energie_mJ = lambda: float("nan")

etapes, appels = [], []
def cpu_s():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime

def sauver():
    pd.DataFrame(etapes).to_csv(f"{args.sortie}/etapes.csv", index=False)
    pd.DataFrame(appels).to_csv(f"{args.sortie}/appels.csv.gz", index=False)
    subprocess.run(["cp", f"{LOCAL}/gpu.csv", f"{args.sortie}/gpu.csv"])

class Etape:
    """Délimite une étape : instants, énergie GPU (compteur NVML), temps CPU du processus."""
    def __init__(self, nom, **info):
        self.ligne = dict(etape=nom, **info)
    def __enter__(self):
        self.ligne.update(debut_unix=time.time(), energie_debut_mJ=energie_mJ(), cpu_debut_s=cpu_s())
        return self
    def __exit__(self, *exc):
        self.ligne.update(fin_unix=time.time(), energie_fin_mJ=energie_mJ(), cpu_fin_s=cpu_s())
        self.ligne["duree_s"] = self.ligne["fin_unix"] - self.ligne["debut_unix"]
        self.ligne["energie_gpu_J"] = (self.ligne["energie_fin_mJ"] - self.ligne["energie_debut_mJ"]) / 1000
        self.ligne["cpu_s"] = self.ligne["cpu_fin_s"] - self.ligne["cpu_debut_s"]
        etapes.append(self.ligne)
        journal(f"{self.ligne['etape']:28s} {self.ligne['duree_s']:7.1f} s {self.ligne['energie_gpu_J']:9.1f} J")
        sauver()

def pause(nom, duree):
    if args.couches_seulement and nom.startswith("pause_apres"):
        return
    with Etape(nom):
        time.sleep(duree)

pause("repos_avant_tensorflow", 15)   # GPU sans contexte CUDA : puissance de repos

# ---------- 2. Graphe des auteurs, avec poignées sur les tenseurs intermédiaires ----------
import tensorflow.compat.v1 as tf
import tensorflow_compression as tfc
from model_configs import ModelConfigType          # importe aussi model_types (qui patche GaussianConditional)
from model_types import sparse_to_dense
from model_opt import compute_optimal_thresholds
from model_syntax import load_compressed_file
from utils import pc_io
from utils.octree_coding import partition_octree
import gzip

points = pc_io.load_pc(args.original)
_, _, forme = pc_io.get_shape_data(1024, "channels_first")
blocs, binstr = partition_octree(points, [0, 0, 0], forme[1:].copy(), 4)
forme[1:] = forme[1:] // 2 ** 4
x_shape = np.concatenate(((1,), forme))                 # (1, 1, 64, 64, 64), comme compress_octree.py
journal(f"{len(points)} points, {len(blocs)} blocs, entrée {x_shape}")

model = ModelConfigType["c3p"].build()
# Même ordre de création que CompressionModelV2.compress() : les noms de variables du checkpoint correspondent.
A = model.analysis_transform_class(model.num_filters, data_format=model.data_format)
S = model.synthesis_transform_class(model.num_filters, data_format=model.data_format)
HA = model.hyper_analysis_transform_class(model.num_filters, data_format=model.data_format)
HS = model.hyper_synthesis_transform_class(model.num_filters, data_format=model.data_format)
EB = tfc.EntropyBottleneck(data_format=model.data_format)
x = tf.placeholder(tf.float32, shape=x_shape)
y = A(x)
z = HA(y)
z_string = EB.compress(z)
z_hat = EB.decompress(z_string, tf.shape(z)[1:], channels=model.num_filters)
sigma_hat = HS(z_hat)
GC = tfc.GaussianConditional(sigma_hat, model.scale_table, dtype=tf.float32)
y_string = GC.compress(y)
y_hat = GC.decompress(y_string)
x_hat = S(y_hat)
# Opérations témoins : coût d'un sess.run vide, envoi d'un bloc vers le GPU, retour d'un bloc vers le CPU
with tf.device("/gpu:0"):
    temoin_vide = tf.constant(0.0) + 1.0
    temoin_envoi = tf.reduce_sum(x)
    s_scalaire = tf.placeholder(tf.float32, ())
    temoin_retour = tf.fill(x_shape, s_scalaire)

config = tf.ConfigProto()
config.gpu_options.allow_growth = True                 # comme les scripts des auteurs
sess = tf.Session(config=config)
sess.run(tf.global_variables_initializer())
ckpt = tf.train.latest_checkpoint(args.checkpoint)
noms_graphe = sorted(v.op.name for v in tf.global_variables())
noms_ckpt = sorted(n for n, _ in tf.train.list_variables(ckpt))
tf.train.Saver().restore(sess, ckpt)
controle = dict(checkpoint=ckpt, blocs=len(blocs), points=int(len(points)),
                variables_graphe=len(noms_graphe), variables_absentes_du_checkpoint=[n for n in noms_graphe if n not in noms_ckpt])
pause("session_ouverte_repos", 15)    # contexte CUDA créé, poids chargés, rien ne tourne

# ---------- 3. Passe de référence : chaîne complète bloc par bloc, et contrôles ----------
with gzip.open(args.flux_ref, "rb") as f:
    _, _, _, flux_blocs = load_compressed_file(f)
seuils = model.thresholds
X, Y, Z, ZS, ZH, SG, YS, YH, XH = ([] for _ in range(9))
ctl = []
with Etape("passe_de_reference"):
    for b, bloc in enumerate(blocs):
        xv = sparse_to_dense(bloc.astype(np.uint32), x_shape, "channels_first")
        ys_ref, zs_ref, xh_ref = sess.run([y_string, z_string, x_hat], {x: xv})      # comme compress_blocks()
        yv = sess.run(y, {x: xv}); zv = sess.run(z, {y: yv})
        zs = sess.run(z_string, {z: zv}); zh = sess.run(z_hat, {z_string: zs, z: zv})
        sg = sess.run(sigma_hat, {z_hat: zh}); ys = sess.run(y_string, {y: yv, sigma_hat: sg})
        yh = sess.run(y_hat, {y_string: ys, sigma_hat: sg}); xh = sess.run(x_hat, {y_hat: yh})
        xh_dec = sess.run(x_hat, {z_string: zs, y_string: ys, z: zv})                    # chemin du décodeur
        for liste, v in zip((X, Y, Z, ZS, ZH, SG, YS, YH, XH), (xv, yv, zv, zs, zh, sg, ys, yh, xh)):
            liste.append(v)
        (fy, fz), fseuil = flux_blocs[b]
        ctl.append(dict(bloc=b, points=len(bloc), octets_y=len(ys[0]), octets_z=len(zs[0]),
                        chaines_identiques_au_complet=bool(ys[0] == ys_ref[0] and zs[0] == zs_ref[0]),
                        x_hat_identique_au_complet=bool(np.array_equal(xh, xh_ref)),
                        x_hat_ecart_max_complet=float(np.abs(xh - xh_ref).max()),
                        x_hat_decodeur_identique=bool(np.array_equal(xh_dec, xh)),
                        x_hat_ecart_max_decodeur=float(np.abs(xh_dec - xh).max()),
                        chaines_identiques_au_flux_campagne=bool(ys[0] == fy and zs[0] == fz),
                        seuil_campagne=int(fseuil)))
pd.DataFrame(ctl).to_csv(f"{args.sortie}/controle_blocs.csv", index=False)
journal("contrôles :", {k: int(pd.DataFrame(ctl)[k].sum()) for k in
                        ("chaines_identiques_au_complet", "x_hat_identique_au_complet", "x_hat_decodeur_identique",
                         "chaines_identiques_au_flux_campagne")}, "sur", len(ctl))

# ---------- 4. Mesure de chaque partie : on répète tous les blocs jusqu'à atteindre la durée minimale ----------
N = len(blocs)
PARTIES = [
    # (nom, côté, sortie demandée, entrées fournies)
    ("analyse",           "encodeur", y,         lambda b: {x: X[b]}),
    ("hyper_analyse",     "encodeur", z,         lambda b: {y: Y[b]}),
    ("codage_z",          "encodeur", z_string,  lambda b: {z: Z[b]}),
    ("decodage_z",        "les deux", z_hat,     lambda b: {z_string: ZS[b], z: Z[b]}),   # z ne sert qu'à donner la forme
    ("hyper_synthese",    "les deux", sigma_hat, lambda b: {z_hat: ZH[b]}),
    ("codage_y",          "encodeur", y_string,  lambda b: {y: Y[b], sigma_hat: SG[b]}),
    ("decodage_y",        "les deux", y_hat,     lambda b: {y_string: YS[b], sigma_hat: SG[b]}),
    ("synthese",          "les deux", x_hat,     lambda b: {y_hat: YH[b]}),
    ("encodeur_complet",  "ensemble", [y_string, z_string, x_hat], lambda b: {x: X[b]}),
    ("decodeur_complet",  "ensemble", x_hat,     lambda b: {z_string: ZS[b], y_string: YS[b], z: Z[b]}),
    ("temoin_sess_run_vide", "témoin", temoin_vide, lambda b: {}),
    ("temoin_envoi_bloc",    "témoin", temoin_envoi, lambda b: {x: X[b]}),
    ("temoin_retour_bloc",   "témoin", temoin_retour, lambda b: {s_scalaire: 1.0}),
]
def mesurer(session, nom, cote, sortie, entrees):
    """Exécute une partie sur tous les blocs, en boucle, pendant au moins args.duree secondes."""
    for b in range(min(N, 16)):                       # échauffement (non mesuré)
        session.run(sortie, entrees(b))
    with Etape(nom, cote=cote) as e:
        passe = 0
        while True:
            for b in range(N):
                t0, c0 = time.time(), time.perf_counter()
                session.run(sortie, entrees(b))
                appels.append(dict(etape=nom, passe=passe, bloc=b, debut_unix=t0, duree_s=time.perf_counter() - c0))
            passe += 1
            if time.time() - e.ligne["debut_unix"] >= args.duree:
                break
        e.ligne.update(passes=passe, appels=passe * N)
    pause(f"pause_apres_{nom}", args.pause)

for nom, cote, sortie, entrees in ([] if args.couches_seulement else PARTIES):
    mesurer(sess, nom, cote, sortie, entrees)

# ---------- 4 bis. Le décodeur tel que l'exécute decompress_octree.py : graphe model.decompress() des auteurs ----------
# Dans ce graphe, la taille du bloc arrive par un placeholder : les formes des tenseurs ne sont connues qu'à l'exécution.
graphe_dec = tf.Graph()
with graphe_dec.as_default():
    modele_dec = ModelConfigType["c3p"].build()
    modele_dec.decompress()
    sess_dec = tf.Session(config=config)
    tf.train.Saver().restore(sess_dec, ckpt)
    td = modele_dec.debug_tensors
    d_zh, d_sg, d_yh, d_xh = td["z_hat"], td["sigma_hat"], td["y_hat"], td["x_hat"]
forme_bloc = (np.array([1024] * 3, dtype=np.uint32) // 2 ** 4).astype(np.int32)   # comme decompress_octree.py
d_forme, d_ys, d_zs = modele_dec.x_shape_t, modele_dec.strings_t[0], modele_dec.strings_t[1]
ctl_dec = []
for b in range(N):
    xd = sess_dec.run(d_xh, {d_forme: forme_bloc, d_ys: YS[b], d_zs: ZS[b]})
    ctl_dec.append(dict(bloc=b, x_hat_identique=bool(np.array_equal(xd, XH[b])), ecart_max=float(np.abs(xd - XH[b]).max())))
pd.DataFrame(ctl_dec).to_csv(f"{args.sortie}/controle_decodeur_auteurs.csv", index=False)
journal("décodeur des auteurs, x_hat identique :", sum(c["x_hat_identique"] for c in ctl_dec), "sur", N)
PARTIES_AUTEURS = [
    ("auteurs_decodeur_complet", "ensemble", d_xh, lambda b: {d_forme: forme_bloc, d_ys: YS[b], d_zs: ZS[b]}),
]
for nom, cote, sortie, entrees in ([] if args.couches_seulement else PARTIES_AUTEURS):
    mesurer(sess_dec, nom, cote, sortie, entrees)

# Recherche du seuil (CPU) : même fonction et mêmes paramètres que compress_blocks(), sur un bloc sur pas_seuil
choix = []
with Etape("recherche_seuil", cote="encodeur") as e:
    for b in range(0, 0 if args.couches_seulement else N, args.pas_seuil):
        t0, c0 = time.time(), time.perf_counter()
        _, meilleurs = compute_optimal_thresholds(blocs[b], np.clip(XH[b][0, 0], 0.0, 1.0), seuils, 1024,
                                                  opt_metrics=["d1_mse"], max_deltas=[np.inf])
        appels.append(dict(etape="recherche_seuil", passe=0, bloc=b, debut_unix=t0, duree_s=time.perf_counter() - c0))
        choix.append(dict(bloc=b, seuil_mesure=int(meilleurs[0]), seuil_campagne=ctl[b]["seuil_campagne"]))
    e.ligne.update(passes=1, appels=len(choix))
pd.DataFrame(choix).to_csv(f"{args.sortie}/seuils.csv", index=False)
pause("pause_apres_recherche_seuil", args.pause)

# Autres étapes CPU du pipeline (mêmes fonctions que compress_octree.py / decompress_octree.py)
from model_syntax import save_compressed_file
from model_types import select_best_per_opt_metric
from utils.octree_coding import departition_octree
idx_seuil = [ctl[b]["seuil_campagne"] for b in range(N)]
chaines = [[YS[b][0], ZS[b][0]] for b in range(N)]
def seuillage_bloc(b):
    return np.argwhere(np.clip(XH[b][0, 0], 0.0, 1.0) > seuils[idx_seuil[b]]).astype(np.float32)
pts_dec = [seuillage_bloc(b) for b in range(N)]
def ecrire_flux():
    with gzip.open(f"{LOCAL}/flux_test.bin", "wb") as f:
        f.write(save_compressed_file(binstr, list(zip(chaines, idx_seuil)), 1024, 4))
def lire_flux():
    with gzip.open(f"{LOCAL}/flux_test.bin", "rb") as f:
        load_compressed_file(f)
def reconstruire_et_ecrire():
    nuage = np.vstack(departition_octree(pts_dec, binstr, [0, 0, 0], [1024] * 3, 4))
    pc_io.write_df(f"{LOCAL}/decode_test.ply", pc_io.pa_to_df(nuage))
ETAPES_CPU = [
    # (nom, côté, fonction, nombre d'appels par passe)
    ("lecture_ply",               "encodeur", lambda i: pc_io.load_pc(args.original), 1),
    ("partition_octree",          "encodeur", lambda i: partition_octree(points, [0, 0, 0], [1024] * 3, 4), 1),
    ("densification_blocs",       "encodeur", lambda i: sparse_to_dense(blocs[i].astype(np.uint32), x_shape, "channels_first"), N),
    ("evaluation_nuage_encodeur", "encodeur", lambda i: select_best_per_opt_metric(binstr, [pts_dec], 4, ["d1_mse_inf"], points, 1024, False), 1),
    ("ecriture_flux",             "encodeur", lambda i: ecrire_flux(), 1),
    ("lecture_flux",              "decodeur", lambda i: lire_flux(), 1),
    ("seuillage_decodeur",        "decodeur", seuillage_bloc, N),
    ("reconstruction_ecriture_ply", "decodeur", lambda i: reconstruire_et_ecrire(), 1),
]
for nom, cote, fonction, n in ([] if args.couches_seulement else ETAPES_CPU):
    with Etape(nom, cote=cote) as e:
        passe = 0
        while True:
            for i in range(n):
                t0, c0 = time.time(), time.perf_counter()
                fonction(i)
                appels.append(dict(etape=nom, passe=passe, bloc=i, debut_unix=t0, duree_s=time.perf_counter() - c0))
            passe += 1
            if time.time() - e.ligne["debut_unix"] >= args.duree / 3:
                break
        e.ligne.update(passes=passe, appels=passe * n)
pause("pause_apres_etapes_cpu", args.pause)

# ---------- 5. Couches : description, poids, activations, profil GPU (trace TensorFlow) ----------
def feuilles(couche, partie):
    """Couches de convolution (Conv3D, Conv3DTranspose) contenues dans une transformée, dans l'ordre d'exécution."""
    if hasattr(couche, "kernel"):
        return [(partie, couche)]
    return [f for c in couche._layers for f in feuilles(c, partie)]
couches = [f for partie, T in (("analyse", A), ("hyper_analyse", HA), ("hyper_synthese", HS), ("synthese", S))
           for f in feuilles(T, partie)]
journal(len(couches), "couches de convolution")
def tenseurs_couche(prefixe):
    """Entrée et sortie (après activation) d'une couche, lues dans le graphe : les couches appelées à l'intérieur
    des couches des auteurs n'ont pas de .input/.output Keras utilisables."""
    ops = [o for o in sess.graph.get_operations() if o.name.startswith(prefixe + "/")]
    conv = [o for o in ops if o.type in ("Conv3D", "Conv3DBackpropInputV2")]
    assert len(conv) == 1, (prefixe, sorted({o.type for o in ops}))
    conv = conv[0]
    entree = conv.inputs[0] if conv.type == "Conv3D" else conv.inputs[2]
    for type_op in ("Relu", "BiasAdd"):
        o = [o for o in ops if o.type == type_op]
        if o:
            return entree, o[0].outputs[0]
    return entree, conv.outputs[0]
noms_couches = [c.kernel.op.name.rsplit("/", 1)[0] for _, c in couches]
T_ENTREES, T_SORTIES = zip(*[tenseurs_couche(n) for n in noms_couches])
blocs_profil = np.linspace(0, N - 1, min(args.blocs_profil, N)).astype(int)
sorties = sess.run(list(T_SORTIES), {x: X[blocs_profil[0]]})
entrees_c = sess.run(list(T_ENTREES), {x: X[blocs_profil[0]]})
lignes = []
for (partie, c), so, en in zip(couches, sorties, entrees_c):
    k = sess.run(c.kernel)
    transposee = type(c).__name__ == "Conv3DTranspose"
    # noyau : Conv3D (k,k,k,Cin,Cout) ; Conv3DTranspose (k,k,k,Cout,Cin)
    cin, cout = (k.shape[4], k.shape[3]) if transposee else (k.shape[3], k.shape[4])
    volume = np.prod(k.shape[:3])
    mac = int(np.prod(en.shape[2:]) * volume * cin * cout) if transposee else int(np.prod(so.shape[2:]) * volume * cin * cout)
    absmax_canal = np.abs(k).reshape(-1, k.shape[3] if transposee else k.shape[4]).max(axis=0)
    lignes.append(dict(partie=partie, couche=c.kernel.op.name.rsplit("/", 1)[0], type=type(c).__name__,
                       noyau=str(tuple(k.shape)), pas=str(c.strides), activation=getattr(c.activation, "__name__", ""),
                       biais=bool(c.use_bias), parametres=int(k.size + (c.bias.shape.num_elements() if c.use_bias else 0)),
                       forme_entree=str(en.shape), forme_sortie=str(so.shape), mac=mac,
                       poids_min=float(k.min()), poids_max=float(k.max()), poids_ecart_type=float(k.std()),
                       poids_absmax_canal_min=float(absmax_canal.min()), poids_absmax_canal_max=float(absmax_canal.max())))
desc = pd.DataFrame(lignes)
desc.to_csv(f"{args.sortie}/couches.csv", index=False)
journal("description des couches enregistrée")

# Statistiques d'activation (sortie de chaque couche) sur les blocs du profil : utiles pour calibrer un INT8
acts = []
for b in blocs_profil:
    for (partie, c), v in zip(couches, sess.run(list(T_SORTIES), {x: X[b]})):
        a = np.abs(v)
        acts.append(dict(bloc=int(b), couche=c.kernel.op.name.rsplit("/", 1)[0], min=float(v.min()), max=float(v.max()),
                         moyenne=float(v.mean()), ecart_type=float(v.std()), part_zeros=float((v == 0).mean()),
                         abs_p99=float(np.percentile(a, 99)), abs_p999=float(np.percentile(a, 99.9)), abs_max=float(a.max())))
pd.DataFrame(acts).to_csv(f"{args.sortie}/activations.csv", index=False)
journal("activations enregistrées")

# Trace TensorFlow (FULL_TRACE) : durée de chaque opération, sur le GPU et le CPU
options = tf.RunOptions(trace_level=tf.RunOptions.FULL_TRACE)
trace = []
with Etape("profil_couches"):
    for session, (nom, cote, sortie, entrees) in [(sess, p) for p in PARTIES[:10]]:   # graphe principal seulement
        for b in blocs_profil:
            meta = tf.RunMetadata()
            session.run(sortie, entrees(b), options=options, run_metadata=meta)
            for dev in meta.step_stats.dev_stats:
                for n in dev.node_stats:
                    trace.append(dict(etape=nom, bloc=int(b), appareil=dev.device, noeud=n.node_name,
                                      libelle=n.timeline_label, debut_us=n.all_start_micros, duree_us=n.all_end_rel_micros))
pd.DataFrame(trace).to_csv(f"{args.sortie}/trace_operations.csv.gz", index=False)
journal("appareils vus dans la trace :", sorted({t["appareil"] for t in trace}))

pause("repos_fin", 15)
sonde.terminate(); sonde.wait()
controle.update(duree_totale_s=time.time() - debut_script, champs_nvidia_smi=CHAMPS,
                compteur_energie_nvml=not np.isnan(energie_mJ()), args=vars(args),
                tf_cudnn_deterministic=os.environ.get("TF_CUDNN_DETERMINISTIC"))
json.dump(controle, open(f"{args.sortie}/controle.json", "w"), indent=1)
sauver()
journal("terminé en", round(time.time() - debut_script), "s")