"""Étape C.4 — Campagne d'expériences de quantification (notebook, sections 11.3, 11.4, 11.5, 11.9, 11.10).

Chaque expérience est un fichier JSON (results/edgequant/configs/<nom>.json) qui décrit :
la précision globale (fp32, fp16, int8) puis les exceptions couche par couche (quantification sélective),
le mode des activations INT8 (statique / dynamique), la calibration (quantile 99,99 % / max), le format INT8
(non signé / signé), les algorithmes cuDNN (déterministe / benchmark), le lot (blocs par appel), le format mémoire
(ncdhw / channels_last) et les cas. edgequant.py (PyTorch) ou edgequant_trt.py (TensorRT) l'exécute et ajoute une ligne
par cas à results/edgequant/resultats*.jsonl. Les actions ci-dessous sont dans l'ordre où elles ont été faites ;
chacune lance un processus détaché : attendre la fin (action « suivre ») avant la suivante, pour ne jamais mesurer
l'énergie de deux expériences à la fois.

    verification   portage PyTorch FP32 = TensorFlow FP32 (écart x̂ ~1e-6, même nuage, même D1)
    phases_1_3     1) réglages FP32 (cuDNN, lot, channels_last) ; 2) précision globale FP16 / INT8 simulé ;
                   3) chaque couche seule en FP16 (qualité + énergie) ou en INT8 simulé (qualité)
    phase_4_v1     INT8 sélectif cumulé, ordre mesuré sur le TEST — procédure v1, ÉCARTÉE ensuite (voir « selection »)
    phase_5        backend TensorRT (FP32, FP16, « INT8 ») et FP16 PyTorch lot 16 channels_last
    selection      v2 : choix des couches INT8 sur la VALIDATION, une seule mesure sur le TEST (pilote.py)
    repetitions    variabilité : configurations principales × 3 répétitions, ordre alterné, longdress + soldier
    dernieres      INT8 global recalculé (calibration loot seule) ; choix « signé » v2 compilé par TensorRT
    suivre         dernières lignes du journal

    python3 c_quantification/experiences.py ACTION
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from commun.config import (BUDGET_DB, CALIBRATION, CAS_ENERGIE, CAS_TEST, CAS_VALIDATION, CONFIGS, DATA, EQ, EQ_DRIVE)
from commun.outils import lancer_detache, suivre

ICI = os.path.dirname(os.path.abspath(__file__))
JOURNAL = f"{EQ_DRIVE}/journal.log"         # phases 1 à 5
JOURNAL_V2 = f"{EQ_DRIVE}/journal_v2.log"   # sélection v2, répétitions, dernières mesures


def cas_config(pc, lam, energie):
    """Description d'un cas : entrées exportées (ŷ, seuils), poids, nuage original, calibration (autre nuage)."""
    return dict(nom=f"{pc}_{lam}", entree=f"{EQ}/donnees/test_{pc}_{lam}.npz", poids=f"{EQ}/donnees/poids_{lam}.npz",
                original=f"{DATA}/original/{pc}.ply", energie=energie,
                calibration=[f"{EQ}/donnees/calib_{c}_{lam}.npz" for c in CALIBRATION])


def experience(nom, cas=None, energie_sur=None, **reglages):
    """Écrit le fichier de configuration d'une expérience et renvoie son chemin.
    Par défaut : qualité sur les 6 cas de test, énergie sur longdress λ = 1e-4 (≥ 30 s de mesure, 8 s de pause)."""
    os.makedirs(CONFIGS, exist_ok=True)
    cas = cas or CAS_TEST
    energie_sur = CAS_ENERGIE if energie_sur is None else energie_sur
    cfg = {"nom": nom, "duree": 30, "pause": 8, **reglages,
           "cas": [cas_config(pc, lam, (pc, lam) in energie_sur) for pc, lam in cas]}
    chemin = f"{CONFIGS}/{nom}.json"
    json.dump(cfg, open(chemin, "w"), indent=1)
    return chemin


def commande(chemin, trt=False):
    """Ligne de commande qui exécute une configuration avec PyTorch (edgequant.py) ou TensorRT (edgequant_trt.py)."""
    if trt:
        return f"cd {shlex.quote(ICI)} && python3 edgequant_trt.py --config {shlex.quote(chemin)} --sortie {shlex.quote(EQ_DRIVE)}"
    return f"python3 {shlex.quote(ICI + '/edgequant.py')} --config {shlex.quote(chemin)} --sortie {shlex.quote(EQ_DRIVE)}"


def lancer(commandes, journal=JOURNAL):
    p = lancer_detache(commandes, journal)       # même environnement que lors des mesures (ENV_TF)
    print(len(commandes), "expériences lancées, pid", p.pid, "| journal :", journal)
    return p


# ------------------------------------------------------------------------------------------------------------------
def verification():
    """FP32, cuDNN déterministe, un bloc par appel, sur longdress λ = 1e-4 (mesure d'énergie courte)."""
    verif = experience("verification_fp32", cas=[("longdress_vox10_1300", "1.00e-04")], precision="fp32",
                       cudnn="deterministe", lot=1, duree=5, pause=2)
    r = subprocess.run(f"python3 {ICI}/edgequant.py --config {verif} --sortie {EQ}/verification", shell=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
    print(r.stdout[-3000:])


def phases_1_3():
    phases = {
        "1_reglages_fp32": [
            experience("fp32_det_lot1", precision="fp32", cudnn="deterministe", lot=1),
            experience("fp32_bench_lot1", precision="fp32", cudnn="benchmark", lot=1),
            experience("fp32_bench_lot4", precision="fp32", cudnn="benchmark", lot=4),
            experience("fp32_bench_lot16", precision="fp32", cudnn="benchmark", lot=16),
            experience("fp32_bench_lot4_cl", precision="fp32", cudnn="benchmark", lot=4, memoire="channels_last"),
        ],
        "2_precision_globale": [
            experience("fp16_det_lot1", precision="fp16", cudnn="deterministe", lot=1),
            experience("fp16_bench_lot1", precision="fp16", cudnn="benchmark", lot=1),
            experience("fp16_bench_lot4", precision="fp16", cudnn="benchmark", lot=4),
            experience("fp16_bench_lot4_cl", precision="fp16", cudnn="benchmark", lot=4, memoire="channels_last"),
            # INT8 simulé : calcul en FP32, donc pas de mesure d'énergie (elle ne voudrait rien dire)
            experience("int8sim_statique_quantile", precision="int8", int8_activations="statique", calibration="quantile", energie_sur=[]),
            experience("int8sim_statique_max", precision="int8", int8_activations="statique", calibration="max", energie_sur=[]),
            experience("int8sim_dynamique", precision="int8", int8_activations="dynamique", energie_sur=[]),
        ],
        "3_selective": [experience(f"fp16_seule_s{i}", precision="fp32", couches={f"s{i}": "fp16"}, cudnn="benchmark", lot=4)
                        for i in range(10)]
                     + [experience(f"int8sim_seule_s{i}", precision="fp32", couches={f"s{i}": "int8"}, int8_activations="statique",
                                   calibration="quantile", energie_sur=[]) for i in range(10)],
    }
    print({k: len(v) for k, v in phases.items()}, "expériences ;", len(CAS_TEST), "cas de test chacune")
    return lancer([commande(c) for phase in phases.values() for c in phase])


def _ordre_int8_v1():
    from c_quantification.analyse import ordre_int8_v1, synthese_resultats
    return ordre_int8_v1(synthese_resultats()[1])


def phase_4_v1():
    """INT8 ajouté couche par couche dans l'ordre de sensibilité (phase 3), le reste en FP16. Qualité seulement.
    ATTENTION : l'ordre vient du TEST ; cette procédure viole la règle du sujet et a été remplacée par « selection »."""
    ordre = _ordre_int8_v1()
    print("ordre (de la moins à la plus sensible, mesuré sur le test) :", ordre)
    return lancer([commande(experience(f"mixte_fp16_int8_{k}couches", precision="fp16", couches={c: "int8" for c in ordre[:k]},
                                       int8_activations="statique", calibration="quantile", cudnn="benchmark", lot=4, energie_sur=[]))
                   for k in range(1, 7)])


def phase_5():
    """TensorRT (énergie sur longdress λ = 1e-4, qualité sur les 6 cas) et un dernier réglage PyTorch FP16."""
    mixte_5 = {c: "int8" for c in _ordre_int8_v1()[:5]}           # les 5 couches INT8 de la phase 4 (v1)
    trt = [
        experience("trt_fp32_lot4", precision="fp32", lot=4),
        experience("trt_fp16_lot4", precision="fp16", lot=4),
        experience("trt_fp16_lot16", precision="fp16", lot=16),
        experience("trt_int8_toutes_lot4", precision="int8", lot=4, int8_poids="canal"),
        experience("trt_mixte_fp16_int8_5couches_lot4", precision="fp16", couches=mixte_5, lot=4, int8_poids="canal"),
    ]
    pt = [experience("fp16_bench_lot16_cl", precision="fp16", cudnn="benchmark", lot=16, memoire="channels_last")]
    return lancer([commande(c, trt=True) for c in trt] + [commande(c) for c in pt])


def selection():
    """v2 : sélection des couches INT8 sur la validation (redandblack), puis une mesure sur le test (pilote.py)."""
    gabarit = dict(validation=[cas_config(pc, lam, False) for pc, lam in CAS_VALIDATION],
                   test=[cas_config(pc, lam, (pc, lam) in CAS_ENERGIE) for pc, lam in CAS_TEST])
    os.makedirs(CONFIGS, exist_ok=True)
    json.dump(gabarit, open(f"{CONFIGS}/gabarit_v2.json", "w"), indent=1)
    return lancer([f"python3 {ICI}/pilote.py {EQ_DRIVE} {CONFIGS} {BUDGET_DB} {CONFIGS}/gabarit_v2.json"], JOURNAL_V2)


def repetitions():
    """Variabilité (le sujet demande valeurs absolues ET variabilité) : 3 répétitions en ordre alterné, deux nuages."""
    cas_rep = [("longdress_vox10_1300", "1.00e-04"), ("soldier_vox10_0690", "1.00e-04")]
    principales = {
        "fp32_det_lot1": dict(precision="fp32", cudnn="deterministe", lot=1),
        "fp32_bench_lot1": dict(precision="fp32", cudnn="benchmark", lot=1),
        "fp16_bench_lot1": dict(precision="fp16", cudnn="benchmark", lot=1),
        "fp16_bench_lot16_cl": dict(precision="fp16", cudnn="benchmark", lot=16, memoire="channels_last"),
    }
    commandes = []
    for rep in range(1, 4):
        noms = list(principales) if rep % 2 else list(principales)[::-1]
        for nom in noms:
            commandes.append(commande(experience(f"rep{rep}_{nom}", cas=cas_rep, energie_sur=cas_rep, repetition=rep, **principales[nom])))
        commandes.append(commande(experience(f"rep{rep}_trt_fp16_lot4", cas=cas_rep, energie_sur=cas_rep, repetition=rep,
                                             precision="fp16", lot=4), trt=True))
    return lancer(commandes, JOURNAL_V2)


def dernieres():
    """INT8 sur tout le réseau (calibration sur loot seul), et le choix « signé » v2 compilé par TensorRT
    (vérifie que la simulation correspond au vrai moteur). Qualité sur le test."""
    commandes = []
    for fmt in ("non_signe", "signe"):
        for mode, calib in (("statique", "quantile"), ("statique", "max"), ("dynamique", "quantile")):
            commandes.append(commande(experience(f"v2_int8_global_{fmt}_{mode}_{calib}", precision="int8", int8_format=fmt,
                                                 int8_activations=mode, calibration=calib, cudnn="benchmark", lot=4, energie_sur=[])))
    choix = json.load(open(f"{EQ_DRIVE}/choix_int8_validation.json"))
    choix_signe = {c: "int8" for c in choix["signe"]["couches_retenues"]}
    commandes.append(commande(experience("v2_trt_signe_choix_final", precision="fp16", couches=choix_signe, lot=4,
                                         int8_poids="canal", energie_sur=CAS_ENERGIE), trt=True))
    return lancer(commandes, JOURNAL_V2)


def refaire(nom, journal=JOURNAL_V2):
    """Refait une expérience déjà mesurée (sa nouvelle ligne remplace l'ancienne dans la synthèse).
    Utilisé une fois : rep3_fp16_bench_lot1 avait chevauché le lancement trop tôt des dernières mesures."""
    chemin = f"{CONFIGS}/{nom}.json"
    cfg = json.load(open(chemin))
    cfg["refaire"] = True
    json.dump(cfg, open(chemin, "w"), indent=1)
    return lancer([commande(chemin)], journal)


ACTIONS = dict(verification=verification, phases_1_3=phases_1_3, phase_4_v1=phase_4_v1, phase_5=phase_5,
               selection=selection, repetitions=repetitions, dernieres=dernieres)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=list(ACTIONS) + ["suivre", "refaire"])
    p.add_argument("nom", nargs="?", help="pour « refaire » : nom de l'expérience")
    a = p.parse_args()
    if a.action == "suivre":
        for j in (JOURNAL, JOURNAL_V2):
            if os.path.exists(j):
                print("==", j); suivre(j, n=20)
    elif a.action == "refaire":
        refaire(a.nom)
    else:
        ACTIONS[a.action]()
