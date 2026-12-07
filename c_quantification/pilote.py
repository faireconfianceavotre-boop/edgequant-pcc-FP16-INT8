# Étape C — Choix des couches INT8 sur la VALIDATION, puis une seule mesure sur le TEST (notebook, section 11.9).
# S'exécute dans le Python de Colab ; lancé en arrière-plan par experiences.py (action « selection »), car chaque étape a
# besoin du résultat de la précédente.
#
# Pour chaque format INT8 (non signé, et signé comme TensorRT) :
#   1. sensibilité : chaque couche seule en INT8, le reste en FP16, sur la validation (redandblack) ;
#   2. ajout des couches de la moins à la plus sensible, tant que la perte sur la validation reste dans le budget ;
#   3. le choix retenu est mesuré une seule fois sur les 6 cas de test (avec l'énergie sur longdress λ = 1e-4).
#
#   python3 pilote.py DOSSIER_RESULTATS DOSSIER_CONFIGS BUDGET_DB GABARIT.json
import json, os, subprocess, sys

EDGEQUANT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "edgequant.py")
EQ_DRIVE, CONFIGS, BUDGET = sys.argv[1], sys.argv[2], float(sys.argv[3])
modele_cfg = json.load(open(sys.argv[4]))                 # gabarit : cas de validation et de test déjà décrits


def lancer(cfg):
    """Écrit la configuration, lance edgequant.py, renvoie la pire perte de D1 de cette expérience."""
    chemin = f"{CONFIGS}/{cfg['nom']}.json"
    json.dump(cfg, open(chemin, "w"), indent=1)
    subprocess.run(["python3", EDGEQUANT, "--config", chemin, "--sortie", EQ_DRIVE], check=True)
    lignes = [json.loads(l) for l in open(f"{EQ_DRIVE}/resultats.jsonl")]
    return min(r["delta_d1_psnr_dB"] for r in lignes if r["experience"] == cfg["nom"])


base = dict(precision="fp16", cudnn="benchmark", lot=4, int8_activations="statique", calibration="quantile", duree=30, pause=8)
choix = {}
for fmt in ("non_signe", "signe"):
    # 1. Sensibilité de chaque couche seule (validation)
    pertes = {}
    for i in range(10):
        pertes[f"s{i}"] = lancer({**base, "nom": f"v2_{fmt}_seule_s{i}", "int8_format": fmt, "couches": {f"s{i}": "int8"},
                                  "cas": modele_cfg["validation"]})
    ordre = sorted(pertes, key=lambda c: -pertes[c])
    # 2. Ajout glouton tant que la validation reste dans le budget
    retenues = []
    for k in range(1, 11):
        perte = lancer({**base, "nom": f"v2_{fmt}_cumul_{k}", "int8_format": fmt, "couches": {c: "int8" for c in ordre[:k]},
                        "cas": modele_cfg["validation"]})
        if perte < -BUDGET:
            break
        retenues = ordre[:k]
    choix[fmt] = dict(sensibilite_validation=pertes, ordre=ordre, couches_retenues=retenues)
    json.dump(choix, open(f"{EQ_DRIVE}/choix_int8_validation.json", "w"), indent=1)
    # 3. Mesure finale, une seule fois, sur le test
    lancer({**base, "nom": f"v2_{fmt}_choix_final", "int8_format": fmt, "couches": {c: "int8" for c in retenues},
            "cas": modele_cfg["test"]})
print("choix :", json.dumps({f: c["couches_retenues"] for f, c in choix.items()}))
