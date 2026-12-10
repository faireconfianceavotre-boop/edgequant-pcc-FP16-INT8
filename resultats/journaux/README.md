# Journaux complets de la synthèse seule (étape C)

Ces fichiers servent à recalculer la dispersion de la synthèse (`../tableaux/variabilite.csv`, figures 13 et 14).

| Fichier | Contenu |
|---|---|
| `resultats.jsonl` | Journal complet PyTorch : 345 lignes, une par (expérience, cas), dans l'ordre d'exécution. |
| `resultats_trt.jsonl` | Journal complet TensorRT : 42 lignes, même format, plus `backend`, `taille_moteur_Mo` et `statut`. |
| `synthese_essais.csv` | Les répétitions, une ligne par essai (32 lignes : 30 retenues et 2 écartées), extraites des deux journaux. |

## Les répétitions

- **Configurations :** 5 configurations principales, 3 répétitions chacune, sur 2 nuages (longdress et soldier, λ = 1e-4), en ordre alterné. Cela fait 30 essais retenus.
- **Expériences dans les journaux :** `rep1_…`, `rep2_…` et `rep3_…`.
- **Lancement :** `c_quantification/experiences.py repetitions`.

Chaque essai donne :
- le temps et l'énergie GPU par bloc (`temps_par_bloc_ms`, `energie_par_bloc_mJ`, compteur NVML) ;
- la puissance moyenne et la puissance au repos (`plancher_W`) ;
- la qualité (`delta_d1_psnr_dB`, `points_differents`).

## La répétition refaite

`rep3_fp16_bench_lot1` (FP16, cuDNN benchmark, lot 1, répétition 3) a été mesurée deux fois. La première mesure a chevauché le lancement, trop tôt, des dernières mesures (étape `dernieres`) : sur soldier, l'énergie était de 326,8 mJ par bloc au lieu d'environ 297. L'expérience a été refaite avec `experiences.py refaire rep3_fp16_bench_lot1`.

| Nuage | Essai écarté | Essai retenu (le remplace) |
|---|---|---|
| longdress | `resultats.jsonl` ligne 304 : 299,04 mJ par bloc | ligne 309 : 295,46 mJ par bloc |
| soldier | `resultats.jsonl` ligne 305 : 326,76 mJ par bloc | ligne 310 : 296,09 mJ par bloc |

- **Dans le CSV :** les deux essais écartés ont `retenu = False`, et leur colonne `remarque` donne la ligne qui les remplace.
- **Dans les journaux :** la règle d'analyse, appliquée dans `c_quantification/analyse.py` (`resultats()`), est la même : pour une même (expérience, cas), la dernière ligne compte.

## Vérification

La moyenne et l'écart-type des 30 essais retenus, regroupés par (configuration, nuage), redonnent `variabilite.csv`. L'écart est inférieur à 1e-12 sur l'énergie et sur le temps.

```python
import pandas as pd
e = pd.read_csv("synthese_essais.csv").query("retenu")
print(e.groupby(["configuration", "nuage"]).energie_par_bloc_mJ.agg(["count", "mean", "std"]))
```
