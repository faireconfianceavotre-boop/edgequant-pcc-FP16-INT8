# EdgeQuant-PCC — code

Sujet S4 : dans quelles conditions la quantification (FP16, INT8) réduit-elle réellement l'énergie et la latence d'un décodeur de nuages de points appris, sans dépasser un budget de dégradation 3D fixé à l'avance ?

Codec étudié : *Improved Deep Point Cloud Geometry Compression* (M. Quach, G. Valenzise, F. Dufaux, 2020), code officiel [mauriceqch/pcc_geo_cnn_v2](https://github.com/mauriceqch/pcc_geo_cnn_v2) (révision `b7a4ae2`), poids préentraînés officiels (Zenodo, doi 10.5281/zenodo.18507162). Aucun réentraînement.

Matériel : Google Colab, GPU NVIDIA T4, runtime.

Ce dossier contient le code du notebook Colab, rangé par étape. Le notebook complet, avec toutes ses sorties, est dans [`notebook/`](notebook/pcc_edgequant.ipynb) : c'est la trace de l'exécution qui a produit les résultats.

## Résultats principaux

**Où part l'énergie (étape B).** La synthèse (transformée de synthèse, 10 couches `Conv3DTranspose`) représente 91 % de l'énergie de calcul du décodeur. Dans l'encodeur, c'est la recherche du seuil par bloc (calcul CPU sans réseau) qui domine, avec 79 %. La quantification vise donc la synthèse. Voir [`resultats/figures/fig7_energie_pipeline.png`](resultats/figures/fig7_energie_pipeline.png).

**Synthèse seule, par bloc** (T4, 3 répétitions sur longdress et soldier, coefficient de variation < 4 %, qualité sur 6 cas de test) :

| Configuration | Énergie | Latence | Perte de D1 max |
|---|---|---|---|
| FP32, cuDNN déterministe (réglage des auteurs) | 3031 ± 3 mJ | 44,9 ms | 0 |
| FP32, cuDNN benchmark | 650 ± 3 mJ | 9,7 ms | 0 |
| FP16, PyTorch | 297 ± 2 mJ | 4,4 ms | −0,005 dB |
| FP16, PyTorch, lot 16, channels_last | 230 ± 6 mJ | 3,4 ms | −0,005 dB |
| FP16, TensorRT, lot 4 | 227 ± 1 mJ | 3,4 ms | −0,006 dB |

**Décodeur complet, du flux binaire au `.ply`** (démarrage des programmes compris ; longdress et soldier : 3 répétitions ; redandblack : estimé) :

| Décodeur | longdress | soldier | redandblack (estimé) |
|---|---|---|---|
| auteurs, tel quel | 2322 J, 70,6 s | 2605 J, 83,1 s | 2259 J, 67,8 s |
| auteurs + correctif d'une ligne | 781 J, 16,7 s | 919 J, 18,7 s | 751 J, 16,3 s |
| hybride, synthèse FP32 benchmark | 462 J (−41 %) | 488 J (−47 %) | 456 J (−39 %) |
| hybride, synthèse FP16 | 436 J (−44 %) | 453 J (−51 %) | 433 J (−42 %) |

Les pourcentages sont calculés par rapport au décodeur des auteurs corrigé. Tous les décodeurs donnent le même D1 PSNR, à ±0,003 dB près.

Redandblack est estimé par interpolation linéaire entre longdress (214 blocs) et soldier (268 blocs) selon le nombre de blocs (202), puisque le coût d'un décodeur est un coût fixe plus un coût par bloc. Une exécution de contrôle de chaque décodeur, faite sur une autre machine T4 (2 threads CPU au lieu de 8), s'écarte de l'estimation de −3 à +9 % ([`resultats/tableaux/decodeur_complet_estimation.csv`](resultats/tableaux/decodeur_complet_estimation.csv)).

**Défaut dans le code d'origine.** `decompress_blocks()` (`src/model_types.py`, ligne 229) crée un `tf.no_op()` à chaque bloc. Le graphe TensorFlow gagne une opération par bloc : +214 opérations pour 214 blocs, environ 285 ms par bloc au lieu d'environ 50. `compress_blocks()` crée ce nœud une seule fois (lignes 191 et 197). Le correctif ne change rien au nuage décodé et réduit l'énergie de 65 %. Nous le traitons comme une correction de la référence, pas comme une contribution. Preuve : [`d_decodeur_complet/preuve_no_op.py`](d_decodeur_complet/preuve_no_op.py).

**INT8 : échec de support matériel, étude en simulation.**
- TensorRT 11.4, 11.5 et 10.16 n'ont pas de noyau INT8 pour les convolutions 3D sur T4. Ils utilisent pourtant bien l'INT8 pour une convolution 2D.
- INT8 sur tout le réseau : hors budget (−0,19 à −0,55 dB).
- INT8 sélectif, couches choisies sur la validation, format signé (celui de TensorRT) : 6 couches en INT8 (`s1`, `s2`, `s3`, `s4`, `s5`, `s7`), le reste en FP16. Résultat : −0,082 dB sur le test, dans le budget. Le moteur TensorRT donne −0,083 dB, donc la simulation est fidèle. Coût de calcul théorique : 12,6 % du FP32.
- Format non signé : 9 couches retenues sur la validation, mais −0,228 dB sur le test, hors budget.

## Règles de méthode (sujet S4)

- **Budget fixé avant les mesures.** Une configuration est acceptée si la perte de D1 PSNR est d'au plus 0,1 dB sur chacun des 6 cas de test, par rapport au décodeur FP32 des auteurs (`BUDGET_DB` dans [`commun/config.py`](commun/config.py)).
- **Trois jeux de données séparés.**
  - Calibration INT8 : loot.
  - Validation (choix des couches INT8) : redandblack, λ = 1e-4.
  - Test : longdress aux 5 λ, et soldier à λ = 1e-4.

  Aucun choix n'est fait sur le test. Une première sélection INT8 (« v1 ») avait été faite sur le test. Elle est conservée pour la traçabilité, mais elle est écartée des conclusions.
- **Valeurs absolues et variabilité.** Les résultats sont donnés en valeurs absolues, avec 3 répétitions en ordre alterné. D'une machine Colab à l'autre, les mesures varient de 5 à 15 %. Les comparaisons sont donc faites dans une même session.
- **Échecs rapportés.** Les échecs (INT8 non supporté, configurations hors budget) sont rapportés comme des résultats.
- **INT8 simulé.** En PyTorch, l'INT8 est une simulation : les valeurs sont arrondies sur 256 niveaux, mais le calcul reste en FP32. Il mesure l'effet sur la qualité, pas le gain d'énergie.
- **Énergie.**
  - GPU : mesurée par le compteur d'énergie NVML, avec au moins 30 s par mesure, puis le plancher mesuré pendant une pause.
  - CPU : seulement estimée (temps CPU × 2,9 W par thread), car Colab ne la mesure pas.

## Organisation

```
code/
├── README.md
├── notebook/pcc_edgequant.ipynb      notebook Colab complet, avec ses sorties (trace d'exécution)
├── installation/installer_colab.sh   environnement des auteurs (Python 3.6, TF 1.15, CUDA 10) + PyTorch/TensorRT
├── commun/
│   ├── config.py                     chemins, modèle, nuages, jeux calibration/validation/test, budget
│   ├── outils.py                     lancement en arrière-plan, suivi des journaux, description de la machine
│   └── style.py                      couleurs et réglages communs des figures
├── a_reproduction/                   ÉTAPE A : reproduire le codec et le mesurer
│   ├── telecharger_donnees.py        checkpoints (Zenodo) et nuages (JPEG Pleno)
│   ├── codec.py                      exécution et mesure des scripts des auteurs (compression, décompression)
│   ├── evaluer.py                  ◆ métrique officielle D1 (utils/pc_metric.py), débit, taille
│   ├── campagne.py                   compression → décompression → évaluation sur 8 (ou 20) cas
│   ├── lister_checkpoint.py        ◆ variables du checkpoint
│   ├── controles.py                  checkpoint, flux identiques à ceux des auteurs, répétabilité du décodage
│   ├── rendus.py                     rendus des nuages et cartes d'erreur
│   └── figures.py                    tableau récapitulatif, figures 1 à 6
├── b_energie_parties/                ÉTAPE B : énergie de chaque partie du codec
│   ├── phases_campagne.py            première répartition à partir des mesures de l'étape A
│   ├── mesure_parties.py           ◆ chaque partie mesurée seule (NVML), étapes CPU, profil couche par couche
│   ├── lancer_mesures.py             essai court + contrôles, puis campagne sur 8 cas
│   ├── analyse.py                    tables par appel, par nuage, par couche (plancher séparé)
│   └── figures.py                    figures 7, 8, 9
├── c_quantification/                 ÉTAPE C : quantification de la synthèse
│   ├── exporter.py                 ◆ ŷ (entrée de la synthèse), seuils, poids, données de calibration
│   ├── exporter_donnees.py           export des jeux calibration / validation / test
│   ├── edgequant.py                  synthèse portée en PyTorch, précision par couche, banc de mesure
│   ├── edgequant_trt.py              même synthèse via ONNX (Q/DQ) et TensorRT
│   ├── experiences.py                toutes les campagnes (phases 1 à 5, sélection v2, répétitions)
│   ├── pilote.py                     sélection INT8 sur la validation, mesure unique sur le test
│   ├── analyse.py                    tableau de synthèse, choix INT8, variabilité
│   ├── figures.py                    figures 10, 11, 13, 14
│   └── tests_tensorrt/               l'INT8 3D est-il supporté ? (Conv3d, ConvTranspose3d, Conv2d, TensorRT 10, export Q/DQ)
├── d_decodeur_complet/               ÉTAPE D : décodeur complet, du flux au .ply
│   ├── corriger_depot.py             correctif tf.no_op() sur une copie du dépôt
│   ├── preuve_no_op.py             ◆ preuve du défaut (opérations ajoutées au graphe, temps par bloc)
│   ├── decodeur_etape1.py          ◆ flux → décodage entropique, hyper-synthèse → ŷ (TensorFlow FP32)
│   ├── decodeur_etape2.py            ŷ → synthèse (FP32/FP16) → seuillage → .ply (PyTorch)
│   ├── mesurer_decodeurs.py          5 décodeurs × 3 exécutions, énergie NVML, D1 du .ply écrit
│   ├── figure12.py                   résumé, estimation de redandblack et figure 12
│   ├── figure15_qualite.py           D1 PSNR des 5 décodeurs pour chaque nuage (comme la figure 3 de l'article)
│   └── figure16_soldier.py           soldier après chacun des 5 décodeurs : rendus et erreur D1 (comme la figure 4 de l'article)
└── resultats/
    ├── tableaux/                     principaux tableaux de résultats (CSV, JSON)
    ├── journaux/                     journaux complets de la synthèse (resultats.jsonl, resultats_trt.jsonl)
    │                                 et un CSV avec une ligne par essai de répétition (voir son README)
    └── figures/                      figures 1 à 16 et deux rendus
```

◆ = programme exécuté dans l'environnement des auteurs (Python 3.6, TensorFlow 1.15). Il importe leur code depuis `/content/pcc_geo_cnn_v2/src`. Tous les autres fichiers tournent dans le Python de Colab.

Les programmes lancés par d'autres scripts sont des fichiers séparés : ils prennent leurs paramètres en ligne de commande. C'est le cas de `mesure_parties.py`, `exporter.py`, `edgequant*.py`, `pilote.py` et `decodeur_etape*.py`. Ils sont repris tels quels du notebook, avec seulement des chemins rendus relatifs à ce dossier.

### Correspondance avec le notebook

| Notebook | Fichiers |
|---|---|
| 0–2 Runtime, installation, données | `installation/installer_colab.sh`, `a_reproduction/telecharger_donnees.py` |
| 3–6 Compression, décompression, évaluation, campagne | `a_reproduction/codec.py`, `evaluer.py`, `campagne.py` |
| 7, 7 bis Visualisation | `a_reproduction/rendus.py` |
| 8 Tableau et figures 1–6 | `a_reproduction/figures.py` |
| 9 Contrôles | `a_reproduction/controles.py`, `lister_checkpoint.py` |
| 10.1 Phases de la campagne | `b_energie_parties/phases_campagne.py` |
| 10.2 Mesure de chaque partie | `b_energie_parties/mesure_parties.py`, `lancer_mesures.py` |
| 10.3–10.4 Résultats, figures 7–9 | `b_energie_parties/analyse.py`, `figures.py` |
| 11.1 Export | `c_quantification/exporter.py`, `exporter_donnees.py` |
| 11.2–11.4 Banc PyTorch, vérification, phases 1–4 | `c_quantification/edgequant.py`, `experiences.py` |
| 11.5 TensorRT | `c_quantification/edgequant_trt.py`, `tests_tensorrt/` |
| 11.6, 11.11 Tableau de synthèse, figures 10, 11, 13, 14 | `c_quantification/analyse.py`, `figures.py` |
| 11.8, 11.12, 11.13 Décodeur complet, figure 12 | `d_decodeur_complet/` |
| 11.9 Sélection sur la validation, preuve du défaut | `c_quantification/pilote.py`, `d_decodeur_complet/preuve_no_op.py` |
| 11.10 Répétitions | `c_quantification/experiences.py repetitions` ; journaux complets dans `resultats/journaux/` |
| 11.14 soldier décodé par chaque décodeur, figure 16 | `d_decodeur_complet/figure16_soldier.py` |
| Figure 15 (qualité des 5 décodeurs, à partir des mesures déjà faites) | `d_decodeur_complet/figure15_qualite.py` |

Les dernières cellules de 11.14 (`qualite_debits.py`) décodent les flux publiés par les auteurs aux 5 débits. Ces flux ont été encodés sur un autre GPU, et certains ne se décodent pas correctement sur le T4. Ces résultats ne sont donc pas utilisés : la figure 15 n'utilise que nos propres flux (voir `figure15_qualite.py`).

## Exécution (Colab, GPU T4, mémoire RAM élevée)

Monter Google Drive dans `/content/drive`, puis copier ce dossier dans `/content/code`. Les résultats sont écrits dans `MyDrive/pcc_edgequant/` (modifiable dans `commun/config.py`).

```bash
cd /content/code
bash installation/installer_colab.sh                     # ~8 min
python3 a_reproduction/telecharger_donnees.py
python3 a_reproduction/campagne.py                       # 8 cas, ~11 min chacun
python3 a_reproduction/controles.py
python3 a_reproduction/rendus.py
python3 a_reproduction/figures.py

python3 b_energie_parties/phases_campagne.py
python3 b_energie_parties/lancer_mesures.py essai
python3 b_energie_parties/lancer_mesures.py campagne     # arrière-plan, ~2 h
python3 b_energie_parties/figures.py                     # une fois la campagne finie

python3 c_quantification/exporter_donnees.py
python3 c_quantification/experiences.py verification
python3 c_quantification/experiences.py phases_1_3       # arrière-plan ; suivre avec « experiences.py suivre »
python3 c_quantification/tests_tensorrt/essais_trt.py
python3 c_quantification/tests_tensorrt/test_int8_conv3d.py
python3 c_quantification/tests_tensorrt/test_int8_conv2d.py
python3 c_quantification/experiences.py phase_5
python3 c_quantification/experiences.py selection        # sélection INT8 sur la validation
python3 c_quantification/experiences.py repetitions
python3 c_quantification/experiences.py dernieres
python3 c_quantification/analyse.py
python3 c_quantification/figures.py

python3 d_decodeur_complet/corriger_depot.py
/content/pcc_env/bin/python d_decodeur_complet/preuve_no_op.py \
    /content/drive/MyDrive/pcc_edgequant/results/cas/longdress_vox10_1300/1.00e-04/longdress_vox10_1300_d1.ply.bin \
    /content/pcc/data/models/c4-ws/1.00e-04
python3 d_decodeur_complet/mesurer_decodeurs.py longdress_vox10_1300 1.00e-04
python3 d_decodeur_complet/mesurer_decodeurs.py soldier_vox10_0690 1.00e-04
python3 d_decodeur_complet/mesurer_decodeurs.py redandblack_vox10_1550 1.00e-04 1 \
    /content/drive/MyDrive/pcc_edgequant/results/edgequant/decodeur_complet_redandblack_2threads.csv   # contrôle de l'estimation
python3 d_decodeur_complet/figure12.py
python3 d_decodeur_complet/figure15_qualite.py
python3 d_decodeur_complet/figure16_soldier.py
```

Les mesures longues tournent dans un processus détaché, qui continue si le notebook se déconnecte, et écrivent leurs résultats sur Drive au fil de l'eau. On attend la fin d'une campagne avant de lancer la suivante, pour ne jamais mesurer deux expériences à la fois.

Seuls les scripts `analyse.py` et `figures*.py` refont les tableaux et les figures sans rien mesurer. Ils marchent aussi hors de Colab, sur une copie du dossier Drive :

```bash
PCC_DRIVE=/chemin/vers/pcc_edgequant python3 c_quantification/figures.py
```

## Limites

- Un seul GPU (T4). Le support de l'INT8 3D sur un GPU plus récent (L4) n'a pas été testé a cause du manque d'acces.
- Énergie GPU mesurée, énergie CPU seulement estimée.
- Calibration sur un seul nuage, validation sur un seul nuage.
- INT8 simulé. Le gain d'énergie de l'INT8 n'a pas pu être mesuré sur T4.
- De bout en bout, le démarrage des programmes domine : le gain du FP16 serait plus visible pour un décodeur qui reste chargé et décode plusieurs nuages.
- L'encodeur n'a pas été optimisé : sa recherche du seuil, sur CPU, coûte 79 % de son énergie de calcul.
