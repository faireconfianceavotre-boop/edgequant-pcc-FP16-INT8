# Étape C — Contrôle de l'export INT8 vers TensorRT (notebook, section 11.8, cellule « contrôle de l'export »).
# TensorRT calcule-t-il la même chose que la quantification écrite en PyTorch ?
# Même modèle (INT8 signé sur toutes les couches, calibré sur loot), même entrée (16 blocs de longdress λ = 1e-4).
# Si l'axe des échelles par canal était mal interprété, l'écart serait grand pour « canal » et petit pour « tenseur ».
# Résultat : écart moyen 4e-5 dans les deux cas (export correct).
#
#   python3 controle_qdq.py [DOSSIER_DONNEES]      (après exporter_donnees.py)
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import edgequant as eq, edgequant_trt as et

D = sys.argv[1] if len(sys.argv) > 1 else "/content/pcc/edgequant/donnees"
d = np.load(f"{D}/test_longdress_vox10_1300_1.00e-04.npz")
y = torch.from_numpy(d["y_hat"][:16]).cuda().contiguous()
for poids in ("canal", "tenseur"):
    modele = eq.Synthese(np.load(f"{D}/poids_1.00e-04.npz")).cuda().eval()
    eq.configurer(modele, {"precision": "int8", "int8_format": "signe"},
                  torch.from_numpy(np.load(f"{D}/calib_loot_vox10_1200_1.00e-04.npz")["y_hat"]))
    qdq = et.SyntheseQDQ(modele, poids == "canal").eval()
    with torch.no_grad():
        ref_pt = torch.cat([qdq(y[i:i + 4]) for i in range(0, 16, 4)])          # PyTorch, même arithmétique que l'export
        torch.onnx.export(qdq, torch.zeros((4, 64, 8, 8, 8), device="cuda"), f"/tmp/ctl_{poids}.onnx", opset_version=19,
                          input_names=["y_hat"], output_names=["x_hat"], dynamo=False)
    info = {}
    moteur = et.MoteurTRT(f"/tmp/ctl_{poids}.onnx", 4, info)
    with torch.no_grad():
        sortie_trt = torch.cat([moteur(y[i:i + 4]).clone() for i in range(0, 16, 4)])
    torch.cuda.synchronize()
    ecart = (sortie_trt - ref_pt).abs()
    noyaux = sorted({c.get("tactique", "")[:40] for c in json.loads(info["couches_moteur"]) if "Deconv" in str(c.get("type"))})
    print(f"poids par {poids:8s} : écart TensorRT / PyTorch max {ecart.max().item():.2e}, moyen {ecart.mean().item():.2e} | "
          f"valeurs de sortie max {ref_pt.max().item():.3f} | noyaux : {noyaux}")
