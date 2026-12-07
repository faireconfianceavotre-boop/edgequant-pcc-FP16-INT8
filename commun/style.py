"""Style commun des figures : mêmes couleurs et mêmes réglages matplotlib pour toutes les étapes."""
import os

import matplotlib as mpl

from commun.config import FIG

BLEU, ORANGE, VERT, JAUNE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRIS, ENCRE, GRIS_CLAIR = "#8a8983", "#52514e", "#d9d8d3"

mpl.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": ENCRE, "axes.labelcolor": ENCRE,
    "xtick.color": ENCRE, "ytick.color": ENCRE, "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white"})


def enregistrer(fig, nom):
    """Enregistre une figure en PNG (rapport) et en PDF (vectoriel), dans le dossier des figures sur Drive."""
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(f"{FIG}/{nom}.png", bbox_inches="tight")
    fig.savefig(f"{FIG}/{nom}.pdf", bbox_inches="tight")
