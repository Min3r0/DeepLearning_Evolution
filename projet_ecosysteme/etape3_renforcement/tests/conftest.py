"""Rend les modules de l'étape (config, monde, cerveau…) importables depuis les tests."""
import os
import sys

ETAPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ETAPE not in sys.path:
    sys.path.insert(0, ETAPE)

try:  # petits réseaux : un seul fil de calcul est plus rapide et rend les résultats reproductibles
    import torch
    torch.set_num_threads(1)
except ImportError:
    pass
