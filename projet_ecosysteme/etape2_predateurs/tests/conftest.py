"""Rend les modules de l'étape (config, monde, cerveau…) importables depuis les tests."""
import os
import sys

ETAPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ETAPE not in sys.path:
    sys.path.insert(0, ETAPE)
