"""magscout: ab-initio + ML + NLP pipeline for discovering altermagnets."""
__version__ = "0.1.0"

from .structure import Crystal  # noqa: F401
from .altermagnet import classify, screen_crystal, MagneticConfig  # noqa: F401
