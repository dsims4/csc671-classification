"""Record run settings and artifacts for reproducibility."""

from pathlib import Path


ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
RESULTS_DIR = ARTIFACTS_DIR / "results"

# Random seed, split settings, and model hyperparameters
# Dataset provenance, normalization statistics, and run outputs
