"""Common paths used by all scripts (relative to the repository root)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
BUILD_DIR = ROOT / "build"
BUILD_DIR.mkdir(exist_ok=True)

MINI_RESNET = str(MODELS_DIR / "mini_resnet.onnx")
MINI_RESNET_FOLDED = str(MODELS_DIR / "mini_resnet_folded.onnx")
MINI_RESNET_ELIMINATED = str(MODELS_DIR / "mini_resnet_eliminated.onnx")
MINI_RESNET_WEIGHTS = str(MODELS_DIR / "mini_resnet_weights.pt")

G2_AFTER_FOLDING = str(BUILD_DIR / "g2_after_folding.pkl")
G2_REGIONS = str(BUILD_DIR / "g2_regions.pkl")
G2_REGION_MATRICES = str(BUILD_DIR / "g2_T_S_b_O_P_c.pkl")
