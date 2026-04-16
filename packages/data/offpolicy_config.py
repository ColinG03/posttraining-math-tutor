"""
Off-policy data processing configuration and standardized paths.

All processed off-policy datasets (MathDial, SocraticMATH) are written to
packages/data/processed/ with canonical filenames. Training scripts should
reference these paths.
"""

from pathlib import Path

# Base path: packages/data/
_DATA_DIR = Path(__file__).resolve().parent

# Processed outputs live here (creates dir if missing)
PROCESSED_DIR = _DATA_DIR / "processed"

# Canonical output filenames
MATHDIAL_OFFPOLICY = PROCESSED_DIR / "mathdial_offpolicy.jsonl"
SOCRATICMATH_OFFPOLICY = PROCESSED_DIR / "socraticmath_offpolicy.jsonl"
UNIFIED_OFFPOLICY = PROCESSED_DIR / "unified_offpolicy.jsonl"

# SocraticMATH official source (GitHub, 6,846 math tutoring conversations)
SOCRATICMATH_JSONL_URL = (
    "https://raw.githubusercontent.com/ECNU-ICALK/SocraticMath/main/data/jsonl/SocratesMATH.jsonl"
)

# MathDial HuggingFace source
MATHDIAL_HF_DATASET = "eth-nlped/mathdial"


def ensure_processed_dir() -> Path:
    """Create processed directory if it doesn't exist. Returns PROCESSED_DIR."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    return PROCESSED_DIR
