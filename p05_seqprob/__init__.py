"""P5 Sequence Probability (Numerito): read a case number over the phone, and know when to ask again.

What it is: language models, edit distance and hidden Markov models written
from scratch, then joined with the phone codec (P1), the features (P2), the
voice detector (P3) and the digit network (P4) into one phone agent.

Why it exists in a voice agent: one wrong digit is the wrong person's record.
"""
import os
from pathlib import Path

# The matrices here are tiny, so extra threads only slow them down. This must run before NumPy loads.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

PACKAGE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PACKAGE_DIR / "outputs"
DATA_DIR = PACKAGE_DIR.parent / "data"
CACHE_DIR = DATA_DIR / "p05_cache"      # derived files, never committed

PHONE_RATE_HZ = 8000
DEFAULT_SEED = 5
MAX_WORKERS = 4          # shared machine: at most 4 single-thread processes
