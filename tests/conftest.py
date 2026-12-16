import sys
from pathlib import Path

import pytest
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))  # lets tests import scripts/text_scores.py


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
