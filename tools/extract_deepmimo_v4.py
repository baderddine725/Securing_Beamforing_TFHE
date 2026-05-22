from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from securebf.core.config import load_config
from securebf.channels.deepmimo import extract_real_deepmimo_v4_channels


def main() -> None:
    cfg = load_config("deepmimo_tree")
    h, meta = extract_real_deepmimo_v4_channels(cfg)
    print("[SUCCESS] DeepMIMO v4 extraction completed")
    print("H shape:", h.shape)
    print("Metadata:", meta)


if __name__ == "__main__":
    main()
