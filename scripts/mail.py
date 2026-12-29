"""Convenience launcher for the MSub Gmail real-time perceptual peripheral shell."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msub.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["shell", "mail", *sys.argv[1:]]))
