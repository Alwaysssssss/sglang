# SPDX-License-Identifier: Apache-2.0
"""Launch FaceSwap in the L40S image with the checked-out SGLang runtime."""

import sys
from pathlib import Path

# Keep the torch-only direct mode usable in the original lightweight image.
python_root = Path(__file__).resolve().parents[4] / "python"
sys.path[:0] = [str(python_root), str(python_root / "sglang/multimodal_gen")]

from runtime.faceswap.cli import serve_main

if __name__ == "__main__":
    serve_main()
