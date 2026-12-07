"""Execute the frozen upstream implementation with observational alignment taps.

Use as a script, without importing SGLang into the reference environment.
"""

import importlib.util
import os
import sys
from pathlib import Path


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    root = Path(os.environ.get("VSR21_SOURCE", "/workspace/vsr-source"))
    sys.path.insert(0, str(root))
    module = load("vsr_reference", root / "scripts_wan21/infer_sr_ar.py")
    trace = load("vsr_trace", Path(__file__).with_name("trace.py"))
    trace.install(module)
    raise SystemExit(module.main())
