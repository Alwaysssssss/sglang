# SPDX-License-Identifier: Apache-2.0
import ast
from typing import Any

import numpy as np
import torch


def str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise ValueError("Boolean value expected.")


def load_extern_value(extern_input: Any) -> torch.Tensor | None:
    if isinstance(extern_input, str):
        if not extern_input:
            return None
        extern_input = ast.literal_eval(extern_input)
    if extern_input is None or isinstance(extern_input, torch.Tensor):
        return extern_input
    if isinstance(extern_input, np.ndarray):
        return torch.from_numpy(extern_input)
    if isinstance(extern_input, (list, tuple)):
        return torch.tensor(extern_input)
    raise ValueError(f"Unsupported tensor input {type(extern_input)}")
