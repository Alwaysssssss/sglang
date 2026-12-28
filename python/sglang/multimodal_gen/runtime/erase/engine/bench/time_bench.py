# SPDX-License-Identifier: Apache-2.0
import time
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar


def test_time(enable=True):
    """
    test cpu time cost, use __debug_test_time__=False to disable current function test during runtime

    :param enable: enable test or not
    """
    T = TypeVar("T")
    P = ParamSpec("P")

    def wrapper0(func: Callable[P, T]) -> Callable[P, T]:
        @wraps(func)
        def wrapper(
            *args: P.args,
            __debug_test_time__: bool | None = None,
            **kwargs: P.kwargs,
        ) -> T:
            _enable = enable if __debug_test_time__ is None else __debug_test_time__
            if _enable:
                start = time.time()
                output = func(*args, **kwargs)
                print(f"<@{func.__qualname__}>: {time.time() - start:.3f}s")
                return output
            else:
                return func(*args, **kwargs)

        return wrapper

    return wrapper0
