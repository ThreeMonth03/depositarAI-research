"""Bound local CPU work for shared research helpers."""

import os
from datetime import datetime, timezone


def product_window():
    now = datetime.now(timezone.utc)
    if now.hour == 20 and now.minute < 50:
        raise RuntimeError("product CPU pause")


def product_cpu(threads):
    """Limit local CPU work before loading any model or product runtime."""
    product_window()
    if not 1 <= threads <= 4:
        raise ValueError("use one to four CPU threads")
    os.nice(19)
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:threads])
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
