#!/usr/bin/env python3
"""Deprecated alias: delegates to protocol-isolated train_reranker_v2.

The previous v1 script built training candidate pools from all 28 entities,
including validation/test entities. It is kept in git history only; running
this entry point now executes the fixed three-protocol evaluation.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_reranker_v2 import main  # noqa: E402


if __name__ == "__main__":
    main()
