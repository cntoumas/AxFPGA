"""Partial Product Generation (PPG) Matrix Anti-Diagonal Pruner for Multipliers."""

from __future__ import annotations

import logging
import math
import re
import subprocess
from axfpga.config import yosys_cmd
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("axfpga.ppg_pruner")


class PpgPruner:
    """Prunes partial product generation (PPG) matrices in structural multipliers."""

    def __init__(self, work_dir: Optional[Path] = None):
        self.work_dir = Path(work_dir) if work_dir else Path("/tmp/axfpga_ppg")
        self.work_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def calculate_worst_case_error(depth: int) -> int:
        """Calculate the theoretical maximum worst-case error for anti-diagonal depth k."""
        wce = 0
        for w in range(depth):
            terms = w + 1
            wce += terms * (1 << w)
        return wce

    @staticmethod
    def compute_max_safe_depth(bound: float, max_depth: int = 16) -> int:
        """Determine maximum anti-diagonal depth k such that WCE(k) <= bound."""
        safe_k = 0
        for k in range(1, max_depth + 1):
            wce = PpgPruner.calculate_worst_case_error(k)
            if wce <= bound:
                safe_k = k
            else:
                break
        return safe_k

    @staticmethod
    def detect_ppg_modules(code: str) -> List[Tuple[int, int]]:
        """Detect all UB1BPPG_i_j modules present in Verilog source code."""
        matches = re.findall(r"module\s+UB1BPPG_(\d+)_(\d+)\b", code)
        return [(int(m[0]), int(m[1])) for m in matches]

    def prune_code_ppg(self, code: str, depth: int) -> Tuple[str, int]:
        """Prune UB1BPPG_i_j modules where i + j < depth by setting O = 1'b0."""
        pruned_count = 0

        def repl(m: re.Match) -> str:
            nonlocal pruned_count
            i = int(m.group(1))
            j = int(m.group(2))
            if i + j < depth:
                pruned_count += 1
                return (
                    f"module UB1BPPG_{i}_{j}(O, IN1, IN2);\n"
                    f"  output O;\n"
                    f"  input IN1;\n"
                    f"  input IN2;\n"
                    f"  assign O = 1'b0;\n"
                    f"endmodule"
                )
            return m.group(0)

        pattern = r"module\s+UB1BPPG_(\d+)_(\d+)\s*\([^)]*\);.*?endmodule"
        modified_code = re.sub(pattern, repl, code, flags=re.DOTALL)
        return modified_code, pruned_count
