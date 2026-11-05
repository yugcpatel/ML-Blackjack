"""
test_blackjack.py
=================
Test runner for the modular suite.
Invokes the modular pytest suite located under `src/tests/`.
"""

import sys
import os
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Also expose legacy helper imports if imported by external scripts
from src.simulator.rules import hand_value as _hand_value, is_natural as _is_natural
from src.simulator.env import BlackjackEnv

if __name__ == "__main__":
    tests_dir = os.path.join(_ROOT, "src", "tests")
    exit_code = pytest.main([tests_dir, "-v", "--tb=short"])
    sys.exit(exit_code)
