#!/usr/bin/env python3
# Entry point for the time x channel transformer (stage 1).

from __future__ import annotations

import runpy
import sys
from pathlib import Path

script = Path(__file__).with_name("run_stages.py")
sys.argv = [str(script), "--stage", "1", *sys.argv[1:]]
runpy.run_path(str(script), run_name="__main__")
