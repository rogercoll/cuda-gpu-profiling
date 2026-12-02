"""Loads the agent like the CUDA driver does and calls its entry point.

Without CUDA the agent must log that it cannot load CUPTI and return 1,
without crashing: checks the library loads on this glibc and links.

    python3 scripts/loadtest.py path/to/libcudaprofiling.so
"""

import ctypes
import os
import platform
import sys

os.environ["CUDAPROFILING_LOG"] = "info"
os.environ["CUDAPROFILING_METRICS"] = "otlp"
lib = ctypes.CDLL(sys.argv[1])
result = lib.InitializeInjection()
print(platform.machine(), "InitializeInjection returned", result)
sys.exit(0 if result == 1 else 1)
