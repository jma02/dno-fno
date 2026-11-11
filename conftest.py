"""Run numerical tests on CPU, including replicated-state checks."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "true")
os.environ.setdefault("JAX_NUM_CPU_DEVICES", "2")
