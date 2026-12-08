"""Controlled HPO study for turbofan RUL prediction on NASA C-MAPSS (FD001)."""
import os

# Deterministic cuBLAS needs this before the first CUDA call (PyTorch reproducibility notes).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
