# SHAP preparation status

Checked interpreter: `C:\Users\Admin\AppData\Local\Programs\Python\Python39\python.exe` (Python 3.9.13).

| Package | Installed version/status |
|---|---|
| NumPy | 1.26.4 |
| scikit-learn | 1.6.1 |
| SciPy | 1.13.1 |
| PyTorch | 2.1.0+cu118 |
| PyTorch Geometric | 2.6.1 |
| Matplotlib | 3.9.4 |
| SHAP | Not installed |
| numba / llvmlite / slicer | Not installed |

SHAP was not installed as part of this fidelity audit. The prior package-index check failed because network/DNS access was unavailable. The RF verified artifact and its Validation predictions remain intact.

For an Internet-connected copy of this Python 3.9 x64 environment, use the pinned compatible release:

```powershell
python -m pip install "shap==0.46.0"
python -m pip check
python -c "import shap; print(shap.__version__)"
```

PyPI lists Python >=3.9 support and a CPython 3.9 Windows x64 wheel for SHAP 0.46.0. The current SHAP release requires Python >=3.12, so do not install the unpinned latest release into this Python 3.9 environment. [SHAP 0.46.0 package and wheels](https://pypi.org/project/shap/0.46.0/), [current SHAP package metadata](https://pypi.org/project/shap/).

The SHAP install should resolve SHAP's missing runtime dependencies without changing PyTorch/PyG, which are not SHAP dependencies. Review pip's proposed package changes before confirming if it proposes replacing the existing NumPy/scikit-learn/SciPy stack.
