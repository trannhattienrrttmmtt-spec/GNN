# XAI dependency audit

## Current environment

- Interpreter: `C:\Users\Admin\AppData\Local\Programs\Python\Python39\python.exe`
- Python: 3.9.13, CPython Windows x64
- NumPy: 1.26.4
- scikit-learn: 1.6.1
- SciPy: 1.13.1
- PyTorch: 2.1.0+cu118
- PyTorch Geometric: 2.6.1
- SHAP: not installed
- SHAP runtime packages missing: `numba`, `llvmlite`, and `slicer`

`pip install --dry-run shap` could not resolve the package index because DNS/network access is unavailable. No dependencies were installed or changed.

## Compatible package candidate

Pin `shap==0.46.0` for this Python 3.9 environment. PyPI lists Python >=3.9 support and a `cp39-cp39-win_amd64` wheel; the current SHAP release requires Python >=3.12, so installing the unpinned latest release is not appropriate here. [SHAP 0.46.0 package metadata and wheel](https://pypi.org/project/shap/0.46.0/), [current SHAP package metadata](https://pypi.org/project/shap/).

On an internet-connected Windows CPython 3.9 x64 machine, download the wheel and its compatible dependency wheels to a wheelhouse:

```powershell
python -m pip download --only-binary=:all: --dest .\wheelhouse "shap==0.46.0"
```

Copy that wheelhouse to this machine, then install without package-index access:

```powershell
python -m pip install --no-index --find-links .\wheelhouse "shap==0.46.0"
```

Pip should retain already installed dependencies when they satisfy SHAP's requirements and add the missing compatible wheels. Verify versions and import afterward. Do not upgrade NumPy, scikit-learn, PyTorch, or PyG as part of this task. SHAP for the validated RF artifact can be run independently of the unresolved GAT provenance once installation and a SHAP additivity check pass; no SHAP values were generated in this audit.
