# SHAP installation blocker — RF AF Validation

## Status

**SUPERSEDED.** The original install attempt below was blocked by DNS. On the follow-up run, SHAP 0.46.0 and its required dependencies became available in the project Python environment; import succeeded and `pip check` passed. The implementation and current results are documented in `shap_validation_report.md`. This file is retained as the record of the earlier blocker, not the current status.

## Environment checked

- Interpreter: `C:\Users\Admin\AppData\Local\Programs\Python\Python39\python.exe`
- Python: 3.9.13, 64-bit CPython (`cp39-win_amd64`)
- NumPy: 1.26.4
- scikit-learn: 1.6.1
- SciPy: 1.13.1
- pandas: 2.3.3
- tqdm: 4.67.3
- packaging: 25.0
- PyTorch: 2.1.0+cu118
- PyTorch Geometric: 2.6.1
- SHAP import: unavailable (`find_spec('shap')` returned `None`)

Missing packages needed for the proposed SHAP 0.46.0 dependency set:

| Package | Status | Proposed compatible pin | Needed wheel tag |
|---|---|---:|---|
| shap | Missing | 0.46.0 | `cp39-cp39-win_amd64` |
| numba | Missing | 0.60.0 | `cp39-cp39-win_amd64` |
| llvmlite | Missing | 0.43.0 | `cp39-cp39-win_amd64` |
| slicer | Missing | 0.0.8 | `py3-none-any` (universal wheel) |

The other listed SHAP runtime dependencies (NumPy, SciPy, scikit-learn, pandas, tqdm, packaging) are already installed. The suggested Numba/llvmlite pins support Python 3.9; Numba 0.60.0 uses the llvmlite 0.43 series and supports the installed NumPy 1.26.4. Do not upgrade PyTorch/PyG.

## Install attempt

One install attempt was made in the project's interpreter:

```text
python -m pip install shap==0.46.0
ERROR: Could not find a version that satisfies the requirement shap==0.46.0 (from versions: none)
```

Pip repeatedly failed to resolve `pypi.org` (`getaddrinfo failed`, Windows error 11001). This is a network/DNS blocker, not evidence that the selected SHAP release lacks a compatible Windows Python 3.9 wheel. No package was installed by this attempt.

## Offline wheel procedure

On a machine with Internet access, use CPython 3.9 x64 and download only binary wheels for the missing packages, avoiding a source build:

```powershell
New-Item -ItemType Directory -Force .\shap_wheels | Out-Null
python -m pip download --only-binary=:all: --no-deps `
  --dest .\shap_wheels `
  --python-version 39 --implementation cp --abi cp39 --platform win_amd64 `
  "shap==0.46.0" "numba==0.60.0" "llvmlite==0.43.0" "slicer==0.0.8"
```

Transfer the wheel directory to this project's machine, then install into the same Python 3.9 interpreter:

```powershell
python -m pip install --no-index --find-links .\shap_wheels `
  "shap==0.46.0" "numba==0.60.0" "llvmlite==0.43.0" "slicer==0.0.8"
python -m pip check
python -c "import shap, numba, llvmlite, slicer; print(shap.__version__, numba.__version__, llvmlite.__version__, slicer.__version__)"
```

If the wheel-only download reports no matching wheel, stop rather than building llvmlite from source. Check that the download host is Windows x64 and CPython 3.9. Keep the existing NumPy/scikit-learn/SciPy versions; review any proposed replacements before installing.

## Gate and next step

SHAP must import successfully and `pip check` must pass before proceeding. After that gate, first verify the RF artifact SHA256, strict AF feature order/scaler metadata, Illicit class mapping, and exact Validation probability-vector equivalence against the locked bundle. Stop if any vector differs. Only then create the requested Validation-only SHAP outputs.

No claim is made that SHAP was installed or that any explanation was computed.

## Package compatibility references

- SHAP 0.46.0 declares Python >=3.9 and publishes a `cp39-cp39-win_amd64` wheel: https://pypi.org/project/shap/0.46.0/
- Numba 0.60.0 publishes a `cp39-cp39-win_amd64` wheel: https://pypi.org/project/numba/0.60.0/
- llvmlite 0.43.0 publishes a `cp39-cp39-win_amd64` wheel and declares Python >=3.9: https://pypi.org/project/llvmlite/0.43.0/
