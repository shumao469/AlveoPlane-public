# AlveoPlane

An anatomy-guided 2.5D CBCT research pipeline for anterior alveolar dehiscence (D) and fenestration (F). It combines 3D tooth-slot localization, diagnostic-plane estimation, differentiable multiplanar reconstruction and endpoint-based measurement.

**Research only.** This software is not validated for autonomous clinical diagnosis. Automatic plane placement, long-D measurements and F detection require expert review. Missing teeth and incomplete fields of view are not automatically adjudicated.

## Architecture

```mermaid
flowchart LR
    A[3D CBCT] --> B[12-slot FDI heatmap detector]
    B --> C[Physical tooth ROI]
    C --> D[3D LP axis and plane model]
    D --> E[Differentiable MPR sampling]
    E --> F[2.5D D/F endpoint and classification network]
    F --> G[Physical measurements and probabilities]
    G --> H[Five-pair ensemble and JSON]
```

The default ensemble averages five detector/student pairs. D is positive when the mean endpoint chord exceeds 2 mm. F is positive at a mean probability of 0.5 or higher. The detector's patient-level training ancestry is unproven.

## Install

Use 64-bit Python 3.12 and PowerShell from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
```

For GPU inference install the PyTorch build appropriate for your driver from [PyTorch](https://pytorch.org/get-started/locally/).

## Weights

Model weights are not included in this public code repository. Obtain the authorized `AlveoPlane_weights_v0.1.zip` from the repository owner. Verify its SHA-256 and extract it into the repository root.

```powershell
Get-FileHash .\AlveoPlane_weights_v0.1.zip -Algorithm SHA256
# Expected: 194edd80e9b2879d4c7c55038238ee9bada2a8c6416b4ba9255d22e83b981636
Expand-Archive .\AlveoPlane_weights_v0.1.zip -DestinationPath . -Force
```

The archive supplies `model/weights/` and `model/detectors/`. The predictor verifies the frozen model manifest on startup.

## Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run web/app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. Upload an authorized, de-identified scalar 3D NIfTI or NRRD with verified spacing and orientation, select a device, and download the prediction JSON. The server processes the uploaded volume locally. Do not expose the app to an unapproved network.

## Windows x64

[Download AlveoPlane.exe](https://github.com/shumao469/AlveoPlane-public/releases/latest/download/AlveoPlane.exe) or use `desktop/AlveoPlane.exe` in the repository. Keep the executable in the `desktop` directory or select the repository root in the launcher. The launcher requires the Python environment and authorized weights above. Select the Python executable, CBCT file and a new output JSON path, then run inference.

Rebuild the launcher with `.\desktop\build.ps1` on Windows with the .NET Framework x64 compiler installed.

## Command line

```powershell
.\.venv\Scripts\python.exe model/predict_full_cbct.py --image "D:\data\volume.nii.gz" --output-json "D:\results\predictions.json" --device cpu
```

The output file must not exist. Add `--fold 0` through `--fold 4` to inspect one model pair. Omit it for the fixed ensemble.

## Container

After extracting weights, run `docker compose up --build`. Open http://127.0.0.1:8501. The container mounts weight directories read-only and uses CPU inference.

## Scope and rights

This distribution contains inference code and interfaces. It excludes patient images, clinical annotation tables, individual predictions and model weights. Clinical validation, patient independence and authorization for any use of the weights require separate review. All rights are reserved unless the owner grants permission.
