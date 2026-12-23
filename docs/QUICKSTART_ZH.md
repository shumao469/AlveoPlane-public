# AlveoPlane 使用指南

## 环境与权重

安装 64 位 Python 3.12、Git 和 .NET Framework 4.8。克隆 AlveoPlane-public 代码仓库，在根目录打开 PowerShell。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
```

向项目所有者获取授权 `AlveoPlane_weights_v0.1.zip`，核对 SHA-256 后解压到根目录。期望值为 `194edd80e9b2879d4c7c55038238ee9bada2a8c6416b4ba9255d22e83b981636`。

```powershell
Get-FileHash .\AlveoPlane_weights_v0.1.zip -Algorithm SHA256
Expand-Archive .\AlveoPlane_weights_v0.1.zip -DestinationPath . -Force

```

## 启动网页

```powershell
.\.venv\Scripts\python.exe -m streamlit run web/app.py --server.address 127.0.0.1
```

打开 http://127.0.0.1:8501，上传已脱敏且空间方向正确的 NIfTI 或 NRRD，选择设备和模型，点击运行并下载 JSON。CUDA 需要先按 PyTorch 官方指南安装匹配版本。

## Windows 桌面

双击 `desktop/AlveoPlane.exe`。填写仓库路径、虚拟环境中的 Python 路径、影像和新的 JSON 输出路径，选择设备后运行。程序依赖上述 Python 环境和权重。需要重编译时执行 `.\desktop\build.ps1`。

## 命令行

```powershell
.\.venv\Scripts\python.exe model/predict_full_cbct.py --image "D:\data\volume.nii.gz" --output-json "D:\results\predictions.json" --device cpu
```

请选择新的输出文件路径。省略 `--fold` 使用五组模型，添加 `--fold 0` 至 `--fold 4` 可检查单组。

## 研究边界

D 按端点物理距离大于 2 mm 判阳，F 按概率不低于 0.5 判阳。自动平面、长 D 测量、F 漏检及视角稳定性仍需专家复核。模型仅覆盖 12 个前牙牙位槽，缺牙及视野不足未自动裁决。请仅处理经授权且脱敏的数据。

## 3D Slicer 联动

按 [Windows 与 Slicer 联动指南](WINDOWS_SLICER_ZH.md) 加载原始影像、预测牙位、诊断平面和端点。
