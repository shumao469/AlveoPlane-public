# 中文使用指南

## 安装

在仓库根目录使用 64 位 Python 3.12：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
```

向项目负责人获取授权权重包，按 README 校验 SHA-256 并解压到仓库根目录。GPU 版本按 PyTorch 官方指南安装。

## 网页与桌面

```powershell
.\.venv\Scripts\python.exe -m streamlit run web/app.py --server.address 127.0.0.1
```

打开 http://127.0.0.1:8501，上传已授权、脱敏且空间方向正确的 NIfTI 或 NRRD，选择设备并运行。可下载 JSON。

双击 desktop/AlveoPlane.exe，填写仓库根目录、Python 路径、影像及新的 JSON 输出路径。程序需要上述环境和权重。

## 使用边界

仅供研究。模型覆盖 12 个前牙牙位槽，D 长度大于 2 mm 判阳，F 概率不低于 0.5 判阳。自动平面、长 D 和 F 检出仍需专家复核。缺牙和视野不足未自动裁决。
