# Windows 与 3D Slicer 联动

本软件用于研究。模型输出需要结合原始影像由专家复核。检测器覆盖 12 个前牙牙位槽，缺牙和视野不足需要人工确认。

## 安装

按 [中文使用指南](QUICKSTART_ZH.md) 安装 64 位 Python、依赖，并向项目所有者获取授权权重并校验。另安装 3D Slicer 5.10。Windows 启动器依赖 .NET Framework、Python 环境及模型权重。

## 从全视野到截面

1. 双击 `desktop/AlveoPlane.exe`，选择仓库目录、虚拟环境 Python、已脱敏的三维 NRRD 或 NIfTI 文件及新的 JSON 输出路径。
2. 选择 CPU 或 CUDA，点击运行。程序先预测五组牙位和 D/F，再回放各折端点，将物理坐标写入 JSON。输出目录需有临时空间。
3. 完成后点击 Slicer。首次使用时若未找到安装位置，选择本机的 `Slicer.exe`。软件加载原始影像并打开 AlveoPlane prediction review。
4. 点击 Verify SHA-256 and show FDI anchors。蓝色标记为预测定位点，列表显示集成长度与概率。
5. 选择 FDI 和 fold，点击 Show fold P and ±0.2 mm neighbours。红、黄、绿视图依次对应 P−0.2 mm、P、P+0.2 mm。点击 Show stored D/F endpoints 可显示该折的预测端点，青色为 D，橙色为 F。

端点头即使在分类阴性时也可能输出坐标。端点线需要结合诊断阈值和原图复核。Slicer 的重建视图用于交互查看，显示网格与网络输入网格可能不同。LPS 坐标转换为 Slicer RAS 后展示。更改影像字节或增加父变换会阻止坐标绑定。

## 命令行

```powershell
.\.venv\Scripts\python.exe model/run_integrated.py --image "D:\data\case.nrrd" --output-json "D:\results\case_review.json" --device cuda:0
```

单折检查可添加 `--fold 0`。请选择新的输出文件路径。Slicer 中可通过 Add Data 加载同一原始文件，再在模块列表中选择 CBCT Research → AlveoPlane prediction review。

## 验证范围

Windows x64 启动器已编译，真实影像单折联动和 Slicer 12 个定位点、两条端点线、三截面显示已完成本机冒烟检查。模型祖先来源仍需补证，演示不代表独立临床验证。
