# Same-case demonstration

The local demonstration uses one source volume for full-volume localization and the selected tooth's 2.5D readout. The 3D surface comes from a separately saved segmentation of the same volume. AlveoPlane supplies the FDI localization points. Cyan 3D points are the five-fold mean detector anchors. The 2.5D scene displays one fold's physical plane, adjacent reformats and predicted endpoints. Images and outputs remain local.

Run inference with `model/run_integrated.py` as described in the [Windows guide](WINDOWS_SLICER_ZH.md). To reproduce the video, use Slicer Python with NumPy, SimpleITK and VTK to render a same-geometry segmentation. The script checks the image hash and segmentation geometry.

```powershell
& "C:\Program Files\Slicer 5.10.0\bin\PythonSlicer.exe" tools/render_same_case.py --image "D:\data\case.nrrd" --labels "D:\data\labels.nrrd" --predictions "D:\results\case_review.json" --out "D:\results\render"
python -m pip install numpy SimpleITK opencv-python Pillow
python tools/make_demo_video.py --render-dir "D:\results\render" --geometry "D:\results\case_review.json" --output "D:\results\demo.mp4" --tooth 32 --fold 0
```

Adjust the Slicer executable path for the installation. The render script expects labels 3 and 4 to represent upper and lower teeth and verifies image geometry. It currently renders FDI 32, fold 0 for the MPR images, so keep the video arguments at those values. The video shows physical reformats of the source image and predicted plane, with endpoint overlays from the bound JSON.

The video is generated from clinical image data. Review image content, authorization and privacy requirements before sharing it. Keep clinical images, rendered frames and videos in an authorized local workspace.
