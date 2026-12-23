"""Run with Slicer Python. Render a saved segmentation and bound model geometry."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import vtk
from vtk.util.numpy_support import numpy_to_vtk

p=argparse.ArgumentParser()
p.add_argument('--image',required=True);p.add_argument('--labels',required=True)
p.add_argument('--predictions',required=True);p.add_argument('--out',required=True)
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
d=json.loads(Path(a.predictions).read_text()); h=hashlib.sha256()
with open(a.image,'rb') as f:
    for b in iter(lambda:f.read(1048576),b''):h.update(b)
if h.hexdigest()!=d['input_sha256']:raise ValueError('Image binding mismatch')
im=sitk.ReadImage(a.image); lab=sitk.ReadImage(a.labels)
for x,y in [(im.GetSize(),lab.GetSize()),(im.GetSpacing(),lab.GetSpacing()),(im.GetOrigin(),lab.GetOrigin()),(im.GetDirection(),lab.GetDirection())]:
    if not np.allclose(x,y):raise ValueError('Segmentation geometry mismatch')
arr=np.ascontiguousarray(np.isin(sitk.GetArrayFromImage(lab),[3,4]).astype('uint8'))
data=vtk.vtkImageData();data.SetDimensions(*im.GetSize());data.SetSpacing(*im.GetSpacing());data.SetOrigin(*im.GetOrigin())
direction=vtk.vtkMatrix3x3()
for i in range(3):
    for j in range(3):direction.SetElement(i,j,im.GetDirection()[3*i+j])
data.SetDirectionMatrix(direction);data.GetPointData().SetScalars(numpy_to_vtk(arr.ravel(),deep=True,array_type=vtk.VTK_UNSIGNED_CHAR))
blur=vtk.vtkImageGaussianSmooth();blur.SetInputData(data);blur.SetStandardDeviations(.85,.85,.85);blur.SetRadiusFactors(2,2,2);blur.Update()
surf=vtk.vtkFlyingEdges3D();surf.SetInputConnection(blur.GetOutputPort());surf.SetValue(0,.5);surf.Update()
smooth=vtk.vtkWindowedSincPolyDataFilter();smooth.SetInputConnection(surf.GetOutputPort());smooth.SetNumberOfIterations(10);smooth.SetPassBand(.15);smooth.NormalizeCoordinatesOn();smooth.Update()
mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(smooth.GetOutputPort());mapper.ScalarVisibilityOff()
actor=vtk.vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetColor(.94,.83,.67);actor.GetProperty().SetSpecular(.25)
ren=vtk.vtkRenderer();ren.SetBackground(.035,.07,.12);ren.AddActor(actor)
row=next(r for r in d['per_fold'] if r['fold']==0 and r['tooth_fdi']==32)
for t in d['teeth']:
    sphere=vtk.vtkSphereSource();sphere.SetRadius(.55);sphere.SetCenter(*t['mean_detector_anchor_lps_mm']);sphere.SetThetaResolution(12);sphere.SetPhiResolution(12)
    m=vtk.vtkPolyDataMapper();m.SetInputConnection(sphere.GetOutputPort());s=vtk.vtkActor();s.SetMapper(m);s.GetProperty().SetColor(.1,.75,.95);ren.AddActor(s)
ren.ResetCamera();cam=ren.GetActiveCamera()
b=actor.GetBounds();center=[(b[2*i]+b[2*i+1])/2 for i in range(3)]
cam.SetFocalPoint(*center);cam.SetPosition(center[0],center[1]-180,center[2]+45);cam.SetViewUp(0,0,1);ren.ResetCamera();cam.Zoom(1.1);ren.ResetCameraClippingRange()
win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(960,600);win.AddRenderer(ren)
w=vtk.vtkWindowToImageFilter();w.SetInput(win);w.SetInputBufferTypeToRGB();w.ReadFrontBufferOff()
for i in range(48):
    win.Render();w.Modified();w.Update();wr=vtk.vtkPNGWriter();wr.SetFileName(str(out/('view_%03d.png'%i)));wr.SetInputConnection(w.GetOutputPort());wr.Write()
    cam.Azimuth(2.5 if i<24 else -2.5);ren.ResetCameraClippingRange()
win.Finalize()
# The resampling grid follows the model's physical frame and its three offsets.
c=np.array([row['MPR_center_lps_mm_'+s] for s in 'xyz']);n=np.array([row['P_normal_lps_'+s] for s in 'xyz'])
u=np.array([row['MPR_u_lps_'+s] for s in 'xyz']);v=np.array([row['MPR_v_lps_'+s] for s in 'xyz'])
for i,offset in enumerate([-.2,0,.2]):
    origin=c+offset*n-63.5*.15*u-95.5*.15*v
    f=sitk.ResampleImageFilter();f.SetSize([128,192,1]);f.SetOutputSpacing([.15,.15,1]);f.SetOutputOrigin(origin.tolist());f.SetOutputDirection(np.column_stack([u,v,n]).ravel().tolist());f.SetInterpolator(sitk.sitkLinear);f.SetDefaultPixelValue(0)
    sitk.WriteImage(f.Execute(im),str(out/('mpr_%d.nrrd'%i)))
print('Rendered same-case geometry',flush=True)
