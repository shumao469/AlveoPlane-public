"""Compose a local research demonstration from real same-case inference and render outputs.

Requires numpy, opencv-python, Pillow and SimpleITK. Never publish patient imagery
without the appropriate authorization. No source images are bundled with this tool.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw, ImageFont


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--render-dir', required=True)
    p.add_argument('--geometry', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--tooth', type=int, default=32)
    p.add_argument('--fold', type=int, default=0)
    a = p.parse_args()
    directory = Path(a.render_dir)
    data = json.loads(Path(a.geometry).read_text(encoding='utf-8'))
    row = next(r for r in data['per_fold'] if r['tooth_fdi'] == a.tooth and r['fold'] == a.fold)
    frames = [cv2.imread(str(directory / ('view_%03d.png' % i))) for i in range(48)]
    if any(f is None for f in frames):
        raise ValueError('Missing rendered views')
    slices = [sitk.GetArrayFromImage(sitk.ReadImage(str(directory / ('mpr_%d.nrrd' % i))))[0].astype(float) for i in range(3)]
    lo, hi = np.percentile(np.stack(slices), [1, 99])
    images = [cv2.rotate((np.clip((s-lo)/max(hi-lo, 1e-6), 0, 1)*255).astype('uint8'), cv2.ROTATE_90_COUNTERCLOCKWISE) for s in slices]
    center = np.array([row['MPR_center_lps_mm_'+s] for s in 'xyz'])
    u = np.array([row['MPR_u_lps_'+s] for s in 'xyz'])
    v = np.array([row['MPR_v_lps_'+s] for s in 'xyz'])
    def endpoint_pixel(point):
        d = np.array(point)-center
        x, y = np.dot(d,u)/.15+63.5, np.dot(d,v)/.15+95.5
        return y, 127-x
    def font(size, bold=False):
        name = 'segoeuib.ttf' if bold else 'segoeui.ttf'
        try: return ImageFont.truetype(str(Path('C:/Windows/Fonts')/name), size)
        except OSError: return ImageFont.truetype('DejaVuSans.ttf', size)
    fonts = {s:font(s, s in (24,36,48)) for s in (16,20,24,28,36,48)}
    def label(im, xy, text, size=20, color='#e2edf5'):
        ImageDraw.Draw(im).text(xy, text, font=fonts[size], fill=color)
    def paste(im, img, box):
        x,y,w,h = box
        pic = Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)) if img.ndim == 3 else Image.fromarray(img).convert('RGB')
        pic = pic.resize((w,h), Image.Resampling.LANCZOS)
        im.paste(pic,(x,y))
    def draw_slice(im, idx, box, endpoints=False):
        x,y,w,h = box
        ih,iw=images[idx].shape
        scale=min(w/iw,h/ih)
        nw,nh=round(iw*scale),round(ih*scale)
        x+=(w-nw)//2; y+=(h-nh)//2; w,h=nw,nh
        paste(im,images[idx],(x,y,w,h))
        if endpoints:
            draw = ImageDraw.Draw(im)
            for task,color in [('D','#43c5ff'),('F','#ffad62')]:
                pts=[]
                for pt in row[task+'_endpoints_lps_mm']:
                    px,py=endpoint_pixel(pt)
                    pts.append((x+(px+.5)/images[idx].shape[1]*w,y+(py+.5)/images[idx].shape[0]*h))
                draw.line(pts, fill=color, width=3)
                for xx,yy in pts: draw.ellipse((xx-4,yy-4,xx+4,yy+4),fill=color,outline='white',width=1)
    out=Path(a.output)
    if out.exists(): raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    video=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*'mp4v'),24,(1280,720))
    if not video.isOpened(): raise RuntimeError('Video writer unavailable')
    try:
        for i in range(24*22):
            im=Image.new('RGB',(1280,720),'#0a1420')
            label(im,(38,22),'AlveoPlane',36,'#65d6f2')
            label(im,(40,74),'Research demonstration  /  one source volume',20)
            ImageDraw.Draw(im).line((40,111,1240,111),fill='#294255',width=2)
            if i<7*24:
                label(im,(42,141),'01  Full-volume localization',36)
                label(im,(42,200),'12 anterior FDI slots',24,'#65d6f2')
                label(im,(42,247),'Five detector / student pairs',20)
                label(im,(42,282),'Cyan markers: mean predicted anchors',20)
                label(im,(42,332),'3D surface: separate saved segmentation',16,'#a8b9c8')
                j=int((i/(7*24-1))*47)
                paste(im,frames[j],(485,125,750,469))
            elif i<14*24:
                label(im,(42,138),'02  Diagnostic-plane sampling',36)
                label(im,(42,189),'FDI %d  /  fold %d' % (a.tooth,a.fold),24,'#65d6f2')
                for j,off in enumerate(['P − 0.2 mm','P','P + 0.2 mm']):
                    x=105+j*385
                    draw_slice(im,j,(x,245,300,280))
                    label(im,(x,540),off,24)
                label(im,(42,605),'Physical reformats of the predicted plane and its neighbours',20,'#a8b9c8')
            else:
                label(im,(42,137),'03  2.5D endpoint readout',36)
                draw_slice(im,1,(62,208,420,394),True)
                label(im,(530,218),'FDI %d  /  fold %d' % (a.tooth,a.fold),24,'#65d6f2')
                label(im,(530,277),'D  %.2f mm' % row['D_pred_length_mm'],36,'#43c5ff')
                label(im,(530,334),'F  %.2f mm  |  p = %.3f' % (row['F_pred_length_mm'],row['F_probability']),28,'#ffad62')
                label(im,(530,395),'Cyan / orange: predicted D / F endpoints',20)
                label(im,(530,435),'Lengths are endpoint distances in mm.',20)
                label(im,(530,475),'These are model outputs, not clinical truth.',20,'#a8b9c8')
            ImageDraw.Draw(im).line((40,655,1240,655),fill='#294255',width=2)
            label(im,(42,671),'Research use only  •  verify anatomy, tooth identity and plane placement',16,'#a8b9c8')
            video.write(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))
    finally:
        video.release()
    print(out)

if __name__ == '__main__':
    main()
