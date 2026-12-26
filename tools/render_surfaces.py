"""Render compact, calibrated road-surface figures from measured prediction arrays."""
import argparse
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
from PIL import Image
from io import BytesIO
import torch
from roadbev.dataset import RSRD
from tools.export_profiles import FRAMES

HEIGHT_COLORS=["#283c72","#337c99","#78b6ae","#e1db9a","#eda761","#b85739"]
ERROR_COLORS=["#f4eddb","#efc58e","#d98f5e","#a44b50","#542e50"]
HEIGHT=LinearSegmentedColormap.from_list("road_height",HEIGHT_COLORS)
ERROR=LinearSegmentedColormap.from_list("road_error",ERROR_COLORS)
HEIGHT_NORM=Normalize(-6,16,clip=True)
ERROR_NORM=Normalize(0,2,clip=True)

def save_image(fig,path):
    b=BytesIO()
    fig.savefig(b,format="png",dpi=150,facecolor="#f7f9f7",bbox_inches=None)
    b.seek(0)
    with Image.open(b) as im:
        im.convert("RGB").save(path,quality=88,method=6)
    plt.close(fig)

def render_3d(pred,gt,valid,out,stamp):
    z=7.065-0.03*np.arange(164)
    x=-0.985+0.03*np.arange(64)
    xx,zz=np.meshgrid(x,z)
    # Vertical exaggeration 6x in metre coordinates. Keep physical axis bounds fixed.
    def axes():
        fig=plt.figure(figsize=(5.6,3.35))
        ax=fig.add_axes([-.02,-.04,1.04,1.12],projection="3d",computed_zorder=False)
        ax.view_init(elev=34,azim=-56)
        ax.set_proj_type('ortho')
        ax.set_box_aspect((1.92,4.92,1.56),zoom=1.10)
        ax.set(xlim=(-1,0.92),ylim=(2.16,7.08),zlim=(-8,18))
        ax.set_axis_off()
        ax.set_facecolor("#f7f9f7")
        for v in (2.16,3,4,5,6,7.08):
            ax.plot([-1,.92],[v]*2,[-8]*2,color="#cbd5d1",linewidth=.62,zorder=0)
        for v in (-1,0,.92):
            ax.plot([v]*2,[2.16,7.08],[-8]*2,color="#cbd5d1",linewidth=.62,zorder=0)
        # Distance labels stay in the scene plane and use internationally shared units.
        for v in (2.2,4.0,7.1):
            ax.text(1.03,v,-8,f"{v:g} m",fontsize=7,color="#3a5255",zorder=8)
        return fig,ax
    fig,ax=axes()
    ax.plot_surface(xx,zz,pred,rstride=2,cstride=2,facecolors=HEIGHT(HEIGHT_NORM(pred)),
                    linewidth=0,antialiased=False,shade=False)
    ax.plot_wireframe(xx,zz,pred,rstride=12,cstride=7,linewidth=0.35,color=(0.12,0.26,0.28,0.34),zorder=3)
    save_image(fig,out/(stamp+"-surface.webp"))
    fig,ax=axes()
    idx=np.where(valid)
    ax.scatter(xx[idx],zz[idx],gt[idx],s=2.7,linewidths=0,c=HEIGHT(HEIGHT_NORM(gt[idx])),depthshade=False,zorder=3)
    save_image(fig,out/(stamp+"-lidar.webp"))

def main(args):
    ds=RSRD(False,True,2,args.data)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    meta=[]
    for stamp in FRAMES:
        i=next(i for i,r in enumerate(ds.data_all) if r["time"]==stamp)
        _,_,gt,mask,*_=ds[i]
        gt=gt.numpy()
        mask=mask.numpy().astype(bool)&(np.abs(gt)<20)
        pred=np.load(args.results/(stamp+".npy"))
        render_3d(pred,gt,mask,out,stamp)
        err=np.abs(pred-gt)
        # Rotate the top view so forward distance increases from left to right.
        rgb=(ERROR(ERROR_NORM(err))[...,:3]*255).astype(np.uint8)
        rgb[~mask]=[218,226,226]
        Image.fromarray(np.rot90(rgb,-1)).resize((656,256),Image.Resampling.NEAREST).save(out/(stamp+"-error.png"),optimize=True)
        meta.append(dict(stamp=stamp,mae=float(err[mask].mean()),valid=int(mask.sum())))
    (out/"surfaces.js").write_text("window.roadSurfaces="+json.dumps(meta)+";\n")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("data","results","out"):p.add_argument("--"+name,type=Path,required=True)
    torch.set_num_threads(2)
    main(p.parse_args())
