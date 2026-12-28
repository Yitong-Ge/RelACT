import argparse
from pathlib import Path

import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

mpl.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman','Liberation Serif','Times New Roman'],'pdf.fonttype':42})
cols=[87,176,264,352,441,530]; rows=[18,89,160,231]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True,
                        help='directory containing img_018_*.png, img_089_*.png, etc.')
    parser.add_argument('--output', type=Path, required=True, help='output PDF path')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.pdf':
        parser.error('--output must end in .pdf')
    args.input_dir = args.input_dir.resolve()
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return args


args = parse_args()


def img(r,c):
    files = sorted(args.input_dir.glob(f'img_{rows[r]:03d}_*.png'))
    if len(files) != 6:
        raise ValueError(f'phase {rows[r]} requires exactly six task images, found {len(files)}')
    a=np.asarray(Image.open(files[c]).convert('RGB')); h=a.shape[0]; return a[int(0.16*h):int(0.94*h)]


tasks=['Hat','Towel','Mouse pad','Cardstock','Placemat','Hat (side view)']
tcol=['#C00000','#E6A800','#7DB842','#1FA8D8','#1F6FB8','#8E3FA8']
phases=['Grasp','Lift','Transport','Place']
W=7.16; m=0.02; bg=0.10; cg=0.02; rg=0.06; head=0.17
cw=(W-2*m-bg-6*cg)/8; ch=cw*0.8*0.78
H=head+3*ch+2*rg+0.02
fig=plt.figure(figsize=(W,H))
for r in range(3):
    for b in range(2):
        t=2*r+b
        x0=m+b*(4*cw+3*cg+bg)
        y=H-head-0.01-(r+1)*ch-r*rg
        for p in range(4):
            x=x0+p*(cw+cg)
            ax=fig.add_axes([x/W,y/H,cw/W,ch/H]); ax.imshow(img(p,t),interpolation='none',aspect='auto'); ax.set_axis_off()
            if r==0:
                fig.text((x+cw/2)/W,(H-head+0.02)/H,phases[p],ha='center',va='bottom',fontsize=8.5,fontweight='bold')
        # frame around block
        fig.patches.append(Rectangle(((x0-0.015)/W,(y-0.015)/H),(4*cw+3*cg+0.03)/W,(ch+0.03)/H,transform=fig.transFigure,fill=False,ec=tcol[t],lw=1.3))
        ax=fig.axes[-4]
        ax.text(0.03,0.95,tasks[t],transform=ax.transAxes,ha='left',va='top',fontsize=7.5,fontweight='bold',color='white',
                bbox=dict(boxstyle='square,pad=0.18',fc=tcol[t],ec='none'))
fig.savefig(args.output); fig.savefig(args.output.with_suffix('.png'),dpi=200)
print(W,H)
