"""Single-column redraw of the end-to-end failure-detection figure (values recovered from the original vector PDF)."""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
with src.open(encoding="utf-8") as stream:
    D = json.load(stream)
mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
    'pdf.fonttype': 42, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'legend.frameon': False, 'axes.edgecolor': '#272727', 'text.color': '#272727', 'axes.labelcolor': '#272727',
    'xtick.color': '#272727', 'ytick.color': '#272727'})
ACC, ACC_DK, REF, NRM = '#B64342', '#8A2E2D', '#7884B4', '#A8A8A8'
MM = 1 / 25.4
modes = ['Distance\ndrift', 'Transverse\ninconsistency', 'High-frequency\njitter']
annot = {'a': (1, 0.97), 'b': (1, 0.44), 'c': (1, 0.77)}
ylab = {'d': 'Axial residual (%)', 'e': 'Twist residual (1/m)', 'f': r'HF energy ($10^{-5}$)'}
lv = np.arange(4)

fig, axr = plt.subplots(1, 6, figsize=(182 * MM, 50 * MM))
fig.subplots_adjust(left=0.058, right=0.995, top=0.70, bottom=0.185, wspace=0.62)
axs = np.array([[axr[0], axr[3]], [axr[1], axr[4]], [axr[2], axr[5]]])
rng = np.random.default_rng(7)
for r, (pa, ps) in enumerate(zip('abc', 'def')):
    ax = axs[r, 0]; A = D['auc'][pa]
    v = np.round(np.minimum(A['vision'], 1), 2); m = np.round(np.minimum(A['mesh'], 1), 2)
    vci = np.minimum(np.array(A['vci'], float), 1); mci = np.minimum(np.array(A['mci'], float), 1)
    ax.errorbar(lv - 0.07, m, yerr=[m - mci[:, 0], mci[:, 1] - m], color=REF, lw=0.8, ls=(0, (3, 1.5)),
                marker='s', ms=3.2, mfc='white', mec=REF, mew=0.8, capsize=1.6, elinewidth=0.6)
    ax.errorbar(lv + 0.07, v, yerr=[v - vci[:, 0], vci[:, 1] - v], color=ACC, lw=1.0, marker='o', ms=3.2,
                mec='white', mew=0.4, capsize=1.6, elinewidth=0.6)
    L, val = annot[pa]
    ax.text(L + 0.15, val - (0.10 if val > 0.9 else 0.02), f'{val:.2f}', fontsize=6.3, color=ACC_DK, va='top')
    ax.set_ylim(0, 1.08); ax.set_yticks([0, 0.5, 1.0]); ax.set_xticks(lv); ax.set_xlim(-0.4, 3.4)
    ax.set_ylabel('AUC'); ax.set_title(modes[r], pad=3)
    ax.grid(axis='y', color='#e6e6e6', lw=0.5); ax.set_axisbelow(True)
    ax.text(-0.42, 1.08, '(' + pa + ')', transform=ax.transAxes, fontsize=8, fontweight='bold')
    ax2 = axs[r, 1]; S = D['scat'][ps]
    for L in range(4):
        for kind, off, fc, ec in (('normal', -0.18, 'white', NRM), ('eval', 0.18, ACC, 'white')):
            y = np.array(S[kind][L]); x = L + off + rng.uniform(-0.06, 0.06, len(y))
            q1, med, q3 = np.percentile(y, [25, 50, 75])
            ax2.add_patch(plt.Rectangle((L + off - 0.12, q1), 0.24, q3 - q1, fc=(ACC if kind == 'eval' else NRM),
                                        alpha=0.18, lw=0, zorder=1))
            ax2.plot([L + off - 0.12, L + off + 0.12], [med, med], color=(ACC_DK if kind == 'eval' else '#606060'), lw=0.8, zorder=2)
            ax2.scatter(x, y, s=5, facecolor=fc, edgecolor=ec if kind == 'normal' else 'white', lw=0.4 if kind == 'normal' else 0.2, zorder=3)
    if ps == 'f':
        ax2.set_yscale('log'); ax2.set_yticks([1, 3, 10, 30]); ax2.set_yticklabels(['1', '3', '10', '30'])
        ax2.minorticks_off()
    else:
        ax2.set_ylim(bottom=0)
    ax2.set_xticks(lv); ax2.set_xlim(-0.5, 3.5); ax2.set_ylabel(ylab[ps], fontsize=7, labelpad=1)
    ax2.grid(axis='y', color='#e6e6e6', lw=0.5); ax2.set_axisbelow(True)
    ax2.set_title(modes[r], pad=3)
    ax2.text(-0.5, 1.08, '(' + ps + ')', transform=ax2.transAxes, fontsize=8, fontweight='bold')
for ax in axr: ax.set_xlabel('Perturbation level')
h1 = [Line2D([], [], color=ACC, marker='o', ms=3.2, lw=1.0, mec='white', mew=0.4, label='Vision estimate'),
      Line2D([], [], color=REF, marker='s', ms=3.2, lw=0.8, ls=(0, (3, 1.5)), mfc='white', mec=REF, label='Mesh-point reference')]
h2 = [Line2D([], [], ls='', marker='o', ms=3, mfc='white', mec=NRM, label='Normal episodes'),
      Line2D([], [], ls='', marker='o', ms=3, mfc=ACC, mec='white', label='Perturbed episodes')]
fig.legend(handles=h1, loc='upper left', bbox_to_anchor=(0.04, 1.0), ncol=2, handlelength=1.6, columnspacing=1.2)
fig.legend(handles=h2, loc='upper left', bbox_to_anchor=(0.54, 1.0), ncol=2, handlelength=0.8, columnspacing=1.2)
fig.canvas.draw()
fig.savefig(f'{out}/fig_e2e_detection_auc_wide.pdf'); fig.savefig(f'{out}/fig_e2e_detection_auc_wide.png', dpi=300)
print('ok')
