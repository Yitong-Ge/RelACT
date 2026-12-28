"""Redraw of the phase-variance, attribution and data-efficiency figures."""
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
    'svg.fonttype': 'none', 'pdf.fonttype': 42,
    'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False,
    'axes.edgecolor': '#272727', 'text.color': '#272727', 'axes.labelcolor': '#272727',
    'xtick.color': '#272727', 'ytick.color': '#272727'})
# restrained palette: blue-grey neutral family for baselines, one red accent for RelAct / relative
ACC, ACC_DK = '#B64342', '#8A2E2D'
B_DARK, B_MID, B_SOFT = '#484878', '#7884B4', '#B4C0E4'
N_LIGHT, N_MID, N_DARK = '#D8D8D8', '#A8A8A8', '#606060'
MM = 1 / 25.4

def label(ax, s, dx=-0.30, dy=1.08):
    ax.text(dx, dy, '(' + s + ')', transform=ax.transAxes, fontsize=7.5, fontweight='bold', va='bottom', ha='left')

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

# merged analysis figure
raw = {'alpha': [14.6, 18.5, 16.2, 15.6], 'theta': [0.8, 1.0, 1.2, 0.9], 'hfer': [6.9, 7.7, 8.9, 10.6]}
succ = np.array([22, 20, 21, 21])
M = np.array([[100 * (raw[m][i] / raw[m][0] - 1) for m in ('alpha', 'theta', 'hfer')] for i in (1, 2, 3)])
cmap = LinearSegmentedColormap.from_list('acc', ['#FBF0EE', '#F6CFCB', '#E9A6A1', '#CF6E69', ACC, '#6E1F1E'])
N = np.array([30, 40, 50])
data = {'ACT': [3, 9, 19], 'ACT+TE': [4, 9, 20], 'InterACT': [6, 11, 21], 'RelAct': [8, 13, 22]}
col = {'ACT': B_SOFT, 'ACT+TE': B_MID, 'InterACT': B_DARK, 'RelAct': ACC}
mk = {'ACT': 's', 'ACT+TE': '^', 'InterACT': 'D', 'RelAct': 'o'}
fig, (ax, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(182 * MM, 47 * MM), gridspec_kw={'width_ratios': [1.35, 0.95, 1.25, 0.9]})
fig.subplots_adjust(left=0.075, right=0.99, top=0.80, bottom=0.21, wspace=0.42)
im = ax.imshow(M, cmap=cmap, vmin=0, vmax=60, aspect='auto')
for i in range(3):
    for j in range(3):
        val = int(np.floor(round(M[i, j], 6) + 0.5))
        top = M[i, j] == M[:, j].max()
        ax.text(j, i, f'+{val}%', ha='center', va='center', fontsize=6.5,
                color='white' if M[i, j] > 45 else '#272727', fontweight='bold' if top else 'normal')
ax.set_xticks(range(3)); ax.set_xticklabels([r'Axial $|\alpha|$', r'Twist $|\theta|$', 'HFER'])
ax.set_yticks(range(3)); ax.set_yticklabels(['w/o RPR', 'w/o BAF', 'w/o TSR'])
ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
for s in ax.spines.values(): s.set_visible(False)
for p in (0.5, 1.5): ax.axvline(p, color='white', lw=1.2); ax.axhline(p, color='white', lw=1.2)
ax.set_xlabel('Increase over full RelAct', labelpad=3, color=N_DARK)
label(ax, 'a', dx=-0.36, dy=1.13)
lo, hi = wilson(succ, 25); sr = 100 * succ / 25
ax2.axvspan(lo[0], hi[0], color=ACC, alpha=0.10, lw=0)
ax2.axvline(sr[0], color=ACC, lw=0.9)
ax2.text(sr[0], -0.62, f'Full {sr[0]:.0f}%', ha='center', va='bottom', fontsize=6.3, color=ACC_DK)
for k in range(1, 4):
    y = k - 1
    ax2.plot([lo[k], hi[k]], [y, y], color=B_MID, lw=1.0, solid_capstyle='round')
    ax2.scatter([sr[k]], [y], s=14, color=B_DARK, edgecolor='white', lw=0.6, zorder=3)
ax2.set_ylim(2.5, -0.5); ax2.set_yticks([]); ax2.spines['left'].set_visible(False)
ax2.set_xlim(55, 100); ax2.set_xticks([60, 80, 100]); ax2.set_xlabel('Success rate (%)')
label(ax2, 'b', dx=-0.05, dy=1.13)
for m in ['ACT', 'ACT+TE', 'InterACT', 'RelAct']:
    k = np.array(data[m]); s = 100 * k / 25; lo, hi = wilson(k, 25)
    if m == 'RelAct': ax3.fill_between(N, lo, hi, color=ACC, alpha=0.12, lw=0)
    ax3.plot(N, s, color=col[m], lw=1.4 if m == 'RelAct' else 0.9, zorder=3 if m == 'RelAct' else 2)
    ax3.scatter(N, s, s=12 if m == 'RelAct' else 9, marker=mk[m], color=col[m], edgecolor='white', lw=0.4,
               zorder=4 if m == 'RelAct' else 3, label=m)
ax3.legend(loc='upper left', handlelength=0.8, handletextpad=0.3, labelspacing=0.2, borderaxespad=0.1)
ax3.set_xticks(N); ax3.set_xlim(27, 53); ax3.set_ylim(0, 100)
ax3.set_xlabel('Training demonstrations $N$'); ax3.set_ylabel('Success rate (%)')
label(ax3, 'c', dx=-0.30, dy=1.02)
off = {'ACT': -1.8, 'ACT+TE': 0, 'InterACT': 1.8}
for m in ['ACT', 'ACT+TE', 'InterACT']:
    gap = 100 * (np.array(data['RelAct']) - np.array(data[m])) / 25
    ax4.vlines(N + off[m], 0, gap, color=col[m], lw=0.9)
    ax4.scatter(N + off[m], gap, s=12, marker=mk[m], color=col[m], edgecolor='white', lw=0.4, zorder=3)
ax4.set_xticks(N); ax4.set_xlim(25, 55); ax4.set_ylim(0, 24)
ax4.set_xlabel('$N$'); ax4.set_ylabel('RelAct margin (pp)')
label(ax4, 'd', dx=-0.40, dy=1.02)
fig.canvas.draw()
fig.savefig(f'{out}/fig_analysis.pdf'); fig.savefig(f'{out}/fig_analysis.png', dpi=300)
print('ok')
