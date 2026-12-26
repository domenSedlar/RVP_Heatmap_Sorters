
from Heuristics.hclust import Hclust, hclust_with_olo_return_ordering
from Heuristics.bae import BAE
from Heuristics.rand_swap import rand_swaps, rand_block_swaps, randomly_mirror, RandomSorter
from Heuristics.tsp_heur import TSP_LK

from Heuristics.real_bae import real_BAE as BEA
from matplotlib import pyplot as plt
import numpy as np
import random

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
 
 
def ser_example(left, right, lab_left, lab_right, cmap='RdYlBu_r', out=None,
                figsize=(6.6, 4.0)):
    """Two heatmaps side by side, each with its tissue-label strip directly below it.
 
    left / right        2-D arrays (genes x samples): unordered / ordered
    lab_left / lab_right  1 x samples (or 1-D) arrays: 0 = normal, 1 = tumor
    The colour scale is shared by both heatmaps; state it in the caption (no colorbar).
    All columns of the grid are shared, so every strip is exactly as wide as the
    heatmap above it (aspect='auto' stops imshow from forcing square pixels)."""
    NORMAL, TUMOR = '#d9d9d9', '#5e3c99'                    # light grey, deep purple
    lab_cmap = ListedColormap([NORMAL, TUMOR])             # purple contrasts with the red-blue map
    vmin = min(np.nanmin(left), np.nanmin(right))
    vmax = max(np.nanmax(left), np.nanmax(right))          # same colour scale in both
 
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[30, 1], hspace=0.06, wspace=0.08)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    ax_lab = [fig.add_subplot(gs[1, 0], sharex=ax[0]),
              fig.add_subplot(gs[1, 1], sharex=ax[1])]
 
    for a, al, data, lab in zip(ax, ax_lab, (left, right), (lab_left, lab_right)):
        im = a.imshow(data, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax,
                      interpolation='nearest')
        al.imshow(np.atleast_2d(lab), aspect='auto', cmap=lab_cmap, vmin=0, vmax=1,
                  interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        al.set_xticks([]); al.set_yticks([])
        for sp in a.spines.values(): sp.set_visible(False)
        for sp in al.spines.values(): sp.set_visible(False)
        al.set_xlabel('Samples')
    ax[0].set_ylabel('Genes')
    ax_lab[0].set_ylabel('Tissue', rotation=0, ha='right', va='center')
    fig.legend(handles=[Patch(color=NORMAL, label='Normal'),
                        Patch(color=TUMOR, label='Tumor')],
               loc='lower center', ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    if out:
        fig.savefig(out, bbox_inches='tight')
    return fig


with open("Data/I2000/data.txt") as f:
    content = f.read()

with open("Data/I2000/poz_neg_lables.txt") as f:
    ys = f.read()

ys = ys.strip().split('\n')
ys = list(map(float, ys))
y = np.array([[1 if x < 0 else 0 for x in ys]])
raw_rows = content.strip().split('\n\n')

data = []
for row in raw_rows[:200]:
    if row.strip():
        values = list(map(float, row.split()))
        data.append(values)
        
data = np.array(data)

H = data.copy()
bea = BEA()
rows, cols = hclust_with_olo_return_ordering(H)

c = list(range(len(ys)))
random.shuffle(c)
c = np.array(c)
print(c)

ser_example(data[:,c], H[rows][:,cols], y[:,c], y[:, cols])
plt.show()