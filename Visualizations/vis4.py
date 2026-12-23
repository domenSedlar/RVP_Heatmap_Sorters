from Visualizations.vis import read, tm_vs_score
from Visualizations.plot_size_vs_col import (size_vs_col, gap_vs_size, make_styles, set_paper_style,
                              add_shared_legend, add_panel_letters)
from matplotlib import pyplot as plt
import os
import re
 
df = read()
 
long_categories = [
       'GTSP->Rand_Block_Swaps_Tries=500_Temp=0.0_Cooling=0.0_NumIter=1',
       'GTSP->Rand_Mirror_Tries=500_Temp=0.0_Cooling=0.0_NumIter=1',
       'GTSP->Rand_Swaps_Tries=500_Temp=0.0_Cooling=0.0_NumIter=1',
       'GTSP->TSP_LIN_TimeLim=30',
       'Hclust->Rand_Block_Swaps_Tries=500_Temp=0.0_Cooling=0.0_NumIter=1',
       'Hclust->Rand_Mirror_Tries=500_Temp=0.0_Cooling=0.0_NumIter=1',
       'Hclust->Rand_Swaps_Tries=500_Temp=0.0_Cooling=0.0_NumIter=1',
       'Rand_Block_Swaps_Tries=500_Temp=0.0_Cooling=0.0_NumIter=1',
       'Rand_Mirror_Tries=500_Temp=0.0_Cooling=0.0_NumIter=1',
       'Rand_Swaps_Tries=500_Temp=0.0_Cooling=0.0_NumIter=1',
       'TSP_LIN_TimeLim=30', 'TSP_LK_runs=10']
new_categories=[
       'GTSP->Rand_Block_Swaps',
       'GTSP->Rand_Mirror',
       'GTSP->Rand_Swaps',
       'GTSP->TSP_LIN',
       'Hclust->Rand_Block_Swaps',
       'Hclust->Rand_Mirror',
       'Hclust->Rand_Swaps',
       'Rand_Block_Swaps',
       'Rand_Mirror',
       'Rand_Swaps',
       'TSP_LIN', 'TSP_LK'
]
RENAME = dict(zip(long_categories, new_categories))
 
SCORE_COL = 'NS4'
# Column that identifies the matrix an algorithm was run on (same matrix -> same value
# for every algorithm). With it the gap to optimal is computed per matrix, which is much
# cleaner. Put its name here, e.g. 'matrix_id'; None = gap between the per-size means.
INSTANCE_COL = None
 
# Sized for the journal: 6.9 in is roughly the 174 mm full text width.
FIG_W = 6.9
 
 
def prepare(df):
    """Rename the algorithms once, as plain strings (not categories), on a copy."""
    df = df.copy()
    df['algo'] = df['algo'].astype(str).replace(RENAME)
    return df
 
 
def mk_size_vs_col(df):
    # tm_vs_score is the old scatter plot (Fig. 7). It still lives in Visualizations.vis;
    # it is left unchanged here, so it still needs bigger fonts / fewer leader lines.
    df = prepare(df)
 
    #df = df[df['algo'] != 'TSP_LIN']
    #df = df[df['algo'] != 'GTSP->TSP_LIN']
 
    df_rand = df[df['dataset']=='Random']
    df_gds = df[df['dataset']=='GDS_rand']
 
    tm_vs_score(df_rand, title=' on random dataset', s=121)
    tm_vs_score(df_gds, title=' on GDS dataset', s=122)
    plt.show()
 
 
good_algos = [
    "gurobi",
    "Hclust",
    "BEA",
    'TSP_LK',
#    "TSP_LIN",
]
 
 
def four_panel(df, out=None, ncol=3, band=None, logy_time=True):
    """2x2 grid: rows = Random / GDS, columns = execution time / gap to optimal (%).
    Same colours in every panel, one shared legend, panels labelled (a)-(d)."""
    set_paper_style()
    styles = make_styles(sorted(df['algo'].unique()))   # built once for all panels
    df_rand = df[df['dataset']=='Random']
    df_gds = df[df['dataset']=='GDS_rand']
 
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 5.4), sharex='col')
    size_vs_col(df_rand, 'time',    ax=axes[0, 0], styles=styles, band=band, logy=logy_time)
    gap_vs_size(df_rand, SCORE_COL, ax=axes[0, 1], styles=styles, instance=INSTANCE_COL, band='sem')
    size_vs_col(df_gds,  'time',    ax=axes[1, 0], styles=styles, band=band, logy=logy_time)
    gap_vs_size(df_gds,  SCORE_COL, ax=axes[1, 1], styles=styles, instance=INSTANCE_COL, band='sem')
    for ax in axes[0]:
        ax.set_xlabel('')            # x label only on the bottom row (sharex='col')
 
    fig.tight_layout()
    add_panel_letters(axes)
    add_shared_legend(fig, styles, ncol=ncol, y=0.0)
    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        fig.savefig(out)             # PDF: fonts embedded (see set_paper_style)
    else:
        plt.show()
    return fig
 
 
def mk_4plots(df, out='Plots/AlgoEval/Images/size_vs_simple_datasets.pdf'):
    pattern = "|".join(map(re.escape, good_algos))
    df = prepare(df)
    df = df[~df['algo'].str.contains('GTSP')]
    df = df[df["algo"].str.contains(pattern, na=False)]
    four_panel(df, out)
 
 
def mk_chain_plot(df, out='Plots/AlgoEval/Images/chains.pdf'):
    chain_algos = [
        'Hclust->Rand_Block_Swaps',
        'Hclust->Rand_Mirror',
        'Hclust->Rand_Swaps',
        'Hclust->TSP_gurobi',
    ]
 
    non_chains = [
        'Rand_Block_Swaps',
        'Rand_Mirror',
        'Rand_Swaps',
        'TSP_gurobi',
    ]
    df = prepare(df)
    df = df[~df['algo'].str.contains('GTSP')]
    pattern = "|".join(map(re.escape, chain_algos + non_chains + ['Hclust']))
    df = df[df["algo"].str.contains(pattern, na=False)]
 
    # The old linestyle_map is no longer needed: the style now comes from make_styles
    # (solid = chain, dashed = algorithm on its own, thick black = optimal solver).
    four_panel(df, out)
 
 
#mk_tabl1(df)
#mk_fig2(df)
#mk_fig3(df)
#mk_fig4(df)
mk_4plots(df)
mk_chain_plot(df)
 