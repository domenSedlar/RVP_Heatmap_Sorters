from Visualizations.vis import read
from Visualizations.plot_size_vs_col import (tm_vs_score, compare_vs_size, per_size_table, trend_summary,
                              trend_sentence, make_styles, set_paper_style,
                              add_shared_legend, add_panel_letters, save_figure)
from matplotlib import pyplot as plt
import pandas as pd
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
 
SCORE_COL = 'NS4'      # lower is better
OPTIMAL = 'TSP_gurobi'
 
# Column that identifies the matrix an algorithm was run on (the same value for every
# algorithm on that matrix). With it every comparison is paired (algorithm vs baseline
# on the same matrix) and the plots/CIs are much cleaner. None = compare per-size means.
INSTANCE_COL = None
 
# Datasets: value of df['dataset'] -> name used in the stats output
DATASETS = [('Random', 'Random'), ('GDS_rand', 'GDS')]
 
# Sizes to quote as "from n=... to n=..." in the sentences. None = smallest and largest
# size available for each algorithm; or e.g. (30, 80) for the nearest available sizes.
QUOTE_SIZES = None
 
STATS_DIR = 'Plots/AlgoEval/Stats'
# Formats written next to each other ('pdf' is vector and the one to use in LaTeX).
# Add 'eps' only if the journal insists on it: EPS cannot draw the shaded error bands.
FORMATS = ('pdf', 'png')
DPI = 600              # for the PNG
FIG_W = 6.9            # inches, roughly the 174 mm full text width
 
 
def prepare(df):
    """Rename the algorithms once, as plain strings (not categories), on a copy."""
    df = df.copy()
    df['algo'] = df['algo'].astype(str).replace(RENAME)
    df['n'] = df['row_size']
    return df
 
 
def mk_size_vs_col(df, out='Plots/AlgoEval/Images/time_vs_score', only_common=False):
    """Time-vs-quality scatter (Fig. 7): random (a) and GDS (b), same colours/markers,
    one shared legend. The numbers behind the points go to STATS_DIR/time_vs_score.csv.
    only_common=True keeps only matrices on which every algorithm was run (needs the
    columns 'dir' and 'file_name'); use it if some algorithm ran on a subset only."""
    df = prepare(df)
 
    df = df[df['algo'] != 'TSP_LIN']
    df = df[df['algo'] != 'GTSP->TSP_LIN']
 
    set_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.4))
    tabs = []
    for ax, (ds_key, ds_name) in zip(axes, DATASETS):
        d = df[df['dataset'] == ds_key]
        _, _, tab = tm_vs_score(d, ax=ax, relative_to=OPTIMAL,
                                score_col=SCORE_COL, only_common=only_common)
        tabs.append(tab.assign(dataset=ds_name))
    fig.tight_layout()
    add_panel_letters(axes)
    if out:
        save_figure(fig, out, formats=FORMATS, dpi=DPI)
    else:
        plt.show()
    os.makedirs(STATS_DIR, exist_ok=True)
    result = pd.concat(tabs)
    result.to_csv(f'{STATS_DIR}/time_vs_score.csv')
    print(result.round(3))
    
    return fig
 
 
good_algos = [
    "gurobi",
    "Hclust",
    "BEA",
    'TSP_LK',
]
 
 
def comparison_figure(df, baseline, tag, out, time_label, score_label):
    """2x2 figure: rows = Random / GDS, columns = time / score, each algorithm shown
    relative to its baseline. Also writes the numbers behind it to STATS_DIR:
 
        <tag>_per_size.csv   value (+- standard error) at every size
        <tag>_summary.csv    first -> last size, change, linear trend with 95% CI
        <tag>_sentences.txt  the same, as one readable line per algorithm
    """
    set_paper_style()
    styles = make_styles(sorted(df['algo'].unique()))     # same colours in every panel
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 5.4), sharex='col')
    metrics = [('time', 'ratio', time_label), (SCORE_COL, 'pct', score_label)]
 
    tables, summaries, sentences, plotted = [], [], [], set()
    for r, (ds_key, ds_name) in enumerate(DATASETS):
        d = df[df['dataset'] == ds_key]
        for c, (col, kind, label) in enumerate(metrics):
            _, _, pairs = compare_vs_size(d, col, baseline, kind, INSTANCE_COL, styles,
                                          ax=axes[r, c], ylabel=label)
            plotted |= set(pairs['algo'])
            metric = 'time' if col == 'time' else 'score'
            tab = per_size_table(pairs, kind).assign(dataset=ds_name, metric=metric)
            summ = trend_summary(pairs, kind, at=QUOTE_SIZES).assign(
                dataset=ds_name, metric=metric)
            tables.append(tab)
            summaries.append(summ)
            sentences.append(f'\n[{ds_name} / {metric}]')
            sentences += [trend_sentence(row, kind) for _, row in summ.iterrows()]
    for ax in axes[0]:
        ax.set_xlabel('')                 # x label only on the bottom row (sharex='col')
 
    fig.tight_layout()
    add_panel_letters(axes)
    add_shared_legend(fig, styles, algos=sorted(plotted), ncol=3, y=0.0)
    if out:
        save_figure(fig, out, formats=FORMATS, dpi=DPI)   # PDF = vector, PNG = 600 dpi
    else:
        plt.show()
 
    os.makedirs(STATS_DIR, exist_ok=True)
    pd.concat(tables).to_csv(f'{STATS_DIR}/{tag}_per_size.csv', index=False)
    pd.concat(summaries).to_csv(f'{STATS_DIR}/{tag}_summary.csv', index=False)
    text = '\n'.join(sentences).strip() + '\n'
    with open(f'{STATS_DIR}/{tag}_sentences.txt', 'w') as fh:
        fh.write(text)
    print(text)
    return fig
 
 
def mk_4plots(df, out='Plots/AlgoEval/Images/vs_optimal.pdf'):
    """Every algorithm compared with the optimal solver (TSP_gurobi):
    time as 'x times as long as optimal', score as the gap to optimal in %."""
    pattern = "|".join(map(re.escape, good_algos))
    df = prepare(df)
    df = df[~df['algo'].str.contains('GTSP')]
    df = df[df["algo"].str.contains(pattern, na=False)]
    return comparison_figure(
        df, OPTIMAL, 'vs_optimal', out,
        time_label='Time relative to optimal (×)',
        score_label='Gap to optimal (%)')
 
 
def mk_chain_plot(df, out='Plots/AlgoEval/Images/chains_vs_unchained.pdf'):
    """Every chain compared with its own unchained version (the algorithm after '->'):
    time as 'x times as long as unchained', score as the % change (negative = the
    chain finds a better, i.e. lower, NS score)."""
    chains = [
        'Hclust->Rand_Block_Swaps',
        'Hclust->Rand_Mirror',
        'Hclust->Rand_Swaps',
        'Hclust->TSP_gurobi',
    ]
    baseline = {c: c.split('->')[-1] for c in chains}      # chain -> unchained version
    df = prepare(df)
    df = df[df['algo'].isin(chains + list(baseline.values()))]
    return comparison_figure(
        df, baseline, 'chains_vs_unchained', out,
        time_label='Time, chain / unchained (×)',
        score_label='Score change vs. unchained (%)')
 
 
#mk_tabl1(df)
#mk_fig2(df)
#mk_fig3(df)
#mk_fig4(df)
#mk_size_vs_col(df)
mk_chain_plot(df)
mk_4plots(df)
 