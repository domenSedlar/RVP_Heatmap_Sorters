"""Readable size-vs-metric plots for the seriation paper.

Design choices (they follow the Springer Nature artwork rules):
  * no title inside the figure (the caption carries it), unless title=True
  * sans-serif text of 8-9 pt at *final* size, fonts embedded in PDF/EPS
  * colour-blind-safe palette AND different markers / line styles, so the plot
    still reads in black and white
  * encoding: colour+marker = the algorithm that produces the final ordering,
    solid line = chain (e.g. Hclust->Rand_Mirror), dashed = algorithm on its own,
    thick black line = the optimal solver (the reference everything is judged by)
  * one shared legend outside the axes instead of a box covering the data
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# Okabe-Ito based, without yellow (invisible on white)
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#6A3D9A']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X']

# name in the dataframe -> (colour, linestyle). Drawn thick, always on top.
REFERENCE_STYLES = {
    'TSP_gurobi': ('black', '-'),
    'TSP_LIN_TimeLim=30': ('0.45', '-'),
    'TSP_LIN': ('0.45', '-'),          # name after renaming the categories
}


def set_paper_style(base_size=8):
    """Call once before plotting. Create the figure at its final size in inches,
    e.g. plt.figure(figsize=(6.9, 3.2)) for a full-width, two-panel figure."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': base_size,
        'axes.labelsize': base_size + 1,
        'xtick.labelsize': base_size,
        'ytick.labelsize': base_size,
        'legend.fontsize': base_size,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,   # embed TrueType fonts (journal requirement)
        'ps.fonttype': 42,
        'savefig.bbox': 'tight',
    })


def make_styles(algos, reference=None):
    """Deterministic style per algorithm. Build it ONCE from all algorithms in the
    full dataframe and pass it to every panel, so an algorithm keeps the same
    colour in every subplot (the old per-panel palette did not guarantee that)."""
    reference = REFERENCE_STYLES if reference is None else reference
    algos = list(algos)
    last = lambda a: a.split('->')[-1].strip()
    bases = sorted({last(a) for a in algos if a not in reference})
    base_style = {b: (COLORS[i % len(COLORS)], MARKERS[i % len(MARKERS)])
                  for i, b in enumerate(bases)}
    styles = {}
    for a in algos:
        if a in reference:
            color, ls = reference[a]
            styles[a] = dict(color=color, linestyle=ls, linewidth=2.6,
                             marker=None, zorder=5)
        else:
            color, marker = base_style[last(a)]
            styles[a] = dict(color=color, marker=marker, markersize=3.5,
                             linestyle='-' if '->' in a else '--',
                             linewidth=1.4, zorder=3)
    return styles


def _legend_order(algos, reference):
    # optimal solvers first, then unchained algorithms, then chains
    return sorted(algos, key=lambda a: (a not in reference, '->' in a, a))


def add_shared_legend(fig, styles, algos=None, ncol=4, y=-0.02):
    """One legend for the whole figure, placed under all panels."""
    algos = _legend_order(styles if algos is None else algos, REFERENCE_STYLES)
    handles = [Line2D([], [], label=a, **{k: v for k, v in styles[a].items()
                                          if k != 'zorder'}) for a in algos]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, y),
               ncol=ncol, frameon=False, columnspacing=1.2, handlelength=2.4)


def size_vs_col(df, col='time', only_small=False, title_addon='', out_dir='./Images',
                s=111, linestyle_map=None, styles=None, title=False, band=None,
                logy=False, legend=None, legend_ncol=2, ax=None, ylabel=None):
    """Plot the mean of `col` against heatmap size for every algorithm.

    df            long dataframe with columns 'algo', 'n' (size) and `col`
                  (and 'size' if only_small=True, as before)
    styles        dict from make_styles(); built from df if omitted
    title         False (default): no title in the figure, put it in the caption
    band          None | 'std' | 'sem' -> shaded spread over the instances per size
    logy          log y-axis; recommended for 'time', which spans orders of magnitude
    legend        None (use add_shared_legend) | 'below' | 'inside'
    linestyle_map optional {algo: linestyle} overrides, as in the old version
    out_dir       kept for compatibility, unused (saving is up to the caller)
    Returns (ax, styles)."""
    df = df.copy()
    df['algo'] = df['algo'].astype(str)   # categorical 'algo' would create empty groups
    if only_small:
        size_lim = df[df['algo'] == 'TSP_gurobi']['size'].max()
        df = df[df['size'] <= size_lim]

    ax = ax if ax is not None else plt.subplot(s)

    stats = (df.groupby(['algo', 'n'], observed=True)[col].agg(['mean', 'std', 'count'])
               .reset_index().sort_values(['algo', 'n']))
    if styles is None:
        styles = make_styles(stats['algo'].unique())

    for algo in _legend_order(stats['algo'].unique(), REFERENCE_STYLES):
        g = stats[stats['algo'] == algo]
        style = dict(styles[algo])
        if linestyle_map and algo in linestyle_map:
            style['linestyle'] = linestyle_map[algo]
        ax.plot(g['n'], g['mean'], label=algo, **style)
        if band:
            spread = g['std'] if band == 'std' else g['std'] / np.sqrt(g['count'])
            ax.fill_between(g['n'], g['mean'] - spread, g['mean'] + spread,
                            color=style['color'], alpha=0.15, linewidth=0,
                            zorder=style['zorder'] - 1)

    ax.set_xlabel('Heatmap size (n × n)')
    ax.set_ylabel(ylabel or ('Execution time (s)' if col == 'time' else f'{col} score'))
    if logy:
        ax.set_yscale('log')
    if title:
        ax.set_title(('Execution time vs. size' if col == 'time'
                      else 'Score vs. size') + title_addon)
    ax.grid(True, linewidth=0.4, alpha=0.5)

    if legend == 'below':
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22),
                  ncol=legend_ncol, frameon=False)
    elif legend == 'inside':
        ax.legend(loc='upper left', frameon=True, framealpha=0.9)
    return ax, styles


def gap_vs_size(df, col='NS4', ref='TSP_gurobi', instance=None, styles=None,
                band=None, ax=None, s=111, ylabel='Gap to optimal (%)'):
    """Relative gap to the optimal solver, 100 * (score - optimal) / optimal.

    This is what shows whether heuristics stay close to optimal as size grows;
    plotting raw scores hides it because the score itself grows with size.

    instance  name of a column that identifies the matrix (e.g. 'matrix_id'). With it
              the gap is computed per matrix, against the optimum on THE SAME matrix,
              then averaged (a paired comparison; `band` then shows the standard
              error over matrices). Without it the gap is taken between the means at
              each size, which is rougher and has no error band.
    Returns (ax, styles)."""
    df = df.copy()
    df['algo'] = df['algo'].astype(str)
    ax = ax if ax is not None else plt.subplot(s)
    if styles is None:
        styles = make_styles(sorted(df['algo'].unique()))

    if instance is not None and instance in df.columns:
        key = [instance, 'n']
        opt = df[df['algo'] == ref].groupby(key)[col].mean().rename('opt')
        d = df[df['algo'] != ref].join(opt, on=key).dropna(subset=['opt'])
        d['gap'] = 100 * (d[col] - d['opt']) / d['opt']
        stats = (d.groupby(['algo', 'n'], observed=True)['gap']
                  .agg(['mean', 'std', 'count']).reset_index())
    else:
        m = df.groupby(['algo', 'n'], observed=True)[col].mean().unstack('algo')
        gap = 100 * (m.sub(m[ref], axis=0)).div(m[ref], axis=0).drop(columns=ref)
        stats = (gap.stack().rename('mean').reset_index()
                    .assign(std=np.nan, count=1))

    for algo in _legend_order([a for a in stats['algo'].unique()], REFERENCE_STYLES):
        g = stats[stats['algo'] == algo].sort_values('n')
        st = dict(styles[algo])
        ax.plot(g['n'], g['mean'], label=algo, **st)
        if band and g['std'].notna().any():
            spread = g['std'] if band == 'std' else g['std'] / np.sqrt(g['count'])
            ax.fill_between(g['n'], g['mean'] - spread, g['mean'] + spread,
                            color=st['color'], alpha=0.15, linewidth=0,
                            zorder=st['zorder'] - 1)
    # the optimal solver is the zero line by definition
    rs = dict(styles.get(ref, dict(color='black', linestyle='-', linewidth=2.6)))
    rs.pop('marker', None); rs.pop('markersize', None)
    ax.axhline(0, **rs)
    ax.set_xlabel('Heatmap size (n × n)')
    ax.set_ylabel(ylabel)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    return ax, styles


def add_panel_letters(axes, x=-0.14, y=1.04, size=10):
    """Label panels (a), (b), ... in reading order; describe them in the caption."""
    for ax, letter in zip(np.ravel(axes), 'abcdefgh'):
        ax.text(x, y, f'({letter})', transform=ax.transAxes, fontsize=size,
                fontweight='bold', va='bottom')


if __name__ == '__main__':
    # quick self-test with synthetic data -> demo.png
    import pandas as pd
    rng = np.random.default_rng(0)
    names = ['BEA', 'Hclust', 'TSP_LK', 'TSP_gurobi', 'Rand_Mirror', 'Rand_Swaps',
             'Hclust->Rand_Mirror', 'Hclust->Rand_Swaps', 'Hclust->TSP_gurobi']
    rows = []
    for a in names:
        for n in range(10, 101, 10):
            for _ in range(10):
                base = n * (1.0 + 0.04 * names.index(a)) ** 2
                rows.append(dict(algo=a, n=n, size=n,
                                 time=0.001 * n ** (1 + 0.3 * names.index(a) / 4)
                                 * rng.uniform(.7, 1.3),
                                 NS=base * 4 * rng.uniform(.97, 1.03)))
    data = pd.DataFrame(rows)

    set_paper_style()
    fig = plt.figure(figsize=(6.9, 3.0))
    styles = make_styles(data['algo'].unique())
    size_vs_col(data, 'time', s=121, styles=styles, logy=True, band='sem')
    size_vs_col(data, 'NS', s=122, styles=styles, band='sem')
    fig.tight_layout()
    add_shared_legend(fig, styles, ncol=3, y=0.0)
    fig.savefig('demo.png', dpi=200)