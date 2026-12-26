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
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator
 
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
        'savefig.dpi': 600,   # only matters for PNG/TIFF; PDF/EPS text and lines are vector
    })
 
 
def save_figure(fig, path, formats=('pdf', 'png'), dpi=600):
    """Save `path` (extension ignored) as every format in `formats`.
    pdf  vector: sharp at any zoom; use this one in LaTeX (supports transparency)
    png  raster at `dpi` (600 = Springer's minimum for combination art)
    eps  vector, but cannot draw the shaded error bands (no transparency)"""
    import os
    root = os.path.splitext(path)[0]
    os.makedirs(os.path.dirname(root) or '.', exist_ok=True)
    plt.show()
    for ext in formats:
        fig.savefig(f'{root}.{ext}', dpi=dpi if ext in ('png', 'tif', 'tiff', 'jpg') else None)
 
 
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
 
 
def _baseline_map(algos, baseline):
    """{algo: baseline_algo}. `baseline` is one algorithm name (everything is compared
    to it) or a dict {algo: its own baseline}, e.g. chain -> unchained version."""
    if isinstance(baseline, dict):
        return dict(baseline)
    return {a: baseline for a in map(str, algos) if a != baseline}
 
 
def paired_values(df, col, baseline, kind='pct', instance=None):
    """One row per (algo, size[, matrix]) comparing `algo` with its baseline.
 
    kind='pct'   y = 100 * (algo - base) / base   (e.g. gap to optimal; 0 = equal)
    kind='ratio' y = log(algo / base)             (e.g. time; exp(y) = 'x times as long')
    With `instance` (a column identifying the matrix) the comparison is paired: each
    algorithm is compared with the baseline on the SAME matrix. Without it the means
    at each size are compared (one row per size, so no error bars)."""
    df = df.copy()
    df['algo'] = df['algo'].astype(str)
    bmap = _baseline_map(df['algo'].unique(), baseline)
    key = [instance, 'n'] if (instance and instance in df.columns) else ['n']
    parts = []
    for algo, base in bmap.items():
        a = df[df['algo'] == algo].groupby(key)[col].mean()
        b = df[df['algo'] == base].groupby(key)[col].mean()
        j = pd.concat([a.rename('a'), b.rename('b')], axis=1, join='inner').reset_index()
        if j.empty:
            continue
        j['y'] = (100 * (j['a'] - j['b']) / j['b']) if kind == 'pct' else np.log(j['a'] / j['b'])
        j['algo'], j['baseline'] = algo, base
        parts.append(j[['algo', 'baseline', 'n', 'y']])
    if not parts:
        return pd.DataFrame(columns=['algo', 'baseline', 'n', 'y'])
    return pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
 
 
def per_size_table(pairs, kind='pct'):
    """Mean (+- standard error) of the comparison at every size: the numbers behind
    the plotted lines. For kind='ratio' these are geometric means."""
    g = (pairs.groupby(['algo', 'baseline', 'n'])['y'].agg(['mean', 'std', 'count'])
              .reset_index())
    g['sem'] = g['std'] / np.sqrt(g['count'])
    f = (lambda v: v) if kind == 'pct' else np.exp
    g['value'] = f(g['mean'])
    g['lo'] = f(g['mean'] - g['sem'])
    g['hi'] = f(g['mean'] + g['sem'])
    return g[['algo', 'baseline', 'n', 'count', 'value', 'lo', 'hi', 'sem']]
 
 
def trend_summary(pairs, kind='pct', at=None):
    """How the comparison changes with size, one row per algorithm.
 
    value_first / value_last   mean comparison at the smallest / largest size
                               (or at the sizes closest to `at=(n0, n1)`)
    change                     last - first (percentage points), or last / first (fold)
    slope_per_10 (+ CI, p)     linear trend per +10 in size, fitted on all matrices
                               (percentage points per +10, or x-fold per +10 for ratios)
    The linear fit is a summary; check the plot before calling the growth 'linear'."""
    from scipy.stats import linregress, t as tdist
    f = (lambda v: v) if kind == 'pct' else np.exp
    rows = []
    for (algo, base), g in pairs.groupby(['algo', 'baseline']):
        m = g.groupby('n')['y'].mean()
        ns = m.index.to_numpy(dtype=float)
        if at is None:
            n0, n1 = ns.min(), ns.max()
        else:
            n0, n1 = (ns[np.argmin(np.abs(ns - v))] for v in at)
        y0, y1 = m[n0], m[n1]
        slope = lo = hi = p = np.nan
        if g['n'].nunique() >= 3 and len(g) >= 4:
            lr = linregress(g['n'].astype(float), g['y'])
            half = tdist.ppf(0.975, len(g) - 2) * lr.stderr
            slope, lo, hi, p = (lr.slope * 10, (lr.slope - half) * 10,
                                (lr.slope + half) * 10, lr.pvalue)
        rows.append(dict(algo=algo, baseline=base, n_first=n0, n_last=n1,
                         value_first=f(y0), value_last=f(y1),
                         change=(y1 - y0) if kind == 'pct' else np.exp(y1 - y0),
                         slope_per_10=f(slope) if kind != 'pct' else slope,
                         slope_lo=f(lo) if kind != 'pct' else lo,
                         slope_hi=f(hi) if kind != 'pct' else hi,
                         p=p, n_obs=len(g)))
    return pd.DataFrame(rows)
 
 
def trend_sentence(r, kind='pct'):
    """One line you can adapt for the paper."""
    head = f"{r['algo']} vs {r['baseline']}: "
    ci = (f", 95% CI [{r['slope_lo']:.2f}, {r['slope_hi']:.2f}], p={r['p']:.2g}"
          if np.isfinite(r['p']) else '')
    if kind == 'pct':
        tr = (f"; trend {r['slope_per_10']:+.2f} pp per +10 in size{ci}"
              if np.isfinite(r['p']) else '')
        return (head + f"{r['value_first']:+.1f}% at n={r['n_first']:g} -> "
                f"{r['value_last']:+.1f}% at n={r['n_last']:g} "
                f"({r['change']:+.1f} pp{tr})")
    tr = (f"; trend x{r['slope_per_10']:.2f} per +10 in size{ci}"
          if np.isfinite(r['p']) else '')
    return (head + f"{r['value_first']:.2f}x at n={r['n_first']:g} -> "
            f"{r['value_last']:.2f}x at n={r['n_last']:g} (x{r['change']:.2f}{tr})")
 
 
def compare_vs_size(df, col, baseline, kind='pct', instance=None, styles=None,
                    ax=None, s=111, band=True, ylabel=None, logy=None):
    """Plot each algorithm relative to its baseline against heatmap size.
 
    baseline  algorithm name (e.g. 'TSP_gurobi') or {algo: baseline} dict
    kind      'pct'   -> percentage difference, reference line at 0
              'ratio' -> how many times larger (log axis), reference line at 1
    Returns (ax, styles, pairs); `pairs` feeds per_size_table() / trend_summary()."""
    pairs = paired_values(df, col, baseline, kind, instance)
    tab = per_size_table(pairs, kind)
    ax = ax if ax is not None else plt.subplot(s)
    if styles is None:
        styles = make_styles(sorted(set(tab['algo']) | set(tab['baseline'])))
    logy = (kind == 'ratio') if logy is None else logy
 
    for algo in _legend_order(list(tab['algo'].unique()), REFERENCE_STYLES):
        g = tab[tab['algo'] == algo].sort_values('n')
        st = dict(styles[algo])
        ax.plot(g['n'], g['value'], label=algo, **st)
        if band and g['sem'].notna().any():
            ax.fill_between(g['n'], g['lo'], g['hi'], color=st['color'], alpha=0.15,
                            linewidth=0, zorder=st['zorder'] - 1)
 
    ref_y = 0 if kind == 'pct' else 1
    if isinstance(baseline, str) and baseline in styles:     # one common reference
        rs = {k: v for k, v in styles[baseline].items()
              if k not in ('marker', 'markersize')}
        ax.axhline(ref_y, **rs)
    else:                                                    # each has its own baseline
        ax.axhline(ref_y, color='black', linewidth=1.2, linestyle='--', zorder=2)
    if logy:
        ax.set_yscale('log')
        # label 0.2, 0.3, 0.5, 1, 2, 3, 5, 10 ... so narrow ranges (e.g. 1x-2x) stay readable
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 5)))
        fmt = FuncFormatter(lambda v, _: f'{v:g}')
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_formatter(fmt)
    ax.set_xlabel('Heatmap row size')
    ax.set_ylabel(ylabel or ('Difference (%)' if kind == 'pct' else 'Ratio (×)'))
    ax.grid(True, linewidth=0.4, alpha=0.5)
    return ax, styles, pairs
 
 
def gap_vs_size(df, col='NS4', ref='TSP_gurobi', instance=None, styles=None,
                band=None, ax=None, s=111, ylabel='Gap to optimal (%)'):
    """Kept for compatibility: gap to the optimal solver in percent."""
    ax, styles, _ = compare_vs_size(df, col, ref, 'pct', instance, styles, ax, s,
                                    band=bool(band), ylabel=ylabel)
    return ax, styles
 
 
def _pareto_front(points):
    """Indices of the points not beaten on BOTH axes (lower x and lower y), by x."""
    best, keep = np.inf, []
    for i in np.argsort([p[0] for p in points]):
        if points[i][1] < best:
            keep.append(i)
            best = points[i][1]
    return keep
 
 
def tm_vs_score(df, title='', only_small=False, only_common=False, out_dir='./Images',
                s=111, ax=None, styles=None, relative_to='TSP_gurobi', score_col='NS4',
                label='all', logx=True, skip=('BAE->Hclust',), show_title=False):
    """Time-vs-quality scatter: one point per algorithm (mean over the rows given).
 
    x   mean execution time (log axis); good = left
    y   gap to the optimal solver in % (mean score vs the mean score of `relative_to`);
        good = low. If `relative_to` is not in the data, the mean `score_col` is used.
    The grey line joins the algorithms nothing else beats in both time and score, so
    the trade-off is visible at a glance; the optimal solver is the black star.
 
    label   'frontier' (default): name only the algorithms on that line, the rest are
                identified by colour+marker in the shared legend (add_shared_legend)
            'all': name every point   |   None: no names (legend only)
            Names are placed by a fixed rule (right-hand points are labelled to their
            left, alternating above/below) so they do not overlap each other.
    only_common  keep only matrices on which EVERY algorithm was run, so means are
                comparable (otherwise algorithms run on small subsets look better)
    Returns (ax, styles, table); the table holds the numbers behind every point."""
    df = df.copy()
    df['algo'] = df['algo'].astype(str)
    df = df[~df['algo'].isin(skip)]
    if only_common:
        df['id'] = df['dir'].astype(str) + df['file_name'].astype(str)
        n_algos = df['algo'].nunique()
        df = df.groupby('id').filter(lambda g: g['algo'].nunique() == n_algos)
    if only_small:
        size_lim = df[df['algo'] == 'TSP_gurobi']['size'].max()
        df = df[df['size'] <= size_lim]
 
    tab = pd.DataFrame({'time': df.groupby('algo')['time'].mean(),
                        'score': df.groupby('algo')[score_col].mean(),
                        'n_rows': df.groupby('algo').size()})
    if relative_to in tab.index:
        ref = tab.loc[relative_to]
        tab['gap_pct'] = 100 * (tab['score'] - ref['score']) / ref['score']
        tab['time_ratio'] = tab['time'] / ref['time']
        ycol, ylabel = 'gap_pct', 'Gap to optimal (%)'
    else:
        ycol, ylabel = 'score', f'Mean {score_col} score'
 
    ax = ax if ax is not None else plt.subplot(s)
    if styles is None:
        styles = make_styles(sorted(tab.index))
 
    pts = list(zip(tab['time'], tab[ycol]))
    front = _pareto_front(pts)
    fx = [pts[i][0] for i in front]
    fy = [pts[i][1] for i in front]
    ax.plot(fx, fy, color='0.1', linewidth=1.0, zorder=1)      # trade-off frontier
 
    for algo, (x, y) in zip(tab.index, pts):
        st = styles[algo]
        if algo == relative_to:
            ax.scatter(x, y, marker='*', s=150, color='black', zorder=5)
        else:
            ax.scatter(x, y, s=42, color='black',
                       edgecolor='white', linewidth=0.6, zorder=3)
 
    if logx:
        ax.set_xscale('log')
    if ycol == 'gap_pct':
        ax.axhline(0, color='0.85', linewidth=0.8, zorder=0)
    ax.set_xlabel('Mean execution time (s)')
    ax.set_ylabel(ylabel)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.margins(x=0.12, y=0.12)
 
    if label:     # names: isolated left points beside the marker, crowded ones in a column
        names = [tab.index[i] for i in (front if label == 'frontier' else range(len(pts)))]
        x0, x1 = ax.get_xlim()
        frac = ((lambda v: (np.log(v) - np.log(x0)) / (np.log(x1) - np.log(x0))) if logx
                else (lambda v: (v - x0) / (x1 - x0)))
        side = [n for n in names if frac(tab.loc[n, 'time']) < 0.3]
        stack = sorted([n for n in names if n not in side],
                       key=lambda n: -tab.loc[n, ycol])        # top label -> top point
        for n in side:
            ax.annotate(n, (tab.loc[n, 'time'], tab.loc[n, ycol]), xytext=(6, 4),
                        textcoords='offset points', fontsize=12, zorder=6)
        step = 0.075
        top = 0.06 + step * (len(stack) - 1) + 0.02
        for k, n in enumerate(stack):
            ax.annotate(n, (tab.loc[n, 'time'], tab.loc[n, ycol]),
                        xytext=(0.50, top - step * k), textcoords='axes fraction',
                        ha='right', va='center', fontsize=10, zorder=6,
                        arrowprops=dict(arrowstyle='-', color='0.55', lw=0.5,
                                        relpos=(1.0, 0.5), shrinkA=2, shrinkB=4))
    if show_title:
        ax.set_title('Time vs score' + title)
    return ax, styles, tab
 
 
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
 