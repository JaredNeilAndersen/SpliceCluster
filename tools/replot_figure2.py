"""Redraw the selected original Figure 2 solution. SC_SOLUTION points at its folder."""
# Cell 1
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch, Rectangle, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import gaussian_filter
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from IPython.display import display

import os
SOURCE_SOLUTION_DIR = Path(os.environ["SC_SOLUTION"])
PAIR_ID = 'protected_same_hvg__nn15__r0p75__s0__t3_target0p05'
OUTPUT_DIR = Path(os.environ.get("SC_FIGURE_OUT", "results/study/Figure2"))
VERIFY_SELECTED_RESULT = True
REFERENCE_KEY = 'bulk_labels'
MIN_REFERENCE_CELLS = 100
EXCLUDE_FROM_COMPARISON = {'CD4+/CD45RO+ Memory', 'CD4+/CD45RA+/CD25- Naive T'}
NAIVE_LABEL = 'CD8+/CD45RA+ Naive Cytotoxic'
TREG_LABEL = 'CD4+/CD25 T Reg'
SEED = 0
POINT_SIZE = 2.0
POINT_ALPHA = .85
BORDER_GRID = 420
BORDER_SIGMA = 1.4
BORDER_DENSITY_FLOOR = .025
BORDER_WIDTH = .65
FIGURE_DPI = 450
EXPORT_FORMATS = ['pdf', 'png', 'svg']
METRIC_COLOR_STYLES = ['population', 'blue_orange']
METHOD_COLORS = {'Scanpy':'#FF7F0E', 'SpliceCluster':'#1F77B4'}
EXPORT_FIXED_LAYOUT = True
UNKNOWN_TOKENS = {'unknown','unk','unassigned','na','n/a','none','other','misc','','nan','null','-'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
    'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})

POPULATION_COLORS = {
    'CD56+ NK': '#D62728',
    'CD19+ B': '#1F77B4',
    'CD14+ Monocyte': '#FF7F0E',
    'Dendritic': '#9467BD',
    'CD34+': '#17BECF',
    'CD8+ Cytotoxic T': '#8C564B',
    'CD8+/CD45RA+ Naive Cytotoxic': '#E377C2',
    'CD4+/CD25 T Reg': '#2CA02C',
    'CD4+/CD45RO+ Memory': '#BCBD22',
    'CD4+/CD45RA+/CD25- Naive T': '#00A6A6',
    'CD4+ T Helper2': '#F2C14E',
    'Unknown': '#BDBDBD',
    'Mixed / unresolved': '#525252',
    'Unassigned': '#8C8C8C',
}

SHORT_LABELS = {
    'CD19+ B': 'CD19+ B', 'CD34+': 'CD34+', 'CD14+ Monocyte': 'CD14+ monocyte',
    'CD8+ Cytotoxic T': 'CD8+ cytotoxic T',
    'CD8+/CD45RA+ Naive Cytotoxic': 'CD8+/CD45RA+ naive cytotoxic',
    'CD4+/CD25 T Reg': 'CD4+/CD25 T Reg',
    'CD4+/CD45RO+ Memory': 'CD4+/CD45RO+ memory',
    'CD4+/CD45RA+/CD25- Naive T': 'CD4+/CD45RA+/CD25− naive T',
}

# Cell 2
csv_path = SOURCE_SOLUTION_DIR / 'cell_assignments_and_coordinates.csv.gz'
annotation_path = SOURCE_SOLUTION_DIR / 'figure2_annotations_only.h5ad'
if csv_path.is_file():
    cells = pd.read_csv(csv_path, index_col=0,
        dtype={'scanpy_cluster':str,'splicecluster_cluster':str,REFERENCE_KEY:str})
elif annotation_path.is_file():
    import anndata as ad
    cells = ad.read_h5ad(annotation_path).obs.copy()
else:
    raise FileNotFoundError(f'Find the selected solution folder at {SOURCE_SOLUTION_DIR}. '
        'It should contain cell_assignments_and_coordinates.csv.gz or figure2_annotations_only.h5ad.')
if not cells.index.is_unique:
    raise ValueError('Cell IDs must be unique to trace exact reassignment.')
required = [REFERENCE_KEY,'scanpy_cluster','splicecluster_cluster',
            'scanpy_umap1','scanpy_umap2','splicecluster_umap1','splicecluster_umap2']
missing = set(required)-set(cells.columns)
if missing:
    raise KeyError(f'Missing saved annotation columns: {missing}')
for key in ['scanpy_cluster','splicecluster_cluster']:
    if cells[key].isna().any():
        raise ValueError(f'Missing assignments in {key}.')
    cells[key] = cells[key].astype(str)
REFERENCE = cells[REFERENCE_KEY].astype('string').fillna('').str.strip().to_numpy(dtype=str)
KNOWN = ~pd.Series(REFERENCE).str.lower().isin(UNKNOWN_TOKENS).to_numpy()
reference_counts = pd.Series(REFERENCE[KNOWN]).value_counts()
plot_order = ['CD19+ B','CD34+','CD14+ Monocyte','Dendritic','CD56+ NK',
             'CD8+ Cytotoxic T',NAIVE_LABEL,TREG_LABEL]
FIGURE_TYPES = [p for p in plot_order if reference_counts.get(p,0)>=MIN_REFERENCE_CELLS
                and p not in EXCLUDE_FROM_COMPARISON]
TCELL_TYPES = [p for p in FIGURE_TYPES if p.startswith(('CD4','CD8'))]
OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
TABLE_DIR = OUTPUT_DIR / 'tables'
TABLE_DIR.mkdir(exist_ok=True)
parameters_path = SOURCE_SOLUTION_DIR / 'parameters_and_metrics.json'
PAIR = json.loads(parameters_path.read_text()) if parameters_path.is_file() else dict(
    pair_id=PAIR_ID,family='protected_same_hvg',n_neighbors=15,resolution=.75,t=3.,target=.05,leiden_seed=0)
print('Saved result:', SOURCE_SOLUTION_DIR)
print('Cells:',len(cells),'| known references:',int(KNOWN.sum()))
print('Figure populations:',FIGURE_TYPES)

# Cell 4
def natural_key(value):
    return [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', str(value))]

def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)

def evaluate_labels(labels, reference=REFERENCE, known=KNOWN):
    labels = np.asarray(labels, dtype=str)
    reference = np.asarray(reference, dtype=str)
    known = np.asarray(known, dtype=bool)
    if labels.shape != reference.shape or known.shape != labels.shape:
        raise ValueError('Label/reference shape mismatch.')
    y, z = reference[known], labels[known]
    if len(y) < 2:
        raise ValueError('Not enough reference labels to evaluate.')
    populations = sorted(np.unique(y).tolist())
    clusters = sorted(np.unique(labels).tolist(), key=natural_key)
    mapping, rows = {}, []
    for c in clusters:
        member = labels == c
        n_all, n_known = int(member.sum()), int((member & known).sum())
        counts = pd.Series(reference[member & known]).value_counts()
        if n_known:
            # Stable tie rule: count descending, then population name.
            ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            p, n_majority = str(ordered[0][0]), int(ordered[0][1])
            purity = n_majority / n_known
            binary_ari = adjusted_rand_score(y == p, z == c)
            recall = n_majority / int((y == p).sum())
        else:
            p, n_majority, purity, binary_ari, recall = 'Unknown', 0, np.nan, np.nan, np.nan
        mapping[c] = p
        rows.append(dict(cluster=c, majority_label=p, n_cells=n_all, n_known=n_known,
            known_fraction=n_known/n_all, majority_count=n_majority,
            cluster_purity=purity, purity_all_cells=n_majority/n_all,
            cluster_ari_1vr=binary_ari, majority_label_recall=recall))
    cluster_table = pd.DataFrame(rows)
    predicted = np.array([mapping[c] for c in labels], dtype=str)
    population_rows, representative_rows = [], []
    for p in populations:
        truth = y == p
        call = predicted[known] == p
        tp = int((truth & call).sum())
        precision = tp / int(call.sum()) if call.any() else 0.0
        recall = tp / int(truth.sum())
        population_rows.append(dict(cell_type=p, support=int(truth.sum()),
            purity=precision, recall=recall,
            ari_1vr=adjusted_rand_score(truth, call), n_predicted=int(call.sum())))
        candidates = cluster_table.loc[cluster_table.majority_label.eq(p)].copy()
        if candidates.empty:
            representative_rows.append(dict(cell_type=p, cluster=None,
                cluster_purity=np.nan, cluster_ari_1vr=np.nan, n_cells=0,
                n_known=0, majority_count=0, majority_label_recall=np.nan))
        else:
            best = candidates.sort_values(['cluster_ari_1vr', 'majority_count'],
                ascending=[False, False], kind='stable').iloc[0]
            representative_rows.append(dict(cell_type=p, **{k: best[k] for k in
                ['cluster', 'cluster_purity', 'cluster_ari_1vr', 'n_cells',
                 'n_known', 'majority_count', 'majority_label_recall']}))
    population_table = pd.DataFrame(population_rows)
    representative_table = pd.DataFrame(representative_rows)
    focus = population_table.loc[population_table.cell_type.isin(FIGURE_TYPES)]
    tcells = population_table.loc[population_table.cell_type.isin(TCELL_TYPES)]
    global_metrics = dict(global_ari=adjusted_rand_score(y, z),
        global_nmi=normalized_mutual_info_score(y, z),
        weighted_purity=cluster_table.majority_count.sum()/len(y),
        n_clusters=len(clusters), min_cluster_size=int(cluster_table.n_cells.min()),
        macro_population_ari=float(population_table.ari_1vr.mean()),
        focus_ari=float(focus.ari_1vr.mean()) if len(focus) else np.nan,
        tcell_ari=float(tcells.ari_1vr.mean()) if len(tcells) else np.nan)
    representatives_shown = representative_table.set_index('cell_type').reindex(FIGURE_TYPES)
    global_metrics.update(
        figure_cluster_ari=float(representatives_shown.cluster_ari_1vr.fillna(0).mean()),
        figure_cluster_purity=float(representatives_shown.cluster_purity.fillna(0).mean()),
        resolved_figure_types=int(representatives_shown['cluster'].notna().sum()))
    return global_metrics, cluster_table, population_table, representative_table, mapping

# Cell 5
baseline_labels = cells.scanpy_cluster.to_numpy(dtype=str)
projected_labels = cells.splicecluster_cluster.to_numpy(dtype=str)
baseline = evaluate_labels(baseline_labels)
projected = evaluate_labels(projected_labels)
if VERIFY_SELECTED_RESULT:
    if not (abs(baseline[0]['global_ari']-.337)<.001 and
            abs(projected[0]['global_ari']-.390)<.001):
        raise ValueError('This annotation file does not match the selected 0.337 → 0.390 pair.')
    if len(cells)!=65878 or int(KNOWN.sum())!=54744:
        raise ValueError('The saved cell universe differs from the completed result.')
for name,evaluated in [('Scanpy',baseline),('SpliceCluster',projected)]:
    for suffix,frame in [('per_cluster',evaluated[1]),('population_unions',evaluated[2]),
                          ('representatives',evaluated[3])]:
        frame.to_csv(TABLE_DIR / f'{name}_{suffix}.csv',index=False)
global_metrics = pd.DataFrame([dict(method=m,**data[0]) for m,data in
                              [('Scanpy',baseline),('SpliceCluster',projected)]])
global_metrics.to_csv(TABLE_DIR / 'global_metrics.csv',index=False)
display(global_metrics[['method','global_ari','weighted_purity','n_clusters']].round(4))
display(pd.DataFrame({'cell_type':FIGURE_TYPES,'n_reference':[reference_counts[p] for p in FIGURE_TYPES]}))

# Cell 6
def border_fields(xy, labels):
    xy, labels = np.asarray(xy), np.asarray(labels, dtype=str)
    communities = sorted(np.unique(labels).tolist(), key=natural_key)
    low, high = xy.min(axis=0), xy.max(axis=0)
    pad = np.maximum((high-low)*.07, .01)
    low, high = low-pad, high+pad
    # A sparse pilot needs coarser bins than the full 68k-cell object.
    grid_size = min(BORDER_GRID, max(64, int(np.sqrt(len(xy))*1.6)))
    x_edges = np.linspace(low[0], high[0], grid_size+1)
    y_edges = np.linspace(low[1], high[1], grid_size+1)
    densities = []
    for c in communities:
        points = xy[labels == c]
        hist, _, _ = np.histogram2d(points[:, 1], points[:, 0], bins=(y_edges, x_edges))
        densities.append(gaussian_filter(hist.astype(np.float32), BORDER_SIGMA))
    densities = np.stack(densities)
    support = densities.sum(axis=0) >= BORDER_DENSITY_FLOOR
    winner = densities.argmax(axis=0)
    winner[~support] = -1
    x = (x_edges[:-1] + x_edges[1:])/2
    y = (y_edges[:-1] + y_edges[1:])/2
    return x, y, winner, communities

def draw_borders(ax, fields):
    x, y, winner, communities = fields
    for i, _ in enumerate(communities):
        region = gaussian_filter((winner == i).astype(np.float32), .65)
        if not region.any():
            continue
        contour = ax.contour(x, y, region, levels=[.5], colors='black',
            linewidths=BORDER_WIDTH, alpha=.90, zorder=3)
        effects = [pe.Stroke(linewidth=BORDER_WIDTH+1.0, foreground='white', alpha=.8),
                   pe.Normal()]
        # Matplotlib >=3.8 treats a ContourSet as one Collection.
        if hasattr(contour, 'set_path_effects'):
            contour.set_path_effects(effects)
        else:
            for collection in contour.collections:
                collection.set_path_effects(effects)

def cluster_position(xy):
    center = np.median(xy, axis=0)
    return xy[np.argmin(np.sum((xy-center)**2, axis=1))]

def draw_umap(ax, xy, labels, mapping, metrics, title, fields):
    populations = np.array([mapping[c] for c in labels], dtype=str)
    order = np.random.default_rng(SEED).permutation(len(labels))
    colors = [POPULATION_COLORS.get(p, POPULATION_COLORS['Mixed / unresolved'])
              for p in populations[order]]
    ax.scatter(xy[order, 0], xy[order, 1], s=POINT_SIZE, c=colors,
               alpha=POINT_ALPHA, linewidths=0, rasterized=True, zorder=1)
    draw_borders(ax, fields)
    for c in sorted(np.unique(labels).tolist(), key=natural_key):
        x, y = cluster_position(xy[labels == c])
        ax.text(x, y, str(c), ha='center', va='center', fontsize=8.0, color='#151515',
                path_effects=[pe.Stroke(linewidth=2.2, foreground='white'), pe.Normal()], zorder=5)
    ax.set_title(title, fontsize=12, pad=24)
    ax.text(.5, 1.015, f'ARI {metrics["global_ari"]:.3f}  |  purity '
        f'{metrics["weighted_purity"]:.3f}  |  {metrics["n_clusters"]} communities',
        transform=ax.transAxes, ha='center', va='bottom', fontsize=9)
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal', adjustable='datalim')
    for spine in ax.spines.values():
        spine.set_visible(False)

def rect(bounds, position):
    x, y, w, h = bounds
    a, b, c, d = position
    return [x+a*w, y+b*h, c*w, d*h]

def add_umap_panels(fig, payload, bounds=(0, 0, 1, 1), fixed_layout=False):
    base, projected = payload['baseline'], payload['splicecluster']
    xy_base = payload['xy_baseline']
    xy_sc = xy_base if fixed_layout else payload['xy_splicecluster']
    base_fields = payload['border_baseline']
    sc_fields = payload['border_sc_fixed'] if fixed_layout else payload['border_splicecluster']
    ax0 = fig.add_axes(rect(bounds, [.035, .13, .315, .70]))
    ax1 = fig.add_axes(rect(bounds, [.39, .13, .315, .70]))
    draw_umap(ax0, xy_base, payload['baseline_labels'], base[4], base[0], 'Scanpy baseline', base_fields)
    title = f'SpliceCluster (t={payload["pair"]["t"]:g})'
    draw_umap(ax1, xy_sc, payload['splicecluster_labels'], projected[4], projected[0], title, sc_fields)
    legend = fig.add_axes(rect(bounds, [.735, .12, .26, .75]))
    legend.axis('off')
    used = set(base[4].values()) | set(projected[4].values())
    handles = [Patch(facecolor=color, edgecolor='none', label=p)
               for p, color in POPULATION_COLORS.items() if p in used]
    legend.legend(handles=handles, title='Community majority population', loc='center left',
                  frameon=False, fontsize=8.1, title_fontsize=9,
                  handlelength=1.15, labelspacing=.85)
    if fixed_layout:
        legend.text(0, .02, 'Both partitions on the baseline UMAP', fontsize=8,
                    transform=legend.transAxes, color='#444444')
    return ax0, ax1

def representative_values(payload):
    b = payload['baseline'][3].set_index('cell_type').reindex(FIGURE_TYPES)
    s = payload['splicecluster'][3].set_index('cell_type').reindex(FIGURE_TYPES)
    # Labels contain cell types only; exact community IDs remain in the CSV.
    tick_labels = [SHORT_LABELS.get(p, p) for p in FIGURE_TYPES]
    return b, s, tick_labels

def metric_bars(ax, b, s, column, title, tick_labels=None, color_style='population'):
    y = np.arange(len(FIGURE_TYPES))
    h = .32
    if color_style == 'population':
        base_colors = sc_colors = [POPULATION_COLORS[p] for p in FIGURE_TYPES]
        base_alpha, sc_alpha, hatch = .33, .97, '///'
    elif color_style == 'blue_orange':
        base_colors, sc_colors = METHOD_COLORS['Scanpy'], METHOD_COLORS['SpliceCluster']
        base_alpha, sc_alpha, hatch = .95, .98, None
    else:
        raise ValueError(color_style)
    bvalues = b[column].to_numpy(dtype=float)
    svalues = s[column].to_numpy(dtype=float)
    ax.barh(y-h/2, np.nan_to_num(bvalues, nan=0.0), height=h, color=base_colors,
            alpha=base_alpha, edgecolor='#444444', linewidth=.45, hatch=hatch)
    ax.barh(y+h/2, np.nan_to_num(svalues, nan=0.0), height=h, color=sc_colors,
            alpha=sc_alpha, edgecolor='#333333', linewidth=.45)
    finite = np.concatenate([bvalues[np.isfinite(bvalues)], svalues[np.isfinite(svalues)]])
    lower = min(0.0, float(finite.min())-.04) if finite.size else 0.0
    if column == 'cluster_ari_1vr':
        lower = min(-.025, lower)
    ax.set_xlim(lower, 1.07)
    for values, offset in [(bvalues, -h/2), (svalues, h/2)]:
        for i, value in enumerate(values):
            label = f'{value:.3f}' if np.isfinite(value) else '—'
            xpos, ha = (value+.015, 'left') if np.isfinite(value) else (.015, 'left')
            if xpos > .96:
                xpos, ha = value-.015, 'right'
            ax.text(xpos, y[i]+offset, label, fontsize=7.4, va='center', ha=ha, color='#161616')
    ax.set_yticks(y)
    ax.set_yticklabels(tick_labels if tick_labels is not None else ['']*len(y), fontsize=8.8)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xlabel('Purity' if column == 'cluster_purity' else 'ARI (cluster vs population, one versus rest)')
    ax.xaxis.grid(True, alpha=.2, linestyle=':')
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.spines['left'].set_visible(False)
    if lower < 0:
        ax.axvline(0, color='#999999', linewidth=.6)

def add_metric_panels(fig, payload, bounds=(0, 0, 1, 1), color_style='population'):
    b, s, tick_labels = representative_values(payload)
    ax0 = fig.add_axes(rect(bounds, [.225, .17, .32, .67]))
    ax1 = fig.add_axes(rect(bounds, [.625, .17, .32, .67]))
    metric_bars(ax0, b, s, 'cluster_purity', 'Cluster purity', tick_labels, color_style)
    metric_bars(ax1, b, s, 'cluster_ari_1vr', 'Cluster ARI (one versus rest)', color_style=color_style)
    if color_style == 'population':
        handles = [Patch(facecolor='#DDDDDD', edgecolor='#444444', hatch='///', label='Scanpy'),
                   Patch(facecolor='#555555', edgecolor='#333333', label='SpliceCluster')]
    else:
        handles = [Patch(facecolor=METHOD_COLORS[m], edgecolor='#444444', label=m)
                   for m in ['Scanpy', 'SpliceCluster']]
    legend_ax = fig.add_axes(rect(bounds, [.32, .01, .60, .07]))
    legend_ax.axis('off')
    legend_ax.legend(handles=handles, ncol=2, loc='center', frameon=False, fontsize=9)
    unresolved = b.cluster_purity.isna().any() or s.cluster_purity.isna().any()
    if unresolved:
        fig.text(*rect(bounds, [.225, .10, 0, 0])[:2], '— no majority cluster for this reference type',
                 fontsize=7.6, color='#555555')
    return ax0, ax1

def save_figure(fig, stem):
    for extension in EXPORT_FORMATS:
        fig.savefig(Path(stem).with_suffix('.'+extension), dpi=FIGURE_DPI,
                    facecolor='white', bbox_inches='tight', pad_inches=.12)

# Cell 7
xy_base = cells[['scanpy_umap1','scanpy_umap2']].to_numpy(dtype=np.float32)
xy_sc = cells[['splicecluster_umap1','splicecluster_umap2']].to_numpy(dtype=np.float32)
payload = dict(pair=PAIR,baseline_labels=baseline_labels,splicecluster_labels=projected_labels,
    baseline=baseline,splicecluster=projected,xy_baseline=xy_base,xy_splicecluster=xy_sc)
payload['border_baseline'] = border_fields(xy_base,baseline_labels)
payload['border_splicecluster'] = border_fields(xy_sc,projected_labels)
payload['border_sc_fixed'] = border_fields(xy_base,projected_labels)
b,s,_ = representative_values(payload)
plotted = b.add_prefix('scanpy_').join(s.add_prefix('splicecluster_'))
plotted.rename_axis('cell_type').to_csv(TABLE_DIR / 'Figure2b_plotted_values_exact.csv')
a = plt.figure(figsize=(16,5.8))
add_umap_panels(a,payload)
a.text(.01,.94,'a',fontsize=19,weight='bold')
save_figure(a,OUTPUT_DIR/'Figure2a_selected')
plt.close(a)
for style in METRIC_COLOR_STYLES:
    suffix = '' if style=='population' else '_blue_orange'
    fig = plt.figure(figsize=(16,6.2))
    add_metric_panels(fig,payload,color_style=style)
    fig.text(.01,.94,'b',fontsize=19,weight='bold')
    save_figure(fig,OUTPUT_DIR/('Figure2b_selected'+suffix))
    plt.close(fig)
    fig = plt.figure(figsize=(16,12))
    add_umap_panels(fig,payload,bounds=(0,.5,1,.5))
    add_metric_panels(fig,payload,bounds=(0,0,1,.5),color_style=style)
    fig.text(.01,.965,'a',fontsize=20,weight='bold')
    fig.text(.01,.465,'b',fontsize=20,weight='bold')
    save_figure(fig,OUTPUT_DIR/('Figure2ab_selected'+suffix))
    display(fig)
    plt.close(fig)
if EXPORT_FIXED_LAYOUT:
    fig = plt.figure(figsize=(16,5.8))
    add_umap_panels(fig,payload,fixed_layout=True)
    save_figure(fig,OUTPUT_DIR/'Figure2a_fixed_baseline_layout')
    plt.close(fig)

# Cell 9
def distribution_double_bar(population):
    selected = REFERENCE==population
    total = int(selected.sum())
    fig,axes = plt.subplots(1,2,figsize=(13,4.8),sharey=True)
    frames = []
    for ax,method,labels in zip(axes,['Scanpy','SpliceCluster'],[baseline_labels,projected_labels]):
        values = pd.Series(labels[selected]).value_counts().sort_values(ascending=False,kind='stable')
        fractions = values/total
        ax.bar(np.arange(len(values)),fractions,color=METHOD_COLORS[method],edgecolor='#333333',linewidth=.4)
        ax.set_xticks(np.arange(len(values)))
        ax.set_xticklabels(values.index,rotation=60,fontsize=8)
        ax.set_title(method)
        ax.set_xlabel('Cluster (ranked by reference-population fraction)')
        ax.yaxis.grid(alpha=.2,linestyle=':');ax.set_axisbelow(True)
        for c,count in values.items():
            frames.append(dict(cell_type=population,method=method,cluster=str(c),
                               n_reference_cells=int(count),fraction=float(count/total)))
    axes[0].set_ylabel('Fraction of all reference cells of this type')
    fig.suptitle(population+f'  |  n={total:,}',fontsize=12)
    fig.subplots_adjust(left=.08,right=.98,bottom=.23,top=.82,wspace=.14)
    return fig,pd.DataFrame(frames)


def flow_matrix(mask):
    frame = pd.crosstab(cells.loc[mask,'scanpy_cluster'],cells.loc[mask,'splicecluster_cluster'])
    frame.index = frame.index.astype(str);frame.columns = frame.columns.astype(str)
    return frame


def cluster_order(labels,mapping):
    palette_order={p:i for i,p in enumerate(POPULATION_COLORS)}
    counts=pd.Series(labels).value_counts()
    return sorted(counts.index,key=lambda c:(palette_order.get(mapping[str(c)],99),-counts[c],natural_key(c)))


def flow_double_bar(mask,title):
    matrix=flow_matrix(mask)
    total=int(matrix.to_numpy().sum())
    left_order=[c for c in cluster_order(baseline_labels,baseline[4]) if c in matrix.index]
    right_order=[c for c in cluster_order(projected_labels,projected[4]) if c in matrix.columns]
    matrix=matrix.reindex(index=left_order,columns=right_order,fill_value=0)
    gap=.009
    scale=(1-gap*(max(len(left_order),len(right_order))-1))/total
    def segments(counts):
        result={};cursor=0.
        for c,n in counts.items():
            result[c]=(cursor,cursor+n*scale);cursor+=n*scale+gap
        return result
    left=segments(matrix.sum(axis=1));right=segments(matrix.sum(axis=0))
    lcursor={c:lo for c,(lo,hi) in left.items()}
    rcursor={c:lo for c,(lo,hi) in right.items()}
    fig,ax=plt.subplots(figsize=(12,8.5))
    x0,x1=.31,.69
    for c in left_order:
        for d in right_order:
            n=int(matrix.loc[c,d])
            if not n:continue
            a,b=lcursor[c],rcursor[d];height=n*scale
            vertices=[(x0,a),(x0+.16,a),(x1-.16,b),(x1,b),(x1,b+height),
                      (x1-.16,b+height),(x0+.16,a+height),(x0,a+height),(x0,a)]
            codes=[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,
                   MplPath.LINETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.CLOSEPOLY]
            color=POPULATION_COLORS.get(baseline[4][c],'#BDBDBD')
            ax.add_patch(PathPatch(MplPath(vertices,codes),facecolor=color,edgecolor='none',alpha=.42,zorder=1))
            lcursor[c]+=height;rcursor[d]+=height
    def draw_nodes(nodes,mapping,x,width,label_x,ha):
        mids=[(lo+hi)/2 for lo,hi in nodes.values()]
        placed=np.array(mids,dtype=float)
        for i in range(1,len(placed)):placed[i]=max(placed[i],placed[i-1]+.027)
        if len(placed) and placed[-1]>.995:
            placed-=placed[-1]-.995
            for i in range(len(placed)-2,-1,-1):placed[i]=min(placed[i],placed[i+1]-.027)
        for (c,(lo,hi)),ymid,ylabel in zip(nodes.items(),mids,placed):
            color=POPULATION_COLORS.get(mapping[c],'#BDBDBD')
            ax.add_patch(Rectangle((x,lo),width,hi-lo,facecolor=color,edgecolor='#222222',linewidth=.5,zorder=3))
            n=round((hi-lo)/scale)
            ax.text(label_x,ylabel,f'c{c}  ({n:,})',ha=ha,va='center',fontsize=8)
            edge=x if ha=='right' else x+width
            ax.plot([edge,label_x+(.006 if ha=='right' else -.006)],[ymid,ylabel],color='#777777',lw=.4)
    draw_nodes(left,baseline[4],.23,.08,.215,'right')
    draw_nodes(right,projected[4],.69,.08,.785,'left')
    ax.text(.27,1.045,'Scanpy',ha='center',fontsize=12)
    ax.text(.73,1.045,'SpliceCluster',ha='center',fontsize=12)
    ax.set_xlim(0,1);ax.set_ylim(-.02,1.08);ax.axis('off')
    used=set(baseline[4][c] for c in left_order)|set(projected[4][c] for c in right_order)
    handles=[Patch(facecolor=color,label=p) for p,color in POPULATION_COLORS.items() if p in used]
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(.5,.015))
    fig.suptitle(title+f'  |  {total:,} cells',fontsize=13,y=.97)
    fig.subplots_adjust(bottom=.20,top=.88,left=.04,right=.96)
    return fig,matrix


distribution_frames=[]
with PdfPages(OUTPUT_DIR/'cluster_distribution_double_bars_all_displayed_types.pdf') as pages:
    for population in FIGURE_TYPES:
        fig,frame=distribution_double_bar(population)
        distribution_frames.append(frame)
        pages.savefig(fig,bbox_inches='tight',facecolor='white')
        if population in [NAIVE_LABEL,TREG_LABEL]:
            tag='naive_cytotoxic' if population==NAIVE_LABEL else 'Treg'
            save_figure(fig,OUTPUT_DIR/f'Figure2c_double_bar_{tag}')
            display(fig)
        plt.close(fig)
pd.concat(distribution_frames,ignore_index=True).to_csv(TABLE_DIR/'reference_cells_by_cluster.csv',index=False)
for name,mask,title in [
    ('all_cells',np.ones(len(cells),dtype=bool),'Cell reassignment between the saved clusterings'),
    ('naive_cytotoxic',REFERENCE==NAIVE_LABEL,'Naive cytotoxic reference cells: cluster reassignment'),
    ('Treg',REFERENCE==TREG_LABEL,'Regulatory T reference cells: cluster reassignment')]:
    fig,matrix=flow_double_bar(mask,title)
    matrix.to_csv(TABLE_DIR/f'cluster_flow_{name}_counts.csv')
    matrix.div(matrix.sum(axis=1),axis=0).to_csv(TABLE_DIR/f'cluster_flow_{name}_row_fractions.csv')
    save_figure(fig,OUTPUT_DIR/f'Figure2d_two_bar_cell_flow_{name}')
    display(fig);plt.close(fig)

# Cell 11
def naive_representative_audit():
    target=(REFERENCE==NAIVE_LABEL)&KNOWN
    n_target=int(target.sum());rows=[];members={}
    for method,labels,evaluated in [('Scanpy',baseline_labels,baseline),('SpliceCluster',projected_labels,projected)]:
        rep=evaluated[3].set_index('cell_type').loc[NAIVE_LABEL]
        if pd.isna(rep['cluster']):raise ValueError(f'{method} has no naive-cytotoxic majority community.')
        c=str(rep['cluster']);member=labels==c;members[method]=member
        tp=int((member&target).sum());fp=int((member&KNOWN&~target).sum())
        fn=n_target-tp;tn=int((~member&KNOWN&~target).sum())
        precision=tp/(tp+fp);recall=tp/n_target
        rows.append(dict(method=method,representative_cluster=c,TP=tp,FP=fp,FN=fn,TN=tn,
            n_all=int(member.sum()),n_unknown=int((member&~KNOWN).sum()),n_target_reference=n_target,
            purity=precision,recall=recall,F1=2*precision*recall/(precision+recall),
            ari_1vr=adjusted_rand_score(target[KNOWN],member[KNOWN])))
    audit=pd.DataFrame(rows).set_index('method')
    recruited=target&~members['Scanpy']&members['SpliceCluster']
    departed=target&members['Scanpy']&~members['SpliceCluster']
    movement=pd.DataFrame([dict(reference_population=NAIVE_LABEL,
        retained=int((target&members['Scanpy']&members['SpliceCluster']).sum()),
        recruited=int(recruited.sum()),departed=int(departed.sum()),
        outside_both=int((target&~members['Scanpy']&~members['SpliceCluster']).sum()))])
    origins=cells.loc[members['SpliceCluster'],['scanpy_cluster',REFERENCE_KEY]].copy()
    origins.groupby(['scanpy_cluster',REFERENCE_KEY],dropna=False).size().rename('n_cells').reset_index().to_csv(
        TABLE_DIR/'naive_projected_representative_origins.csv',index=False)
    all_clusters=[]
    for method,labels in [('Scanpy',baseline_labels),('SpliceCluster',projected_labels)]:
        for c in sorted(np.unique(labels),key=natural_key):
            member=labels==c;n_known=int((member&KNOWN).sum());count=int((member&target).sum())
            all_clusters.append(dict(method=method,cluster=c,n_naive=count,n_known=n_known,
                naive_fraction=count/n_known if n_known else np.nan,
                naive_recovery=count/n_target,ari_1vr=adjusted_rand_score(target[KNOWN],member[KNOWN])))
    pd.DataFrame(all_clusters).to_csv(TABLE_DIR/'naive_metrics_for_every_cluster.csv',index=False)
    audit.to_csv(TABLE_DIR/'naive_purity_recovery_audit.csv')
    movement.to_csv(TABLE_DIR/'naive_representative_recruitment_counts.csv',index=False)
    union=pd.concat([ev[2].loc[ev[2].cell_type.eq(NAIVE_LABEL)].assign(method=m)
        for m,ev in [('Scanpy',baseline),('SpliceCluster',projected)]],ignore_index=True)
    union.to_csv(TABLE_DIR/'naive_population_union_metrics.csv',index=False)
    return audit,movement,members


audit,movement,naive_members=naive_representative_audit()
display(audit.round(4));display(movement)
fig,axes=plt.subplots(1,3,figsize=(12,4))
for ax,col,title in zip(axes,['purity','recall','ari_1vr'],['Purity','Reference-population recovery','One-versus-rest ARI']):
    values=audit.loc[['Scanpy','SpliceCluster'],col]
    ax.bar(['Scanpy','SpliceCluster'],values,color=[METHOD_COLORS[m] for m in values.index],edgecolor='#333333',linewidth=.5)
    ax.set_ylim(min(0,float(values.min())-.03),1.08);ax.set_title(title,fontsize=11)
    for x,value in enumerate(values):ax.text(x,value+.025,f'{value:.3f}',ha='center',fontsize=10)
    ax.yaxis.grid(alpha=.2,linestyle=':');ax.set_axisbelow(True)
fig.suptitle('Naive cytotoxic reference population: purity and recovery',fontsize=13)
fig.tight_layout(rect=[0,0,1,.9]);save_figure(fig,OUTPUT_DIR/'Figure2e_naive_purity_recovery_ARI')
display(fig);plt.close(fig)

fig,ax=plt.subplots(figsize=(6,5))
positions=np.arange(2);methods=['Scanpy','SpliceCluster']
tp=audit.loc[methods,'TP'].to_numpy();fp=audit.loc[methods,'FP'].to_numpy()
ax.bar(positions,tp,color=POPULATION_COLORS[NAIVE_LABEL],edgecolor='#333333',label='Naive cytotoxic reference')
ax.bar(positions,fp,bottom=tp,color='#BDBDBD',edgecolor='#333333',label='Other known reference labels')
for i,m in enumerate(methods):
    ax.text(i,tp[i]+fp[i]+.025*max(tp+fp),f'purity {audit.loc[m,"purity"]:.3f}\nrecovery {audit.loc[m,"recall"]:.3f}',ha='center',fontsize=9)
ax.set_xticks(positions);ax.set_xticklabels(methods);ax.set_ylabel('Known-reference cells in representative community')
ax.set_ylim(0,max(tp+fp)*1.23);ax.legend(frameon=False,fontsize=8,loc='upper left')
fig.tight_layout();save_figure(fig,OUTPUT_DIR/'Figure2e_naive_representative_double_bar_counts')
display(fig);plt.close(fig)

# Cell 12
# Cell 14
# Translate cluster membership into majority cell-type assignments.
before = cells["scanpy_cluster"].astype(str).map(baseline[4])
after = cells["splicecluster_cluster"].astype(str).map(projected[4])

if before.isna().any() or after.isna().any():
    raise ValueError("A cluster is missing from its majority-label mapping.")

# Match the population ordering in your example.
population_order = [
    population
    for population in POPULATION_COLORS
    if population in FIGURE_TYPES
]

rows = []
for population in population_order:
    was_assigned = before.eq(population)
    now_assigned = after.eq(population)

    gained = int((~was_assigned & now_assigned).sum())
    lost = int((was_assigned & ~now_assigned).sum())
    retained = int((was_assigned & now_assigned).sum())

    rows.append({
        "cell_type": population,
        "before": int(was_assigned.sum()),
        "after": int(now_assigned.sum()),
        "retained": retained,
        "gained": gained,
        "lost": lost,
        "net_change": gained - lost,
    })

gains_losses = pd.DataFrame(rows).set_index("cell_type")
gains_losses.to_csv(TABLE_DIR / "cell_type_assignment_gains_losses.csv")

fig, ax = plt.subplots(figsize=(12, 6))
y = np.arange(len(gains_losses))
colors = [POPULATION_COLORS[p] for p in gains_losses.index]

# Outlined losses, extending left from zero.
ax.barh(
    y,
    -gains_losses["lost"].to_numpy(),
    height=0.72,
    facecolor="none",
    edgecolor=colors,
    linewidth=1.5,
)

# Filled gains, extending right from zero.
ax.barh(
    y,
    gains_losses["gained"].to_numpy(),
    height=0.72,
    color=colors,
    edgecolor=colors,
    linewidth=0.6,
    alpha=0.95,
)

ax.axvline(0, color="#444444", linewidth=1)
ax.set_yticks(y)
ax.set_yticklabels([
    SHORT_LABELS.get(p, p) for p in gains_losses.index
])
ax.invert_yaxis()

ax.set_xlim(
    -1.12 * max(1, gains_losses["lost"].max()),
     1.12 * max(1, gains_losses["gained"].max()),
)
ax.set_xlabel("Cells gained (right) or removed (left)")
ax.set_title("Cell-type assignment gains and losses after SpliceCluster")
ax.grid(False)

for side in ["top", "right"]:
    ax.spines[side].set_visible(False)

fig.subplots_adjust(left=0.34, right=0.98, bottom=0.16, top=0.90)

save_figure(fig, OUTPUT_DIR / "Figure2c_assignment_gains_losses")
display(fig)
plt.close(fig)

display(gains_losses)
# Cell 15
from matplotlib.legend import Legend
from matplotlib.patches import FancyBboxPatch

def remove_sankey_white_boxes(fig):
    fig.patch.set_facecolor("white")

    for ax in fig.axes:
        ax.patch.set_visible(False)

    for legend in fig.findobj(match=Legend):
        legend.set_frame_on(False)

    # Preserve colored nodes and ribbons; hide white rectangular overlays.
    for patch in fig.findobj(
        match=lambda artist: isinstance(
            artist, (Rectangle, FancyBboxPatch)
        )
    ):
        if patch is fig.patch:
            continue
        rgba = patch.get_facecolor()
        if rgba[3] > 0 and np.allclose(
            rgba[:3], [1, 1, 1], atol=0.02
        ):
            patch.set_visible(False)

    return fig


for name, mask, title in [
    (
        "all_cells",
        np.ones(len(cells), dtype=bool),
        "Cell reassignment between clusterings",
    ),
    (
        "naive_cytotoxic",
        REFERENCE == NAIVE_LABEL,
        "Naive cytotoxic reference cells: cluster reassignment",
    ),
    (
        "Treg",
        REFERENCE == TREG_LABEL,
        "Regulatory T reference cells: cluster reassignment",
    ),
]:
    fig, _ = flow_double_bar(mask, title)
    remove_sankey_white_boxes(fig)
    save_figure(fig, OUTPUT_DIR / f"Figure2d_two_bar_cell_flow_{name}")
    display(fig)
    plt.close(fig)
# Cell 16
