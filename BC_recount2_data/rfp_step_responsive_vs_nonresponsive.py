# -*- coding: utf-8 -*-
"""
RFP -> bin1-1 step in MYT1L-responsive elements: Responsive immediate (RIS) vs Responsive late (RLS).
==================================================================================================

basic_response_analysis.py tests the six GFP-sorted bins only (RFP excluded), so an element whose
whole response is complete by the first MYT1L-positive bin (bin1-1) is flat across the bins and is
never called.  Before 2026-10-07 this script compared the bin-called families against everything
else ("Responsive fail"), which mixed truly non-responsive elements with these immediately
saturated responders.  Elements are now split three ways (per parent, perturbation children
inherit the parent's class; bound-no-motif, open-chromatin and shuffled elements are classified
on their own data):

    RLS  Responsive Late        six-bin Kruskal-Wallis p < ALPHA  (the existing basic_response call,
                               reproduced exactly here)
    RIS  Responsive Immediate   not RLS, 7-condition KW (No MYT1L + the six bins) p < ALPHA, AND the
                               No MYT1L vs bin1-1 Dunn post-hoc (on the 7-condition ranks) p < ALPHA
    NR  Nonresponsive          six-bin p >= ALPHA and 7-condition p >= ALPHA
    Ambiguous                  7-condition p < ALPHA but neither the bins nor No MYT1L vs bin1-1 are:
                               excluded, and counted in results/class_counts.csv

All tests use the replicates basic_response used (Lib2 + the moment-matched Lib1 replicates) and
its coverage rule (>= 3 reps in >= 5 of 6 bins; the omnibus also needs >= 3 RFP reps).

NR elements are classified and kept in the per-element table, but they are left out of every
comparison and figure: they differ from RIS/RLS by construction.  The comparisons are

    Q1  RIS vs RLS (motif families), shuffled controls shown as the reference
    Q2  the same within each element type; element types compared within RIS (and within RLS)
    Q3  repressed vs activated, RIS vs RLS
    Q4  WT vs G527R within RIS and within RLS (each genotype's own classes, and paired elements
        whose family has a responsive class in both genotypes)

Inputs (next to this script unless noted)
    {G}_Lib2_v9_newBC_minCount25.csv                                  full matrix (Lib2 reps)
    {G}_Lib2_v9_newBC_minCount25_responsive_families_p01_plusLib1cal.csv
        RLS families at p<0.1; used only to assert that the RLS call reproduces it
    <sortSeq>/{proj}/merged_counts/{G}_Lib2_v9_newBC_minCount25_plusLib1cal.csv   Lib1 reps
    <sortSeq>/{proj}/merged_counts/<KW run>/per_element_response_stats.csv        KW check
    {G}preNormExp.csv                                                 shuffled controls
    unperturbed_with_motif.txt, unperturbed_noMotif.txt, openChrom_v3.txt   type lists

Measurements (per element, per genotype; Lib2 replicates only, as before)
    step       mean over replicates of [RFP_rep - bin1-1_rep], replicate-PAIRED (>=3 paired reps).
               >0 = expression drops with MYT1L ("repressed"), <0 = rises ("activated").
    plateau    mean of the condition means of bin1-1..bin2-3, i.e. expression once MYT1L is present
               (covariate for the expression-level adjustment).  Bin1-1 is shared with the step, but a
               split-replicate check (2026-10-10) gave the same slopes, so the coupling is negligible.
    bin_range  max - min of the six GFP-bin condition means.
    step_dominant  |step| > bin_range.

Inference is locus-aware: class is set per family, so RIS vs RLS p-values permute class labels
across loci; contrasts that vary within a locus (element type) use a GEE clustered by locus;
CIs are locus-cluster bootstraps.

Outputs -> nonresponsive_step/{results,figures}/ ; README.md there summarises the run.
The pre-2026-10-07 pass/fail outputs are in nonresponsive_step/archive_passfail_2026-10-01/.
Run:  "C:/Users/jdlab/AppData/Local/anaconda3/envs/TDM/python.exe" rfp_step_responsive_vs_nonresponsive.py
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*DomainWarning.*')

SCRISPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"C:\Users\jdlab\Desktop\myt1l\lentiMPRA\sortSeq_all\all_posthoc_and_plotting\update_naming")
from gene_labels import condition_label  # noqa: E402
sys.path.insert(0, os.path.dirname(SCRISPT_DIR))          # all_posthoc_and_plotting
import fig_style as fs  # noqa: E402  (shared palette: red / blue = direction only)

OUT = os.path.join(SCRISPT_DIR, 'nonresponsive_step')
RES = os.path.join(OUT, 'results')
FIG = os.path.join(OUT, 'figures')
for d in (RES, FIG):
    os.makedirs(d, exist_ok=True)

GENOTYPES = ['WT', 'G527R']
BINS = ['bin1-1', 'bin1-2', 'bin1-3', 'bin2-1', 'bin2-2', 'bin2-3']
CONDS = ['RFP'] + BINS
PLATEAU_BINS = BINS                          # expression once MYT1L is present (bins 1-6)
MIN_PAIRED = 3
N_PERM = 10000
N_BOOT = 2000
RNG = np.random.default_rng(20260929)

# classification (matches basic_response: alpha of the responsive families, coverage rule)
ALPHA = 0.1
MIN_REPS_PER_COND = 3
MIN_BINS = 5

TYPE_ORDER = ['Unperturbed', 'Partially Perturbed', 'Fully Perturbed',
              'MYT1L-bound, no motif', 'Open Chromatin Control']
MOTIF_TYPES = TYPE_ORDER[:3]                 # families: children inherit the parent's class
OWN_TYPES = TYPE_ORDER[3:]                   # classified on their own data
UNTESTED = 'Untested Lib1 locus'             # CFH/POU1F1/LRISG3/RARB: never KW-tested
TYPE_COL = {**{t: fs.TYPE[t] for t in TYPE_ORDER}, UNTESTED: '#B5B5B5'}
DIR_COL = {'Repressed': fs.REP, 'Activated': fs.ACT}
GENO_COL = {'WT': fs.WT, 'G527R': fs.G527R}
BIN1 = condition_label('bin1-1')                        # 'MYT1L bin 1'
STEP_LAB = f'Step  (No MYT1L - {BIN1}, log2)'

RESP = ['RIS', 'RLS']                                     # the only classes compared or plotted
ALL_CLASSES = ['NR', 'RIS', 'RLS', 'Ambiguous', 'Not tested']
Q1_GROUPS = ['RIS', 'RLS', 'Shuffled']
Q1_COL = {'RIS': fs.RIS, 'RLS': fs.RLS, 'Shuffled': fs.SHUF}
Q1_LAB = {'RIS': 'Responsive immediate (RIS)', 'RLS': 'Responsive late (RLS)',
          'Shuffled': 'Shuffled controls'}
PAIR_CATS = ['RIS / RIS', 'RLS / RLS', 'RIS / RLS', 'RLS / RIS']   # WT class / G527R class

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#555', 'axes.labelcolor': '#222',
                     'xtick.color': '#444', 'ytick.color': '#444'})


# ---------------------------------------------------------------------------- loading
def read_ids(name):
    with open(os.path.join(SCRISPT_DIR, name)) as fh:
        return {l.strip().lstrip('>') for l in fh if l.strip()}


WITH_MOTIF = read_ids('unperturbed_with_motif.txt')
NO_MOTIF = read_ids('unperturbed_noMotif.txt')
OPEN_CHROM = read_ids('openChrom_v3.txt')
WM_LOCI = {i.split(';')[0] for i in WITH_MOTIF}


def locus_of(i):
    return str(i).split(';')[0]


PARENT_OF = {locus_of(i): i for i in WITH_MOTIF}
assert len(PARENT_OF) == len(WITH_MOTIF), 'more than one unperturbed parent per locus'


def element_type(i):
    if i in WITH_MOTIF:
        return 'Unperturbed'
    if i in OPEN_CHROM:
        return 'Open Chromatin Control'
    if i in NO_MOTIF:
        return 'MYT1L-bound, no motif'
    if locus_of(i) in WM_LOCI:
        return 'Fully Perturbed' if str(i).endswith(';0') else 'Partially Perturbed'
    return UNTESTED


def n_intact(i):
    suf = str(i).rsplit(';', 1)[1] if ';' in str(i) else ''
    if suf == '0':
        return 0
    if suf.startswith('('):
        return suf.strip('()').count('_') + 1
    return np.nan


def rep_cols(df, cond):
    return {c.split('_rep')[1]: c for c in df.columns if c.split('_rep')[0] == cond}


# _SORTSEQ = os.path.abspath(os.path.join(SCRISPT_DIR, '..', '..'))   # sortSeq_all (raw merged_counts stay upstream)
# PROJ = {'WT': '2B11_Lib2', 'G527R': 'G527R_Lib2'}
PROJ = {'WT': 'WT', 'G527R': 'G527R'}
# basic_response runs on the newBC minCount25 matrix + Lib1 reps that made the p<0.1 families
# KW_TABLES = {'WT': os.path.join(_SORTSEQ, '2B11_Lib2', 'merged_counts',
#                                 'results', #_basicResponse01_005_plusLib1_minCount25_newBC',
#                                 'per_element_response_stats.csv'),
#              'G527R': os.path.join(_SORTSEQ, 'G527R_Lib2', 'merged_counts',
#                                    'results', #_basicResponse01_plusLib1_newBC_minCount25',
#                                    'per_element_response_stats.csv')}
KW_TABLES = {'WT': os.path.join(SCRISPT_DIR, 'WT', 'basic_response_results',
                                'per_element_response_stats.csv'),
             'G527R': os.path.join(SCRISPT_DIR, 'G527R', 'basic_response_results',
                                   'per_element_response_stats.csv')}
EXTRA_REPS = {g: os.path.join(SCRISPT_DIR, g,
                              f'{g}_Lib2_recount2_unperturbed.csv') for g in GENOTYPES}


def load_matrices(g):
    """Normalised Lib2 matrix and the shuffled controls normalised exactly as the pipeline does
    (preNorm minus the per-column shuffled mean; see prenorm_decomposition/)."""
    # full = pd.read_csv(os.path.join(SCRISPT_DIR, f'{g}_Lib2_v9_newBC_minCount25.csv'), index_col=0)
    full = pd.read_csv(os.path.join(SCRISPT_DIR, g, f'{g}_Lib2_recount2.csv'), index_col=0)
    full.index = full.index.astype(str)
    pre = pd.read_csv(os.path.join(SCRISPT_DIR, g, f'{g}preNormExp_recount2.csv'), index_col=0)
    pre.index = pre.index.astype(str)
    sh = pre.loc[pre.index.str.endswith('_shuffled'), full.columns]
    return full, sh - sh.mean()


# ---------------------------------------------------------------------------- classification
def dunn_z(groups, i, j):
    """Dunn's post-hoc z (tie-corrected) for groups i vs j on the pooled KW ranks."""
    allv = np.concatenate(groups)
    n = allv.size
    r = stats.rankdata(allv)
    edges = np.cumsum([0] + [x.size for x in groups])
    rbar = [r[edges[k]:edges[k + 1]].mean() for k in range(len(groups))]
    _, t = np.unique(allv, return_counts=True)
    tie = (t ** 3 - t).sum() / (12 * (n - 1))
    se = np.sqrt((n * (n + 1) / 12 - tie) * (1 / groups[i].size + 1 / groups[j].size))
    z = (rbar[i] - rbar[j]) / se
    return z, 2 * stats.norm.sf(abs(z))


def classify_elements(g, full, shuf):
    """NR / RIS / RLS / Ambiguous for every parent and every own-classified control.
    Data = Lib2 reps + Lib1 reps (as basic_response); shuffled rows have Lib2 reps only (as in
    basic_response, where the extra-rep columns are NaN for them)."""
    ex = pd.read_csv(EXTRA_REPS[g], index_col=0)
    ex.index = ex.index.astype(str)
    df = full.join(ex[[c for c in ex.columns if 'L1rep' in c]], how='left')
    df = pd.concat([df, shuf.reindex(columns=df.columns)])
    cols = {c: [x for x in df.columns if x.split('_')[0] == c] for c in CONDS}
    ids = [i for i in df.index
           if i in WITH_MOTIF or i in NO_MOTIF or i in OPEN_CHROM or i.endswith('_shuffled')]
    rows = []
    for e in ids:
        grp = {c: pd.to_numeric(df.loc[e, cols[c]], errors='coerce').to_numpy(float) for c in CONDS}
        grp = {c: v[np.isfinite(v)] for c, v in grp.items()}
        usable = [c for c in BINS if grp[c].size >= MIN_REPS_PER_COND]
        rec = dict(ID=e, tested=len(usable) >= MIN_BINS, n_bins_used=len(usable),
                   n_rfp=grp['RFP'].size, p_bins=np.nan, p_omnibus=np.nan,
                   dunn_z_rfp_vs_bin1=np.nan, p_rfp_vs_bin1=np.nan)
        if rec['tested']:
            rec['p_bins'] = stats.kruskal(*[grp[c] for c in usable]).pvalue
            if grp['RFP'].size >= MIN_REPS_PER_COND:
                om = ['RFP'] + usable
                rec['p_omnibus'] = stats.kruskal(*[grp[c] for c in om]).pvalue
                if 'bin1-1' in usable:
                    z, p = dunn_z([grp[c] for c in om], 0, om.index('bin1-1'))
                    rec['dunn_z_rfp_vs_bin1'], rec['p_rfp_vs_bin1'] = z, p
        rows.append(rec)
    c = pd.DataFrame(rows).set_index('ID')
    rl = c['p_bins'] < ALPHA
    om = c['p_omnibus'] < ALPHA
    ph = c['p_rfp_vs_bin1'] < ALPHA
    c['cls'] = np.select([~c['tested'] | (~rl & c['p_omnibus'].isna()), rl, om & ph, om],
                         ['Not tested', 'RLS', 'RIS', 'Ambiguous'], 'NR')

    # the six-bin call must reproduce basic_response exactly
    kw = pd.read_csv(KW_TABLES[g]).set_index('element_id')
    kw.index = kw.index.astype(str)
    common = kw.index.intersection(c.index)
    assert (kw.loc[common, 'tested'].astype(bool) == c.loc[common, 'tested']).all(), \
        f'{g}: tested flags differ from basic_response'
    t = kw.loc[common, 'tested'].astype(bool)
    dp = (kw.loc[common[t], 'p'] - c.loc[common[t], 'p_bins']).abs().max()
    assert dp < 1e-9, f'{g}: six-bin KW p differs from basic_response by {dp}'
    c.attrs['kw_check'] = f'{int(t.sum())} parents, max |p - basic_response p| = {dp:.1e}'
    return c


def class_counts(ctab):
    def kind(i):
        if i.endswith('_shuffled'):
            return 'Shuffled Control'
        return element_type(i)
    k = ctab.assign(kind=[kind(i) for i in ctab.index])
    out = k.groupby(['kind', 'cls']).size().unstack(fill_value=0).reindex(columns=ALL_CLASSES,
                                                                         fill_value=0)
    out['n_tested'] = out[['NR', 'RIS', 'RLS', 'Ambiguous']].sum(axis=1)
    for cl in ('RIS', 'RLS', 'Ambiguous'):
        out[f'frac_{cl}'] = out[cl] / out['n_tested']
    return out.reindex([t for t in TYPE_ORDER + ['Shuffled Control'] if t in out.index])


# ---------------------------------------------------------------------------- step table
def step_measures(full):
    """Replicate-paired step and bin summaries for every row of a normalised matrix."""
    rfp, b11 = rep_cols(full, 'RFP'), rep_cols(full, 'bin1-1')
    reps = sorted(set(rfp) & set(b11), key=int)
    D = np.column_stack([full[rfp[r]] - full[b11[r]] for r in reps])     # paired diffs
    halfA = [k for k in range(len(reps)) if k % 2 == 0]
    halfB = [k for k in range(len(reps)) if k % 2 == 1]

    cm = pd.DataFrame({c: full[list(rep_cols(full, c).values())].mean(axis=1) for c in CONDS})
    n = np.sum(np.isfinite(D), axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        mu = np.nanmean(D, axis=1)
        sd = np.nanstd(D, axis=1, ddof=1)
        se = sd / np.sqrt(n)
        stepA = np.nanmean(D[:, halfA], axis=1)
        stepB = np.nanmean(D[:, halfB], axis=1)
    t = mu / se
    p = 2 * stats.t.sf(np.abs(t), np.maximum(n - 1, 1))
    ok = n >= MIN_PAIRED

    tab = pd.DataFrame({
        'ID': full.index,
        'n_paired': n, 'step': np.where(ok, mu, np.nan), 'step_se': np.where(ok, se, np.nan),
        'step_p': np.where(ok, p, np.nan),
        'step_condmean': (cm['RFP'] - cm['bin1-1']).values,
        'stepA': np.where(ok, stepA, np.nan), 'stepB': np.where(ok, stepB, np.nan),
        'plateau': cm[PLATEAU_BINS].mean(axis=1).values,
        'bin_range': (cm[BINS].max(axis=1) - cm[BINS].min(axis=1)).values,
        'late_change': (cm['bin1-1'] - cm[['bin2-1', 'bin2-2', 'bin2-3']].mean(axis=1)).values,
    })
    for c in CONDS:
        tab[f'cm_{c}'] = cm[c].values
    tab['abs_step'] = tab['step'].abs()
    # Direction = agreement of the two replicate halves (odd / even replicate numbers), used for every
    # direction call in this script: Repressed = both half-steps > 0, Activated = both < 0,
    # Ambiguous = halves disagree.  `direction` and `repressed` are missing for ambiguous elements,
    # so they drop out of every proportion, test and concordance table.
    both = tab['step'].notna() & tab['stepA'].notna() & tab['stepB'].notna()
    tab['agree'] = np.where(~both, None,
                            np.where((tab['stepA'] > 0) & (tab['stepB'] > 0), 'Repressed',
                                     np.where((tab['stepA'] < 0) & (tab['stepB'] < 0), 'Activated',
                                              'Ambiguous')))
    tab['direction'] = tab['agree'].where(tab['agree'].isin(['Repressed', 'Activated']))
    tab['repressed'] = (tab['direction'] == 'Repressed').astype(float).where(tab['direction'].notna())
    sign = np.where(tab['step'] > 0, 'Repressed', 'Activated')        # paired-t significance calls only
    tab['sig_dir'] = np.where(tab['step_p'] < 0.05, sign, 'n.s.')
    tab.loc[tab['step'].isna(), 'sig_dir'] = None
    tab['step_dominant'] = tab['abs_step'] > tab['bin_range']
    return tab, reps


def _attach_class(tab, ctab, keys):
    k = pd.Series(keys, index=tab.index)
    for col in ('cls', 'p_bins', 'p_omnibus', 'p_rfp_vs_bin1', 'dunn_z_rfp_vs_bin1'):
        tab[col] = k.map(ctab[col]).values
    tab['class_source'] = k.values
    return tab


def element_table(g, full, ctab):
    tab, reps = step_measures(full)
    ids = full.index
    tab.insert(1, 'genotype', g)
    tab.insert(2, 'locus', [locus_of(i) for i in ids])
    tab.insert(3, 'type', [element_type(i) for i in ids])
    tab.insert(4, 'n_intact', [n_intact(i) for i in ids])
    # family class = the parent's class; own-classified types use their own row
    keys = [PARENT_OF[locus_of(i)] if t in MOTIF_TYPES else (i if t in OWN_TYPES else None)
            for i, t in zip(ids, tab['type'])]
    tab = _attach_class(tab, ctab, keys)
    tab.loc[tab['type'] == UNTESTED, 'cls'] = UNTESTED
    tab['cls'] = tab['cls'].fillna('Not tested')

    # RLS must reproduce the p<0.1 responsive families used for the Hill modelling
    resp = pd.read_csv(os.path.join(
        SCRISPT_DIR, g, f'{g}_Lib2_v9_responsiveFamilies_p0.1.csv'),
        index_col=0)
    rl_loci = set(tab.loc[(tab.cls == 'RLS') & tab.type.isin(MOTIF_TYPES), 'locus'])
    assert rl_loci == {locus_of(i) for i in resp.index.astype(str)}, \
        f'{g}: RLS loci differ from the p<0.1 responsive-family file'
    tab['q1_group'] = tab['cls']
    return tab, reps


def shuffled_table(g, shuf, ctab):
    tab, _ = step_measures(shuf)
    tab.insert(1, 'genotype', g)
    tab.insert(2, 'locus', tab['ID'])
    tab.insert(3, 'type', 'Shuffled Control')
    tab = _attach_class(tab, ctab, list(tab['ID']))
    tab['q1_group'] = 'Shuffled'                     # plotted as the unfiltered reference
    return tab


# ---------------------------------------------------------------------------- statistics
def hedges_g(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9))


def locus_perm_diff(df, col, flag, n_perm=N_PERM):
    """Mean(col | flag) - mean(col | ~flag), p from permuting `flag` across LOCI.
    Requires flag constant within locus (true for the response class, which is family-level)."""
    d = df[[col, flag, 'locus']].dropna()
    agg = d.groupby('locus').agg(s=(col, 'sum'), n=(col, 'size'), f=(flag, 'first'))
    s, nn, f = agg['s'].to_numpy(), agg['n'].to_numpy(), agg['f'].to_numpy().astype(bool)
    obs = s[f].sum() / nn[f].sum() - s[~f].sum() / nn[~f].sum()
    M = np.argsort(RNG.random((n_perm, len(f))), axis=1) < f.sum()     # permuted labels
    sa, na = M @ s, M @ nn
    perm = sa / na - (s.sum() - sa) / (nn.sum() - na)
    return obs, (np.sum(np.abs(perm) >= abs(obs)) + 1) / (n_perm + 1)


def cluster_boot_mean(df, col, n_boot=N_BOOT):
    """Mean of col with a locus-cluster bootstrap 95% CI."""
    d = df[[col, 'locus']].dropna()
    if d.empty:
        return np.nan, np.nan, np.nan
    agg = d.groupby('locus')[col].agg(['sum', 'size'])
    s, n = agg['sum'].to_numpy(), agg['size'].to_numpy()
    idx = RNG.integers(0, len(s), (n_boot, len(s)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def gee(formula, df, family=None):
    fam = family or sm.families.Gaussian()
    d = df.dropna(subset=[c for c in df.columns if c in formula]).copy()
    d = d.sort_values('locus')
    m = smf.gee(formula, groups='locus', data=d, family=fam,
                cov_struct=sm.cov_struct.Exchangeable())
    return m.fit()


def gee_table(fit, label):
    ci = fit.conf_int()
    return pd.DataFrame({'model': label, 'term': fit.params.index, 'coef': fit.params.values,
                         'ci_lo': ci[0].values, 'ci_hi': ci[1].values, 'p': fit.pvalues.values,
                         'n_obs': fit.nobs, 'n_loci': len(np.unique(fit.model.groups))})


def gee_wald(fit, prefix):
    """Joint Wald test of every term whose name contains `prefix`."""
    names = [n for n in fit.params.index if prefix in n]
    if not names:
        return np.nan, np.nan, 0
    R = np.zeros((len(names), len(fit.params)))
    for k, nm in enumerate(names):
        R[k, list(fit.params.index).index(nm)] = 1
    try:
        w = fit.wald_test(R, scalar=True)
    except ValueError:                       # degenerate fit (e.g. a type that is all repressed)
        return np.nan, np.nan, len(names)
    return float(w.statistic), float(w.pvalue), len(names)


def contrast_rows(df, groupcol, a, b, label, cols=('step', 'abs_step', 'plateau')):
    """a vs b on each column: means, g, element MWU (descriptive), and a locus-aware p.
    If the grouping is constant within locus (response class) the p permutes it across
    loci; if it varies within locus (element type) a permutation of loci is not a valid
    null, so the p comes from a GEE clustered by locus instead (`p_method` says which)."""
    rows = []
    sub = df[df[groupcol].isin([a, b])].copy()
    sub['_flag'] = sub[groupcol] == a
    if sub.empty:
        return rows
    locus_level = sub.groupby('locus')['_flag'].nunique().max() == 1
    for col in cols:
        x = sub.loc[sub['_flag'], col].dropna()
        y = sub.loc[~sub['_flag'], col].dropna()
        if len(x) < 3 or len(y) < 3:
            continue
        if locus_level:
            obs, pp = locus_perm_diff(sub, col, '_flag')
            method = 'locus permutation'
        else:
            try:
                fit = gee(f'{col} ~ flag', sub.assign(flag=sub['_flag'].astype(int)))
                pp = fit.pvalues['flag']
            except Exception:                                   # noqa: BLE001
                pp = np.nan
            obs, method = x.mean() - y.mean(), 'GEE (locus clusters)'
        rows.append(dict(contrast=label, metric=col, group_a=str(a), group_b=str(b),
                         n_a=len(x), n_b=len(y),
                         loci_a=sub.loc[sub['_flag'], 'locus'].nunique(),
                         loci_b=sub.loc[~sub['_flag'], 'locus'].nunique(),
                         mean_a=x.mean(), mean_b=y.mean(), median_a=x.median(),
                         median_b=y.median(), diff=obs, hedges_g=hedges_g(x, y),
                         p_locus=pp, p_method=method,
                         p_mwu_element=stats.mannwhitneyu(x, y).pvalue))
    return rows


def _safe_gee(rows, lines, formula, df, label, family=None):
    try:
        fit = gee(formula, df, family)
    except Exception as e:                                      # noqa: BLE001
        lines.append(f'{label}: GEE failed ({type(e).__name__})')
        return None
    rows.append(gee_table(fit, label))
    return fit


def responsive(df):
    """RIS + RLS rows with a step: the only rows any comparison uses."""
    return df[df['cls'].isin(RESP)].dropna(subset=['step']).assign(
        ri=lambda x: (x['cls'] == 'RIS').astype(int))


# ---------------------------------------------------------------------------- Q1-Q3
def direction_summary(df, keys):
    """Per group: reproducible-direction counts (agreement of the two replicate halves), share
    repressed among the agreeing elements, and the mean step of each agreeing direction."""
    rows = []
    for key, d in df.groupby(keys, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        dd = d.dropna(subset=['step'])
        if dd.empty:
            continue
        m, lo, hi = cluster_boot_mean(dd, 'repressed')
        r = dict(zip(keys, key))
        r.update(n=len(dd), n_loci=dd['locus'].nunique(),
                 n_repressed=int((dd['agree'] == 'Repressed').sum()),
                 n_activated=int((dd['agree'] == 'Activated').sum()),
                 n_ambiguous=int((dd['agree'] == 'Ambiguous').sum()),
                 frac_repressed=m, frac_repressed_lo=lo, frac_repressed_hi=hi,
                 n_sig_repressed=int((dd['sig_dir'] == 'Repressed').sum()),
                 n_sig_activated=int((dd['sig_dir'] == 'Activated').sum()),
                 frac_step_dominant=dd['step_dominant'].mean())
        for dname in ('Repressed', 'Activated'):
            r[f'mean_step_{dname}'] = dd.loc[dd['direction'] == dname, 'step'].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def analyse_genotype(tab):
    g = tab['genotype'].iloc[0]
    d = responsive(tab)
    fam = d[d['type'].isin(MOTIF_TYPES)]
    rows, gees, lines = [], [], []

    # Q1 RIS vs RLS, motif families ---------------------------------------------
    rows += contrast_rows(fam, 'cls', 'RIS', 'RLS', f'{g} Q1 RIS vs RLS (motif families)',
                          cols=('step', 'abs_step', 'plateau', 'bin_range', 'late_change'))
    fit = _safe_gee(gees, lines, 'step ~ ri + plateau', fam, f'{g} Q1 step ~ RIS + plateau (motif families)')
    if fit is not None:
        ci = fit.conf_int().loc['ri']
        lines.append(f'{g} Q1  motif families: {int((fam.cls == "RIS").sum())} RIS elements '
                     f'({fam.loc[fam.cls == "RIS", "locus"].nunique()} loci) / '
                     f'{int((fam.cls == "RLS").sum())} RLS ({fam.loc[fam.cls == "RLS", "locus"].nunique()} loci); '
                     f'plateau-adjusted RIS - RLS step {fit.params["ri"]:+.4f} '
                     f'[{ci[0]:+.4f}, {ci[1]:+.4f}] GEE p={fit.pvalues["ri"]:.3g}')
    # shares: family permutation (a logistic GEE is not estimable when a group is ~100% repressed)
    fam_f = fam.assign(step_dominant=fam['step_dominant'].astype(float))
    rows += contrast_rows(fam_f, 'cls', 'RIS', 'RLS', f'{g} Q1 RIS vs RLS share (motif families)',
                          cols=('repressed', 'step_dominant'))
    for y in ('repressed', 'step_dominant'):
        diff, pp = locus_perm_diff(fam_f.assign(_flag=fam_f.cls == 'RIS'), y, '_flag')
        lines.append(f'{g} Q1  {y}: RIS {fam_f.loc[fam_f.cls == "RIS", y].mean():.1%} vs '
                     f'RLS {fam_f.loc[fam_f.cls == "RLS", y].mean():.1%}, family-permutation p={pp:.3g}')

    # Q2 by type ------------------------------------------------------------
    for t in TYPE_ORDER:
        rows += contrast_rows(d[d['type'] == t], 'cls', 'RIS', 'RLS', f'{g} Q2 {t}: RIS vs RLS',
                              cols=('step', 'abs_step'))
    for c in RESP:                       # element types compared within one class
        sub = d[d['cls'] == c]
        for t in TYPE_ORDER[1:]:
            rows += contrast_rows(sub, 'type', 'Unperturbed', t,
                                  f'{g} Q2 within {c}: Unperturbed vs {t}', cols=('step', 'abs_step'))
        fit = _safe_gee(gees, lines, "step ~ C(type, Treatment('Unperturbed')) + plateau", sub,
                        f'{g} Q2 within {c}: step ~ type + plateau')
        if fit is not None:
            w, pw, k = gee_wald(fit, 'C(type')
            lines.append(f'{g} Q2  type effect on step within {c} ({sub.type.nunique()} types): '
                         f'Wald chi2={w:.2f} df={k} p={pw:.3g}')
    fit = _safe_gee(gees, lines, "step ~ C(type, Treatment('Unperturbed')) * ri + plateau", fam,
                    f'{g} Q2 step ~ type*RIS + plateau (motif families)')
    if fit is not None:
        w, pw, k = gee_wald(fit, ':ri')
        lines.append(f'{g} Q2  type x class (RIS vs RLS) interaction on step, motif families: '
                     f'Wald chi2={w:.2f} df={k} p={pw:.3g}')

    # Q3 direction ----------------------------------------------------------
    sub = d[d['cls'] == 'RIS']
    lines.append(f'{g} Q3  share repressed within RIS by type: '
                 + ', '.join(f'{t} {sub.loc[sub.type == t, "repressed"].mean():.0%} (n={int((sub.type == t).sum())})'
                             for t in TYPE_ORDER))
    for dname in ('Repressed', 'Activated'):
        rows += contrast_rows(fam[fam['direction'] == dname], 'cls', 'RIS', 'RLS',
                              f'{g} Q3 {dname}: RIS vs RLS (motif families)', cols=('abs_step',))
    for c in RESP:
        s = fam[fam.cls == c]
        lines.append(f'{g}      {c} step-dominant (|step|>bin range): {s["step_dominant"].mean():.1%}  '
                     f'(n={len(s)})')
    return rows, gees, lines


# ---------------------------------------------------------------------------- Q4
def genotype_frame(tabs):
    wt, gm = (tabs[g].set_index('ID') for g in GENOTYPES)
    j = wt.join(gm, lsuffix='_WT', rsuffix='_G527R')
    j['locus'] = j['locus_WT']
    j['type'] = j['type_WT']
    both = j['cls_WT'].isin(RESP) & j['cls_G527R'].isin(RESP)
    j['category'] = np.where(both, j['cls_WT'] + ' / ' + j['cls_G527R'],
                             'Excluded (NR, ambiguous or untested in a genotype)')
    j['diff'] = j['step_WT'] - j['step_G527R']
    j['absdiff'] = j['abs_step_WT'] - j['abs_step_G527R']
    return j.reset_index()


def _paired_row(s, contrast, group):
    m, lo, hi = cluster_boot_mean(s, 'diff')
    lm = s.groupby('locus')['diff'].mean()
    pw = stats.wilcoxon(lm).pvalue if len(lm) >= 5 else np.nan
    return dict(contrast=contrast, group=group, n=len(s), n_loci=s['locus'].nunique(),
                mean_step_WT=s['step_WT'].mean(), mean_step_G527R=s['step_G527R'].mean(),
                diff=m, diff_lo=lo, diff_hi=hi, p_wilcoxon_locus_means=pw,
                spearman_WT_vs_G527R=stats.spearmanr(s['step_WT'], s['step_G527R']).correlation,
                dir_agree=(np.sign(s['step_WT']) == np.sign(s['step_G527R'])).mean())


def analyse_genotypes(tabs, j):
    rows, own, gees, lines = [], [], [], []
    jj = j.dropna(subset=['step_WT', 'step_G527R'])
    jr = jj[jj['category'].isin(PAIR_CATS)]
    lines.append(f'Q4  paired elements with a responsive class (RIS/RLS) in both genotypes: {len(jr)} '
                 f'({jr.locus.nunique()} loci); Spearman rho WT vs G527R step='
                 f'{stats.spearmanr(jr.step_WT, jr.step_G527R).correlation:.3f}')
    # paired: by WT/G527R class pair, then element type within RIS / RIS
    for cat in PAIR_CATS:
        s = jr[jr['category'] == cat]
        if len(s) >= 3:
            rows.append(_paired_row(s, 'Q4 paired WT - G527R step, by class (WT / G527R)', cat))
    for t in TYPE_ORDER:
        s = jr[(jr['category'] == 'RIS / RIS') & (jr['type'] == t)]
        if len(s) >= 3:
            rows.append(_paired_row(s, 'Q4 paired WT - G527R step, RIS in both, by type', t))

    # unpaired: each genotype's own RIS (and RLS) set; GEE clustered by locus across genotypes
    long = pd.concat([responsive(tabs[g]) for g in GENOTYPES], ignore_index=True)
    long = long.assign(mut=(long['genotype'] == 'G527R').astype(int))
    for c in RESP:
        for t in ['All types', 'Motif families'] + TYPE_ORDER:
            s = long[long.cls == c]
            s = (s if t == 'All types' else s[s.type.isin(MOTIF_TYPES)] if t == 'Motif families'
                 else s[s.type == t])
            nw, ng = int((s.mut == 0).sum()), int((s.mut == 1).sum())
            if nw < 3 or ng < 3:
                continue
            r = dict(cls=c, type=t, n_WT=nw, n_G527R=ng,
                     loci_WT=s.loc[s.mut == 0, 'locus'].nunique(),
                     loci_G527R=s.loc[s.mut == 1, 'locus'].nunique(),
                     mean_step_WT=s.loc[s.mut == 0, 'step'].mean(),
                     mean_step_G527R=s.loc[s.mut == 1, 'step'].mean())
            r['diff_WT_minus_G527R'] = r['mean_step_WT'] - r['mean_step_G527R']
            for lab, f in (('', 'step ~ mut'), ('_plateau_adj', 'step ~ mut + plateau')):
                try:
                    fit = gee(f, s)
                    ci = fit.conf_int().loc['mut']
                    r[f'gee_G527R_minus_WT{lab}'] = fit.params['mut']
                    r[f'gee_ci_lo{lab}'], r[f'gee_ci_hi{lab}'] = ci[0], ci[1]
                    r[f'p_gee{lab}'] = fit.pvalues['mut']
                    if t in ('All types', 'Motif families'):
                        gees.append(gee_table(fit, f'Q4 within {c} ({t}): {f}'))
                except Exception:                                   # noqa: BLE001
                    r[f'p_gee{lab}'] = np.nan
            own.append(r)
    own = pd.DataFrame(own)
    for r in own[own.type.isin(['All types', 'Motif families'])].itertuples():
        lines.append(f'Q4  within {r.cls}, {r.type}: WT {r.mean_step_WT:+.3f} (n={r.n_WT}) vs G527R '
                     f'{r.mean_step_G527R:+.3f} (n={r.n_G527R}); GEE p={r.p_gee:.3g}, '
                     f'plateau-adjusted p={r.p_gee_plateau_adj:.3g}')

    fit = _safe_gee(gees, lines, 'step ~ mut * ri + plateau', long, 'Q4 step ~ genotype*RIS + plateau (RIS+RLS)')
    if fit is not None:
        lines.append(f'Q4  genotype x class (RIS vs RLS) on step: {fit.params["mut:ri"]:+.4f}  '
                     f'p={fit.pvalues["mut:ri"]:.3g}')
    em = long[(long.cls == 'RIS') & long['type'].isin(MOTIF_TYPES)]
    fit = _safe_gee(gees, lines, "step ~ mut * C(type, Treatment('Unperturbed')) + plateau", em,
                    'Q4 within RIS, motif families: step ~ genotype*type + plateau')
    if fit is not None:
        w, pw, k = gee_wald(fit, 'mut:')
        lines.append(f'Q4  genotype x type within RIS (motif families): Wald chi2={w:.2f} df={k} p={pw:.3g}')
    fit = _safe_gee(gees, lines, 'repressed ~ mut * ri', long, 'Q4 logit(repressed) ~ genotype*RIS',
                    sm.families.Binomial())
    if fit is not None:
        lines.append(f'Q4  direction: genotype OR={np.exp(fit.params["mut"]):.2f} '
                     f'p={fit.pvalues["mut"]:.3g};  genotype x class p={fit.pvalues["mut:ri"]:.3g}')

    ct = pd.crosstab(jr['direction_WT'], jr['direction_G527R'])
    po = np.trace(ct.values) / ct.values.sum()
    pe = (ct.sum(1).values * ct.sum(0).values).sum() / ct.values.sum() ** 2
    lines.append(f'Q4  direction concordance (responsive, reproducible direction in both): {po:.1%} agree, '
                 f'Cohen kappa={(po - pe) / (1 - pe):.3f}')
    ct_sig = pd.crosstab(jr['sig_dir_WT'], jr['sig_dir_G527R'])
    par = j[j['type'] == 'Unperturbed']
    lines.append('Q4  parent class, WT (rows) x G527R (columns):\n'
                 + pd.crosstab(par['cls_WT'], par['cls_G527R']).to_string())
    return rows, own, gees, lines, ct, ct_sig


# ---------------------------------------------------------------------------- figures
def _strip(ax, data, pos, col, width=0.34, s=5, alpha=0.28, violin=True, body_alpha=0.22):
    data = np.asarray(data, float)
    data = data[np.isfinite(data)]
    if len(data) == 0:
        return
    if violin and len(data) >= 5:
        v = ax.violinplot([data], positions=[pos], widths=width * 2, showextrema=False)
        for b in v['bodies']:
            b.set_facecolor(col); b.set_edgecolor('none'); b.set_alpha(body_alpha)
    jit = RNG.uniform(-width * 0.45, width * 0.45, len(data))
    ax.scatter(pos + jit, data, s=s, color=col, alpha=alpha, lw=0, zorder=2)
    ax.plot([pos - width * 0.6, pos + width * 0.6], [np.median(data)] * 2, color='#111',
            lw=2, zorder=4, solid_capstyle='butt')
    ax.plot([pos], [data.mean()], marker='D', ms=4.5, color='white', mec='#111', zorder=5)


def _p_txt(p):
    if not np.isfinite(p):
        return 'p=n/a'
    return 'p<0.001' if p < 1e-3 else f'p={p:.3f}' if p < 0.1 else f'p={p:.2f}'


def _q1_frame(tabs, shufs, g):
    """RIS / RLS motif-family elements plus the (unfiltered) shuffled controls."""
    d = tabs[g][tabs[g]['cls'].isin(RESP) & tabs[g]['type'].isin(MOTIF_TYPES)]
    return pd.concat([d, shufs[g]], ignore_index=True).dropna(subset=['step'])


Q1A_PAIRS = [('RIS', 'RLS'), ('RLS', 'Shuffled'), ('RIS', 'Shuffled')]


def q1a_pairwise(tabs, shufs):
    """All three Panel A comparisons of the step.  Difference in means with a p-value from
    permuting group labels across FAMILIES (each shuffled control is its own unit)."""
    rows = []
    for g in GENOTYPES:
        d = _q1_frame(tabs, shufs, g)
        for a, b in Q1A_PAIRS:
            sub = d[d.q1_group.isin([a, b])].assign(_flag=lambda x: x.q1_group == a)
            diff, pp = locus_perm_diff(sub, 'step', '_flag')
            x, y = sub.loc[sub._flag, 'step'], sub.loc[~sub._flag, 'step']
            rows.append(dict(genotype=g, group_a=a, group_b=b, n_a=len(x), n_b=len(y),
                             mean_a=x.mean(), mean_b=y.mean(), diff=diff, hedges_g=hedges_g(x, y),
                             p_family_perm=pp))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, 'Q1A_pairwise_step_tests.csv'), index=False)
    return out


def fig_q1a(tabs, shufs, stats_rows):
    """Panel A: step distributions, RIS vs RLS vs shuffled controls, every pair bracketed."""
    pw = q1a_pairwise(tabs, shufs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.0), sharey=True)
    pos = {grp: k for k, grp in enumerate(Q1_GROUPS)}
    ymax = max(_q1_frame(tabs, shufs, g)['step'].max() for g in GENOTYPES)
    ymin = min(_q1_frame(tabs, shufs, g)['step'].min() for g in GENOTYPES)
    dy = 0.11 * (ymax - ymin)
    for ax, g in zip(axes, GENOTYPES):
        d = _q1_frame(tabs, shufs, g)
        for k, grp in enumerate(Q1_GROUPS):
            sub = d[d.q1_group == grp]
            _strip(ax, sub['step'], k, Q1_COL[grp])
            loci = '' if grp == 'Shuffled' else f', {sub.locus.nunique()} families'
            ax.text(k, -0.02, f'n={len(sub)}{loci}', transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=8, color='#555')
        ax.axhline(0, color='#999', lw=0.8, ls='--')
        pairs = sorted(Q1A_PAIRS, key=lambda ab: abs(pos[ab[0]] - pos[ab[1]]))
        level = {}
        for a, b in pairs:
            x1, x2 = sorted((pos[a], pos[b]))
            lev = 0 if x2 - x1 == 1 and not any(v == 0 and (min(k) < x2 and max(k) > x1)
                                                 for k, v in level.items()) else max(level.values(), default=-1) + 1
            level[(x1, x2)] = lev
            r = pw[(pw.genotype == g) & (pw.group_a == a) & (pw.group_b == b)].iloc[0]
            y = ymax + dy * (0.6 + lev)
            sig = r.p_family_perm < 0.05
            col = '#111' if sig else '#9a9a9a'
            ax.plot([x1, x1, x2, x2], [y - dy * 0.18, y, y, y - dy * 0.18], color=col, lw=1.1)
            ax.text((x1 + x2) / 2, y + dy * 0.05, f'{r["diff"]:+.2f}, {_p_txt(r.p_family_perm)}',
                    ha='center', va='bottom', fontsize=8.5, color=col)
        ax.set_xticks(range(len(Q1_GROUPS)))
        ax.set_xticklabels([Q1_LAB[x].replace(' (', '\n(') for x in Q1_GROUPS], fontsize=9)
        ax.tick_params(axis='x', pad=18)
        ax.set_title(g, loc='left', fontsize=11)
        ax.set_ylim(ymin - 0.05 * (ymax - ymin), ymax + dy * (0.6 + max(level.values()) + 0.7))
        ax.set_ylabel(f'Step = No MYT1L - {BIN1}  (log2)')
        ax.tick_params(axis='y', labelleft=True)
    fig.suptitle('A.  Step between No MYT1L and the first MYT1L bin in responsive families '
                 '(Nonresponsive families not shown)\n'
                 'Step > 0: expression is lower once MYT1L is present; step < 0: higher. '
                 'Bar = median, diamond = mean.\n'
                 'Brackets: difference in mean step (left group minus right group), p from permuting group '
                 'labels across families (10,000 permutations); grey = not significant.\n'
                 'Shuffled controls (all, unfiltered) average 0 by construction (they are the normaliser).',
                 fontsize=10, x=0.01, ha='left')
    fig.subplots_adjust(top=0.8, bottom=0.14, left=0.07, right=0.99, wspace=0.2)
    p = os.path.join(FIG, 'Q1A_step_RIS_vs_RLS.png')
    fig.savefig(p, dpi=160); plt.close(fig)
    return p


def fig_q1b(tabs, subset_name, subset_types, fname, plateau_fit='element'):
    """Panel B with its build-up: (1) RFP vs bin 1, (2) trajectories by expression level,
    (3) step vs expression in MYT1L bins 1-6, (4) step vs basal (No MYT1L) expression.  RIS vs RLS.

    plateau_fit (panel 3): 'element' = least-squares line through all elements (pooled; the original
    display); 'family' = line through family means, the slope tested by rfp_step_vs_change.family_test
    (x='plateau'); element points are still drawn and n counts families.

    Panel 4 uses all replicates on both axes.  The step contains the RFP measurement, but a
    split-replicate check (RFP from one replicate half, step from the other) gave the same
    slopes (2026-10-08), so shared noise does not drive it."""
    fig, axes = plt.subplots(2, 4, figsize=(22.5, 10.5))
    xq = np.arange(len(CONDS))
    blues = plt.cm.Blues(np.linspace(0.35, 0.95, 5))
    for r, g in enumerate(GENOTYPES):
        d = tabs[g]
        d = d[d.cls.isin(RESP) & d.type.isin(subset_types)].dropna(subset=['step'])

        ax = axes[r, 0]
        lim = np.nanpercentile(np.r_[d['cm_RFP'], d['cm_bin1-1']], [0.5, 99.5])
        lim = (lim[0] - 0.1, lim[1] + 0.1)
        ax.fill_between(lim, lim, [lim[1]] * 2, color=fs.REP, alpha=0.05, lw=0)
        for grp in ('RLS', 'RIS'):
            sub = d[d.cls == grp]
            above = (sub['cm_RFP'] > sub['cm_bin1-1']).mean()
            ax.scatter(sub['cm_bin1-1'], sub['cm_RFP'], s=8, color=Q1_COL[grp], alpha=0.4, lw=0,
                       label=f'{Q1_LAB[grp]} (n={len(sub)}; {above:.0%} above line)')
        ax.plot(lim, lim, color='#444', lw=1, ls='--')
        ax.text(0.04, 0.96, 'above the line:\nlower in MYT1L bin 1\n(step > 0)', transform=ax.transAxes,
                va='top', fontsize=8.5, color=fs.REP)
        ax.text(0.96, 0.04, 'below the line:\nhigher in MYT1L bin 1\n(step < 0)', transform=ax.transAxes,
                va='bottom', ha='right', fontsize=8.5, color=fs.ACT)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel(f'{BIN1} expression (log2)')
        ax.set_ylabel('No MYT1L expression (log2)')
        ax.legend(fontsize=7.8, frameon=False, loc='lower right', bbox_to_anchor=(1, 0.2))
        ax.set_title(f'{g}  1. Each dot is one element, measured\nwithout MYT1L (y) and in the first MYT1L bin (x)',
                     loc='left', fontsize=10)

        ax = axes[r, 1]
        q = pd.qcut(d['plateau'], 5, labels=False)
        for k in range(5):
            sub = d[q == k]
            m = np.array([cluster_boot_mean(sub, f'cm_{c}') for c in CONDS])
            ax.plot(xq, m[:, 0], marker='o', ms=5, lw=2, color=blues[k],
                    label=f'{["lowest", "2nd", "middle", "4th", "highest"][k]} fifth (n={len(sub)})')
            ax.fill_between(xq, m[:, 1], m[:, 2], color=blues[k], alpha=0.15, lw=0)
        ax.axvspan(-0.25, 1.25, color='#000', alpha=0.05)
        ax.text(0.5, 0.98, 'step', transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=8.5, color='#555')
        ax.set_xticks(xq); ax.set_xticklabels([condition_label(c) for c in CONDS], rotation=30, ha='right')
        ax.set_ylabel('Mean expression (log2)')
        ax.legend(title='elements grouped by expression\nin MYT1L bins 1-6', title_fontsize=8,
                  fontsize=7.8, frameon=False, loc='lower right')
        ax.set_title(f'{g}  2. RIS + RLS elements split into fifths by\nexpression in bins 1-6',
                     loc='left', fontsize=10)

        ax = axes[r, 2]
        for grp in ('RLS', 'RIS'):
            sub = d[d.cls == grp]
            ax.scatter(sub['plateau'], sub['step'], s=8, color=Q1_COL[grp], alpha=0.4, lw=0)
            fit = sub.groupby('locus')[['step', 'plateau']].mean().dropna() if plateau_fit == 'family' else sub
            b1, b0 = np.polyfit(fit['plateau'], fit['step'], 1)
            xx = np.linspace(fit['plateau'].quantile(0.02), fit['plateau'].quantile(0.98), 50)
            n_lab = f'n={len(fit)} families' if plateau_fit == 'family' else f'n={len(sub)}'
            ax.plot(xx, b0 + b1 * xx, color=Q1_COL[grp], lw=2.2,
                    label=f'{Q1_LAB[grp]} ({n_lab}), slope {b1:+.2f}')
        ax.axhline(0, color='#999', lw=0.8, ls='--')
        ax.set_xlabel('Expression in MYT1L bins 1-6')
        ax.set_ylabel(f'Step = No MYT1L - {BIN1} (log2)')
        ax.legend(fontsize=7.8, frameon=False, loc='upper right')
        ax.set_title(f'{g}  3. Step vs expression level, RIS and RLS\n(lines = least squares)',
                     loc='left', fontsize=10)

        ax = axes[r, 3]
        for grp in ('RLS', 'RIS'):
            sub = d[d.cls == grp].dropna(subset=['cm_RFP'])
            b1, b0 = np.polyfit(sub['cm_RFP'], sub['step'], 1)
            ax.scatter(sub['cm_RFP'], sub['step'], s=8, color=Q1_COL[grp], alpha=0.4, lw=0)
            xx = np.linspace(sub['cm_RFP'].quantile(0.02), sub['cm_RFP'].quantile(0.98), 50)
            ax.plot(xx, b0 + b1 * xx, color=Q1_COL[grp], lw=2.2,
                    label=f'{Q1_LAB[grp]} (n={len(sub)}), slope {b1:+.2f}')
        ax.axhline(0, color='#999', lw=0.8, ls='--')
        ax.set_xlabel('Basal expression: No MYT1L (log2)')
        ax.set_ylabel(f'Step = No MYT1L - {BIN1} (log2)')
        ax.legend(fontsize=7.8, frameon=False, loc='upper left')
        ax.set_title(f'{g}  4. Step vs basal (No MYT1L) expression\n(lines = least squares)',
                     loc='left', fontsize=10)
    fig.suptitle(f'B.  Step versus expression level: {subset_name}', fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p = os.path.join(FIG, fname)
    fig.savefig(p, dpi=160); plt.close(fig)
    return p


def fig_q1c(tabs, shufs, gee_lines):
    """Panel C: stacked direction bars, then the same split by step dominance."""
    seg2 = [('Repressed', False, 'Repressed', fs.REP),
            ('Activated', False, 'Activated', fs.ACT)]
    seg4 = [('Repressed', True, 'Repressed, step-dominant', fs.REP),
            ('Repressed', False, 'Repressed, not step-dominant', fs.REP_LIGHT),
            ('Activated', False, 'Activated, not step-dominant', fs.ACT_LIGHT),
            ('Activated', True, 'Activated, step-dominant', fs.ACT)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for r, g in enumerate(GENOTYPES):
        d = _q1_frame(tabs, shufs, g)
        for c, (segs, use_dom) in enumerate(((seg2, False), (seg4, True))):
            ax = axes[r, c]
            for k, grp in enumerate(Q1_GROUPS):
                sub_all = d[d.q1_group == grp]
                sub = sub_all[sub_all['direction'].notna()]      # ambiguous (halves disagree) excluded
                n_amb = int((sub_all['agree'] == 'Ambiguous').sum())
                bottom = 0.0
                for direction, dom, lab, col in segs:
                    m = sub['direction'] == direction
                    if use_dom:
                        m &= sub['step_dominant'] == dom
                    frac = m.mean()
                    ax.bar(k, frac, bottom=bottom, width=0.62, color=col, edgecolor='white', lw=1.5,
                           label=lab if k == 0 else None)
                    if frac >= 0.04:
                        ax.text(k, bottom + frac / 2, f'{frac:.0%}', ha='center', va='center', fontsize=9,
                                color='white' if col in (fs.REP, fs.ACT) else '#222')
                    bottom += frac
                ax.text(k, -0.03, f'n={len(sub)} ({n_amb} amb.)', ha='center', va='top', fontsize=8,
                        color='#555', transform=ax.get_xaxis_transform())
            ax.set_xticks(range(len(Q1_GROUPS)))
            ax.set_xticklabels([Q1_LAB[x].replace(' (', '\n(') for x in Q1_GROUPS], fontsize=9)
            ax.tick_params(axis='x', pad=16)
            ax.set_ylim(0, 1); ax.set_ylabel('Proportion of elements\nwith a reproducible direction')
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
            ttl = ('Direction of the step' if not use_dom else
                   'Direction, split by step dominance')
            note = (f'\n{gee_lines.get((g, "repressed"), "")}' if not use_dom else
                    f'\n{gee_lines.get((g, "step_dominant"), "")}')
            ax.set_title(f'{g}  {ttl}{note}', loc='left', fontsize=9.5)
    fig.suptitle('C.  Reproducibly repressed vs activated elements, RIS vs RLS families: direction called in each '
                 'half of the replicates;\nelements whose halves disagree are ambiguous ("amb.") and excluded.\n'
                 'Step-dominant = the No MYT1L -> bin 1 change is larger than the whole spread across the '
                 'six MYT1L bins (the element has done its moving by bin 1).',
                 fontsize=10.5, x=0.01, ha='left')
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p = os.path.join(FIG, 'Q1C_direction_and_step_dominance.png')
    fig.savefig(p, dpi=160); plt.close(fig)
    return p


def q1c_labels(tabs):
    out = {}
    for g in GENOTYPES:
        fam = responsive(tabs[g])
        fam = fam[fam.type.isin(MOTIF_TYPES) & fam.direction.notna()].assign(    # same elements as the bars
            step_dominant=lambda x: x.step_dominant.astype(float))
        for y, lab in (('repressed', 'repressed'), ('step_dominant', 'step-dominant')):
            diff, pp = locus_perm_diff(fam.assign(_flag=fam.cls == 'RIS'), y, '_flag')
            out[(g, y)] = (f'{lab}: RIS - RLS {diff * 100:+.0f} percentage points, '
                           f'{_p_txt(pp)} (family permutation)')
    return out


def fig_types(tabs, shufs, stats_rows):
    """Q2: step by element type, each type split into RIS vs RLS (bound-no-motif and open chromatin
    classified on their own data); shuffled shown once as the reference.  Brackets: RIS vs RLS
    within type.  Title block: element types compared within RIS."""
    st = pd.DataFrame(stats_rows)
    fig, axes = plt.subplots(2, 1, figsize=(12, 11), sharey=True)
    allv = pd.concat([responsive(tabs[g]) for g in GENOTYPES] + [shufs[g] for g in GENOTYPES]).step
    ymax, ymin = allv.max(), allv.min()
    dy = 0.08 * (ymax - ymin)
    DX, GAP, W = 0.5, 0.12, 0.2             # within-type spacing, extra gap between types, strip half-width
    effect_lines = []
    for r, g in enumerate(GENOTYPES):
        ax = axes[r]
        d = pd.concat([responsive(tabs[g]), shufs[g]], ignore_index=True).dropna(subset=['step'])
        xt, xl = [], []
        x = 0
        for t in TYPE_ORDER + ['Shuffled Control']:
            start = x
            if t != 'Shuffled Control':
                for grp in RESP:
                    sub = d[(d.type == t) & (d.cls == grp)]
                    _strip(ax, sub['step'], x, Q1_COL[grp], width=W, s=5)
                    ax.text(x, -0.02, f'n={len(sub)}', transform=ax.get_xaxis_transform(), ha='center',
                            va='top', fontsize=7, color='#666')
                    x += DX
                s = st[(st.contrast == f'{g} Q2 {t}: RIS vs RLS') & (st.metric == 'step')]
                if len(s):
                    s = s.iloc[0]
                    col = '#111' if s.p_locus < 0.05 else '#9a9a9a'
                    y = ymax + dy * 0.6
                    ax.plot([start, start, start + DX, start + DX], [y - dy * 0.3, y, y, y - dy * 0.3],
                            color=col, lw=1.1)
                    ax.text(start + DX / 2, y + dy * 0.08, _p_txt(s.p_locus), ha='center', va='bottom',
                            fontsize=8.5, color=col)
            else:
                sub = d[d.type == t]
                _strip(ax, sub['step'], x, Q1_COL['Shuffled'], width=W, s=5)
                ax.text(x, -0.02, f'n={len(sub)}', transform=ax.get_xaxis_transform(), ha='center',
                        va='top', fontsize=7, color='#666')
                x += DX
            xt.append((start + x - DX) / 2)
            xl.append({'MYT1L-bound, no motif': 'MYT1L-bound, no motif',
                       'Open Chromatin Control': 'Open chromatin',
                       'Shuffled Control': 'Shuffled (all)'}.get(t, t))
            x += GAP
        eff = []
        for t in TYPE_ORDER[1:]:
            s = st[(st.contrast == f'{g} Q2 within RIS: Unperturbed vs {t}') & (st.metric == 'step')]
            if len(s):
                s = s.iloc[0]
                eff.append(f'vs {t}: {s["diff"]:+.3f}, {_p_txt(s.p_locus)}')
        effect_lines.append(f'{g}  RIS, Unperturbed minus:  ' + ';  '.join(eff[:2])
                            + '\n        ' + ';  '.join(eff[2:]))
        ax.axhline(0, color='#999', lw=0.8, ls='--')
        ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=9.5, rotation=30, ha='right',
                                              rotation_mode='anchor')
        ax.tick_params(axis='x', pad=16)
        ax.set_xlim(-DX * 0.8, x - GAP - DX + DX * 0.8)
        ax.set_ylim(ymin - 0.05 * (ymax - ymin), ymax + dy * 1.6)
        ax.set_ylabel(f'Step = No MYT1L - {BIN1}')
        ax.set_title(f'{g}', loc='left', fontsize=11, fontweight='bold')
    h = [plt.Line2D([], [], marker='o', ls='', color=Q1_COL[k], label=Q1_LAB[k]) for k in RESP]
    axes[0].legend(handles=h, fontsize=9, frameon=False, loc='lower right')
    fig.suptitle('Q2  Step by element type: Responsive immediate (RIS) vs Responsive late (RLS); '
                 'Nonresponsive elements not shown\n'
                 'Perturbed children take their parent\'s class; MYT1L-bound no-motif and open-chromatin '
                 'elements are classified on their own data. Bar = median, diamond = mean.\n'
                 'Brackets: RIS vs RLS within type, p from permuting class labels across families; '
                 'grey = not significant.\n'
                 'Element types within RIS (difference in mean step, GEE clustered by locus):\n'
                 + '\n'.join(effect_lines),
                 fontsize=9.5, x=0.01, ha='left')
    fig.subplots_adjust(top=0.81, bottom=0.12, left=0.08, right=0.99, hspace=0.5)
    p = os.path.join(FIG, 'Q2_step_by_type_RIS_vs_RLS.png')
    fig.savefig(p, dpi=160); plt.close(fig)
    return p


Q3_BLOCKS = [('All motif families', MOTIF_TYPES), ('Unperturbed', ['Unperturbed']),
             ('Partially Perturbed', ['Partially Perturbed']), ('Fully Perturbed', ['Fully Perturbed']),
             ('MYT1L-bound, no motif', ['MYT1L-bound, no motif']),
             ('Open chromatin', ['Open Chromatin Control'])]
Q3_CONTROLS = [('Shuffled (all; normaliser)', 'Shuffled Control')]


MIN_DIR = 3          # elements needed to plot a direction group and to test it


def agreement(df):
    """Reproducible direction from the two replicate halves (odd / even replicate numbers):
    Repressed = both half-steps > 0, Activated = both < 0, Ambiguous = halves disagree (excluded).
    Proportions, sizes and tests in Q3 all use these calls."""
    d = df.dropna(subset=['stepA', 'stepB', 'step'])
    a = np.select([(d.stepA > 0) & (d.stepB > 0), (d.stepA < 0) & (d.stepB < 0)],
                  ['Repressed', 'Activated'], 'Ambiguous')
    return d.assign(agree=a, rep=(a == 'Repressed').astype(float))


def q3_tables(tabs, shufs):
    """Per row (block x class, or control): counts of reproducibly repressed / activated / ambiguous
    elements, share repressed among the agreeing ones (family-bootstrap CI), and the mean step of
    each agreeing direction (all replicates; selected on the same data, so sizes are not held-out).
    Per block, RIS vs RLS by family permutation: share repressed, and size within each direction
    (when both classes have >= MIN_DIR agreeing elements)."""
    rows, tests = [], []
    for g in GENOTYPES:
        d_all = agreement(pd.concat([responsive(tabs[g]), shufs[g]], ignore_index=True))
        entries = [(blk, grp, d_all[d_all.type.isin(types) & (d_all.cls == grp)])
                   for blk, types in Q3_BLOCKS for grp in RESP]
        entries += [(lab, None, d_all[d_all.type == t]) for lab, t in Q3_CONTROLS]
        for blk, grp, sub in entries:
            cl = sub[sub.agree != 'Ambiguous']
            m, lo, hi = cluster_boot_mean(cl, 'rep')
            r = dict(genotype=g, block=blk, group=grp or 'control', n=len(sub),
                     n_families=sub.locus.nunique(), n_repressed=int((sub.agree == 'Repressed').sum()),
                     n_activated=int((sub.agree == 'Activated').sum()),
                     n_ambiguous=int((sub.agree == 'Ambiguous').sum()),
                     frac_repressed=m, frac_lo=lo, frac_hi=hi)
            for dname in ('Repressed', 'Activated'):
                h = sub[sub.agree == dname]
                sm_, slo, shi = cluster_boot_mean(h, 'step') if len(h) >= MIN_DIR else (np.nan,) * 3
                r.update({f'size_{dname}': sm_, f'size_{dname}_lo': slo, f'size_{dname}_hi': shi})
            rows.append(r)
        for blk, types in Q3_BLOCKS:
            pair = d_all[d_all.type.isin(types) & d_all.cls.isin(RESP)].assign(_flag=lambda x: x.cls == 'RIS')
            t = dict(genotype=g, block=blk, share_repressed_diff=np.nan, p_share_repressed=np.nan)
            cl = pair[pair.agree != 'Ambiguous']
            if cl._flag.sum() >= MIN_DIR and (~cl._flag).sum() >= MIN_DIR:
                diff, pp = locus_perm_diff(cl, 'rep', '_flag')
                t.update(share_repressed_diff=diff, p_share_repressed=pp)
            for dname in ('Repressed', 'Activated'):
                h = pair[pair.agree == dname]
                if h._flag.sum() >= MIN_DIR and (~h._flag).sum() >= MIN_DIR:
                    diff, pp = locus_perm_diff(h, 'step', '_flag')
                else:
                    diff, pp = np.nan, np.nan
                t.update({f'size_{dname}_diff': diff, f'p_size_{dname}': pp})
            tests.append(t)
    rows, tests = pd.DataFrame(rows), pd.DataFrame(tests)
    rows.to_csv(os.path.join(RES, 'Q3_direction_and_step_size.csv'), index=False)
    tests.to_csv(os.path.join(RES, 'Q3_direction_tests.csv'), index=False)
    return rows, tests


def _q3_layout(rows_g):
    """y position for each row: pairs within a block, a gap between blocks."""
    ys, y = [], 0.0
    prev = None
    for r in rows_g.itertuples():
        if prev is not None:
            y -= 1.0 if r.block == prev else 1.7
        ys.append(y)
        prev = r.block
    return np.array(ys)


def _q3_labels(rows_g):
    return [(f'{r.block}: {r.group}' if r.group in RESP else r.block)
            + f'  (n={r.n}; {r.n_ambiguous} ambiguous)' for r in rows_g.itertuples()]


def _vbracket(ax, x, y1, y2, text, sig, side='right', w=0.012, fs=8.5):
    col = '#111' if sig else '#9a9a9a'
    s = 1 if side == 'right' else -1
    ax.plot([x, x + s * w, x + s * w, x], [y1, y1, y2, y2], color=col, lw=1.1, clip_on=False)
    ax.text(x + s * w * 1.6, (y1 + y2) / 2, text, ha='left' if side == 'right' else 'right',
            va='center', fontsize=fs, color=col, clip_on=False)


def fig_q3(rows, tests, title=True, ext='png'):
    """Left: mean step of reproducibly repressed / activated elements; right: share repressed among
    them.  Both from the same agreement calls (see agreement()).  Plotted on the change scale
    delta = -step = MYT1L bin 1 - No MYT1L, so repression sits below 0 and activation above it."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 15), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for r, g in enumerate(GENOTYPES):
        rg = rows[rows.genotype == g].reset_index(drop=True)
        tg = tests[tests.genotype == g].set_index('block')
        y = _q3_layout(rg)
        ylim = (y.min() - 0.7, y.max() + 0.7)
        labs = _q3_labels(rg)
        pairs = [(blk, y[rg.index[(rg.block == blk) & (rg.group == 'RIS')][0]],
                  y[rg.index[(rg.block == blk) & (rg.group == 'RLS')][0]]) for blk, _ in Q3_BLOCKS]

        ax = axes[r, 0]
        dm = {d: -rg[f'size_{d}'] for d in ('Repressed', 'Activated')}          # change = -step
        dlo = {d: -rg[f'size_{d}_hi'] for d in dm}
        dhi = {d: -rg[f'size_{d}_lo'] for d in dm}
        for off, dname in ((0.17, 'Repressed'), (-0.17, 'Activated')):
            m = dm[dname]
            ax.errorbar(m, y + off, xerr=[m - dlo[dname], dhi[dname] - m],
                        fmt='o', ms=6, color=DIR_COL[dname], capsize=3, lw=1.3,
                        label=dname.lower() if r == 0 else None)
        hi_all = np.nanmax(pd.concat([dhi['Repressed'], dhi['Activated']]).to_numpy())
        lo_all = np.nanmin(pd.concat([dlo['Repressed'], dlo['Activated']]).to_numpy())
        span = hi_all - lo_all
        for yy, row, m in zip(y, rg.itertuples(), dm['Activated']):
            if np.isfinite(m):
                ax.text(dhi['Activated'][rg.index[rg.block.eq(row.block) & rg.group.eq(row.group)][0]]
                        + 0.015 * span, yy - 0.17, f'n={row.n_activated}', va='center', fontsize=7.5,
                        color=DIR_COL['Activated'])
            else:
                ax.text(0.02 * span, yy - 0.17, f'activated: n={row.n_activated} (<{MIN_DIR}, not shown)',
                        va='center', fontsize=7.5, color='#888')
        ax.axvline(0, color='#999', lw=0.8, ls='--')
        for blk, y1, y2 in pairs:
            sel = rg.block == blk
            p = tg.loc[blk, 'p_size_Repressed']
            if np.isfinite(p):
                xl = np.nanmin(dlo['Repressed'][sel]) - 0.02 * span
                _vbracket(ax, xl, y1 + 0.17, y2 + 0.17, _p_txt(p), p < 0.05, side='left', w=0.012 * span)
            p = tg.loc[blk, 'p_size_Activated']
            if np.isfinite(p):
                xr = np.nanmax(dhi['Activated'][sel]) + 0.12 * span
                _vbracket(ax, xr, y1 - 0.17, y2 - 0.17, _p_txt(p), p < 0.05, side='right', w=0.012 * span)
        ax.set_xlim(lo_all - 0.3 * span, hi_all + 0.45 * span)
        ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8.5)
        ax.set_ylim(ylim)
        ax.set_xlabel(f'Change = {BIN1} - No MYT1L   (< 0 repressed, > 0 activated)')
        ax.set_title(g, loc='left', fontsize=11, fontweight='bold')
        if r == 0:
            ax.legend(fontsize=8.5, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.1), ncol=2)

        ax = axes[r, 1]
        ax.barh(y, rg.frac_repressed, color=DIR_COL['Repressed'], height=0.72, edgecolor='white', lw=1.5,
                label='repressed')
        ax.barh(y, 1 - rg.frac_repressed, left=rg.frac_repressed, color=DIR_COL['Activated'], height=0.72,
                edgecolor='white', lw=1.5, label='activated')
        ax.errorbar(rg.frac_repressed, y, xerr=[rg.frac_repressed - rg.frac_lo, rg.frac_hi - rg.frac_repressed],
                    fmt='none', color='#111', capsize=3, lw=1)
        for yy, row in zip(y, rg.itertuples()):
            if np.isfinite(row.frac_repressed):
                ax.text(0.02, yy, f'{row.frac_repressed:.0%}  ({row.n_repressed}/{row.n_repressed + row.n_activated})',
                        va='center', ha='left', fontsize=8.5, color='white')
        for blk, y1, y2 in pairs:
            p = tg.loc[blk, 'p_share_repressed']
            if np.isfinite(p):
                _vbracket(ax, 1.02, y1, y2, _p_txt(p), p < 0.05)
        ax.set_yticks(y); ax.set_yticklabels([])
        ax.set_ylim(ylim)
        ax.set_xlim(0, 1); ax.set_xlabel('Proportion of elements')
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(g, loc='left', fontsize=11, fontweight='bold')
        if r == 0:
            ax.legend(fontsize=8.5, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.1), ncol=2)
    if title:
        fig.suptitle('Q3  Repressed vs activated elements: Responsive immediate (RIS) vs Responsive late (RLS); '
                     'Nonresponsive elements not shown.\n'
                     'Direction is called on each half of the replicates (odd / even replicate numbers): '
                     'reproducibly repressed = both halves > 0, reproducibly activated = both < 0;\n'
                     'elements whose halves disagree are ambiguous and excluded from both panels. '
                     'Sizes use all replicates of the same elements, so they are not held-out estimates.\n'
                     'Change = MYT1L bin 1 - No MYT1L (= -step), so repression is below 0 and activation above it.',
                     fontsize=9.5, x=0.01, ha='left')
    fig.subplots_adjust(top=0.88 if title else 0.93, bottom=0.05, left=0.22, right=0.93, wspace=0.08, hspace=0.25)
    for i, (ax, letter) in enumerate(zip(axes.flat, 'ABCD')):
        pos = ax.get_position()
        x = 0.01 if i % 2 == 0 else pos.x0 - 0.035
        fig.text(x, pos.y1 + 0.035, letter, fontsize=16, fontweight='bold', va='top', ha='left')
    p = os.path.join(FIG, f'Q3_direction_and_crossfit_effect_size{"" if title else "_notitle"}.{ext}')
    fig.savefig(p, dpi=160); plt.close(fig)
    return p


def _geno_by_type(ax, tabs, own):
    """Step by element type, WT next to G527R, within RIS and within RLS (each genotype's own
    classes).  Brackets: WT vs G527R, GEE clustered by locus (own-class table)."""
    long = pd.concat([responsive(tabs[g]) for g in GENOTYPES], ignore_index=True)
    ymax, ymin = long.step.max(), long.step.min()
    dy = 0.07 * (ymax - ymin)
    xt, xl, x0 = [], [], 0.0
    short = {'MYT1L-bound, no motif': 'MYT1L-bound, no motif', 'Open Chromatin Control': 'Open chromatin'}
    for t in TYPE_ORDER:
        for k, c in enumerate(RESP):
            base = x0 + k * 1.15
            for m, g in enumerate(GENOTYPES):
                v = long.loc[(long.type == t) & (long.cls == c) & (long.genotype == g), 'step']
                # class colour (RIS / RLS); G527R the same colour, more transparent
                sh = 1.0 if g == 'WT' else fs.G527R_ALPHA
                _strip(ax, v, base + m * 0.45, Q1_COL[c], width=0.17, s=3, alpha=0.6 * sh,
                       body_alpha=0.3 * sh)
            r = own[(own.cls == c) & (own.type == t)]
            if len(r):
                p = r.iloc[0].p_gee
                col = '#111' if p < 0.05 else '#9a9a9a'
                y = ymax + dy * (0.6 + k * 1.3)
                ax.plot([base, base, base + 0.45, base + 0.45], [y - dy * 0.3, y, y, y - dy * 0.3],
                        color=col, lw=1)
                ax.text(base + 0.225, y + dy * 0.05, _p_txt(p), ha='center', va='bottom', fontsize=7.5,
                        color=col)
        xt.append(x0 + 0.8)
        xl.append(short.get(t, t))
        x0 += 2.6
    ax.axhline(0, color='#999', lw=0.8, ls='--')
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=9, rotation=30, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', pad=3)
    ax.set_xlim(-0.4, x0 - 2.6 + 2.0)
    ax.set_ylim(ymin - 0.05 * (ymax - ymin), ymax + dy * 3.3)
    ax.set_ylabel(STEP_LAB)
    ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', ms=4, color=Q1_COL[c], mec='none',
                                  alpha=1.0 if g == 'WT' else fs.G527R_ALPHA, label=f'{c}, {g}')
                       for c in RESP for g in GENOTYPES],
              fontsize=8.5, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title('Step by element type, WT vs G527R within RIS and within RLS\n'
                 "(each genotype's own classes; brackets: GEE clustered by locus)", loc='left', fontsize=9.5)


def fig_genotype(tabs, j, g4, own, q3rows, ct, axes=None):
    """Q4.  `axes`: optional dict of 8 axes (keys M..T) to draw into (the composite figure);
    otherwise a standalone figure is made and saved."""
    standalone = axes is None
    if standalone:
        fig = plt.figure(figsize=(22, 11.5))
        gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.42, wspace=0.32)
        gsb = gs[1, :].subgridspec(1, 4, width_ratios=[1.7, 1.2, 1.0, 0.55], wspace=0.9)
        axes = dict(zip('MNOP', [fig.add_subplot(gs[0, k]) for k in range(4)]))
        axes.update(dict(zip('QRST', [fig.add_subplot(gsb[k]) for k in range(4)])))
    jj = j.dropna(subset=['step_WT', 'step_G527R'])
    bg = jj[jj.category.isin(PAIR_CATS)]
    lim = np.nanpercentile(np.r_[bg.step_WT, bg.step_G527R], [0.5, 99.5])
    lim = (lim[0] - 0.05, lim[1] + 0.05)
    for k, cat in zip('MNOP', PAIR_CATS):
        ax = axes[k]
        ax.scatter(bg.step_WT, bg.step_G527R, s=4, color='#cfcfcf', lw=0, zorder=1)
        s = bg[bg.category == cat]
        ax.scatter(s.step_WT, s.step_G527R, s=8, color=Q1_COL[cat.split(' / ')[0]], alpha=0.55, lw=0, zorder=2)
        ax.plot(lim, lim, color='#777', lw=0.8, ls='--')
        ax.axhline(0, color='#bbb', lw=0.6)
        ax.axvline(0, color='#bbb', lw=0.6)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        rho = stats.spearmanr(s.step_WT, s.step_G527R).correlation if len(s) > 3 else np.nan
        ax.text(0.03, 0.97, f'WT {cat.split(" / ")[0]}, G527R {cat.split(" / ")[1]}\n'
                f'rho={rho:.2f}', transform=ax.transAxes,
                va='top', ha='left', fontsize=9)
        ax.set_xlabel('WT step')
        ax.set_ylabel('G527R step')
    axes['M'].legend(handles=[
        plt.Line2D([], [], marker='o', ls='', color='#cfcfcf', ms=5, label='Responsive in both (all pairs)'),
        plt.Line2D([], [], marker='o', ls='', color=Q1_COL['RIS'], ms=5, label='This class pair, RIS in WT'),
        plt.Line2D([], [], marker='o', ls='', color=Q1_COL['RLS'], ms=5, label='This class pair, RLS in WT'),
        plt.Line2D([], [], color='#777', ls='--', label='Equal step')],
        loc='lower right', fontsize=7.5, frameon=False)

    _geno_by_type(axes['Q'], tabs, own)

    # paired difference by class pair and by type (RIS in both)
    ax = axes['R']
    sub = g4[g4.contrast.str.contains('by class')].reset_index(drop=True)
    sub2 = g4[g4.contrast.str.contains('by type')].reset_index(drop=True)
    allr = pd.concat([sub, sub2], ignore_index=True)
    y = np.arange(len(allr))[::-1]
    for yy, r in zip(y, allr.itertuples()):     # element-type rows in the type colour
        ax.errorbar([r.diff], [yy], xerr=[[r.diff - r.diff_lo], [r.diff_hi - r.diff]],
                    fmt='o', color=TYPE_COL.get(r.group, '#222'), capsize=3)
    ax.axvline(0, color='#999', lw=0.8, ls='--')
    ax.axhline(len(allr) - len(sub) - 0.5, color='#ddd', lw=1)
    ax.set_yticks(y)
    lab = [f'WT {r.group.split(" / ")[0]} / G527R {r.group.split(" / ")[1]}' if '/' in r.group
           else f'WT RIS / G527R RIS: {r.group}' for r in allr.itertuples()]
    ax.set_yticklabels([f'{l}, {_p_txt(r.p_wilcoxon_locus_means)}' for l, r in zip(lab, allr.itertuples())],
                       fontsize=7.5)
    ax.set_xlabel('WT step - G527R step (paired elements)')
    ax.set_title('Paired genotype difference (elements responsive in both)\n'
                 'Top: class pair; bottom: element type, RIS in both\n'
                 'p = Wilcoxon signed-rank on per-locus mean differences', loc='left', fontsize=9)

    ax = axes['S']
    piv = q3rows.copy()
    piv['lab'] = [(f'{r.block}: {r.group}' if r.group in RESP else r.block) for r in piv.itertuples()]
    labs = list(dict.fromkeys(piv['lab']))
    y = np.arange(len(labs))[::-1]
    for off, g in ((0.15, 'WT'), (-0.15, 'G527R')):
        q = piv[piv.genotype == g].set_index('lab').reindex(labs)
        ax.errorbar(q.frac_repressed, y + off, xerr=[q.frac_repressed - q.frac_lo,
                                                     q.frac_hi - q.frac_repressed],
                    fmt='o', ms=5, color=DIR_COL['Repressed'], capsize=2, label=g,
                    alpha=1.0 if g == 'WT' else fs.G527R_ALPHA)   # repressed: blue; G527R shaded
    ax.axvline(0.5, color='#999', lw=0.8, ls='--')
    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=7.5)
    ax.set_xlabel('Fraction repressed')
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Direction by genotype (95% CI)\n(each genotype's own RIS / RLS classes)",
                 loc='left', fontsize=9.5)

    ax = axes['T']
    ctn = ct.reindex(index=['Repressed', 'Activated'], columns=['Repressed', 'Activated']).fillna(0)
    ax.imshow(ctn.values / ctn.values.sum(), cmap='Greys', vmin=0, vmax=0.9)
    for a in range(2):
        for b in range(2):
            v = ctn.values[a, b]
            ax.text(b, a, f'{int(v)}\n{v / ctn.values.sum():.0%}', ha='center', va='center',
                    color='white' if v / ctn.values.sum() > 0.45 else '#111', fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Repressed', 'Activated'], rotation=90)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Repressed', 'Activated'])
    ax.set_xlabel('G527R')
    ax.set_ylabel('WT')
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('Direction concordance\n(responsive, reproducible\ndirection in both)', loc='left', fontsize=9.5)
    if not standalone:
        return None
    fig.suptitle('Q4  WT vs G527R step in responsive elements (RIS / RLS; Nonresponsive excluded)',
                 fontsize=12, x=0.01, ha='left')
    p = os.path.join(FIG, 'Q4_genotype_comparison.png')
    fig.savefig(p, dpi=160, bbox_inches='tight')
    plt.close(fig)
    return p


def fig_profiles(tabs, shufs):
    """Mean expression per condition for exactly the Q1A groups."""
    x = np.arange(len(CONDS))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, g in zip(axes, GENOTYPES):
        d = _q1_frame(tabs, shufs, g)
        for grp in Q1_GROUPS:
            sub = d[d.q1_group == grp]
            m = np.array([cluster_boot_mean(sub, f'cm_{k}') for k in CONDS])
            fam = '' if grp == 'Shuffled' else f', {sub.locus.nunique()} families'
            ax.plot(x, m[:, 0], marker='o', ms=6, lw=2, color=Q1_COL[grp],
                    label=f'{Q1_LAB[grp]} (n={len(sub)}{fam})')
            ax.fill_between(x, m[:, 1], m[:, 2], color=Q1_COL[grp], alpha=0.15, lw=0)
        ax.axvspan(-0.2, 1.2, color='#000', alpha=0.04)
        ax.text(0.5, 0.98, 'step', transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=8.5, color='#555')
        ax.set_xticks(x); ax.set_xticklabels([condition_label(k) for k in CONDS], rotation=30, ha='right')
        ax.set_title(g, loc='left', fontsize=11)
        ax.legend(fontsize=8.5, frameon=False, loc='lower right')
        ax.set_ylabel('log2(RNA/DNA)')
    fig.suptitle('Expression trajectories of the Panel A groups (RIS and RLS motif families, shuffled controls)\n'
                 'Mean shuffled-normalised expression; band = 95% family-bootstrap CI', fontsize=11.5, x=0.01,
                 ha='left')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = os.path.join(FIG, 'Q1_condition_trajectories.png')
    fig.savefig(p, dpi=160); plt.close(fig)
    return p


# ---------------------------------------------------------------------------- main
def prepare():
    """Classification, step tables and every statistic, in a fixed order (the figure-panel
    script calls this too, so its RNG draws match main())."""
    tabs, shufs, ctabs, stat_rows, gee_tabs, lines = {}, {}, {}, [], [], []
    for g in GENOTYPES:
        full, shuf = load_matrices(g)
        ctab = classify_elements(g, full, shuf)
        ctabs[g] = ctab
        tab, reps = element_table(g, full, ctab)
        tabs[g] = tab
        shufs[g] = shuffled_table(g, shuf, ctab)
        cc = class_counts(ctab)
        lines.append(f'{g}: six-bin KW check vs basic_response: {ctab.attrs["kw_check"]}')
        lines.append(f'{g}: classes per element tested (alpha={ALPHA}; parents and own-classified controls):')
        lines.append(cc[['NR', 'RIS', 'RLS', 'Ambiguous', 'n_tested', 'frac_RIS', 'frac_RLS',
                         'frac_Ambiguous']].to_string(float_format=lambda v: f'{v:.2f}'))
        amb = ctab[(ctab.cls == 'Ambiguous') & ctab.index.isin(WITH_MOTIF)]
        lines.append(f'{g}: Ambiguous parents EXCLUDED: {len(amb)} '
                     f'({tab.loc[tab.locus.isin({locus_of(i) for i in amb.index})].shape[0]} family elements)')
        lines.append(f'{g}: paired reps {reps}; elements with step: {tab.step.notna().sum()}/{len(tab)}')
        lines.append(tab.groupby(['type', 'cls']).size().unstack(fill_value=0).to_string())
        r, gt, ln = analyse_genotype(tab)
        stat_rows += r; gee_tabs += gt; lines += ln
        lines.append('')

    dsum = []
    for g in GENOTYPES:
        d = responsive(tabs[g])
        a = direction_summary(d[d.type.isin(MOTIF_TYPES)].assign(type='All motif families'),
                              ['genotype', 'type', 'cls'])
        order = {t: k for k, t in enumerate(TYPE_ORDER)}
        b = direction_summary(d, ['genotype', 'type', 'cls'])
        b = b.assign(_o=b['type'].map(order)).sort_values(['_o', 'cls']).drop(columns='_o')
        dsum.append(pd.concat([a, b], ignore_index=True))
    dirsum = pd.concat(dsum, ignore_index=True)

    j = genotype_frame(tabs)
    r4, own, gt4, ln4, ct, ct_sig = analyse_genotypes(tabs, j)
    gee_tabs += gt4; lines += ln4
    g4 = pd.DataFrame(r4)
    labels = q1c_labels(tabs)
    q3rows, q3tests = q3_tables(tabs, shufs)
    return dict(tabs=tabs, shufs=shufs, ctabs=ctabs, stat_rows=stat_rows, gee_tabs=gee_tabs,
                lines=lines, dirsum=dirsum, j=j, g4=g4, own=own, ct=ct, ct_sig=ct_sig,
                q1c_labels=labels, q3rows=q3rows, q3tests=q3tests)


def main():
    P = prepare()
    tabs, shufs = P['tabs'], P['shufs']
    pd.concat(list(tabs.values()) + list(shufs.values())).to_csv(
        os.path.join(RES, 'per_element_step.csv'), index=False)
    pd.concat([c.assign(genotype=g) for g, c in P['ctabs'].items()]).to_csv(
        os.path.join(RES, 'response_class_per_tested_element.csv'))
    pd.concat([class_counts(c).assign(genotype=g) for g, c in P['ctabs'].items()]).to_csv(
        os.path.join(RES, 'class_counts.csv'))
    P['j'].to_csv(os.path.join(RES, 'per_element_step_WT_vs_G527R.csv'), index=False)
    pd.DataFrame(P['stat_rows']).to_csv(os.path.join(RES, 'contrasts_Q1_Q2_Q3.csv'), index=False)
    P['dirsum'].to_csv(os.path.join(RES, 'direction_summary_Q3.csv'), index=False)
    P['g4'].to_csv(os.path.join(RES, 'genotype_paired_Q4.csv'), index=False)
    P['own'].to_csv(os.path.join(RES, 'genotype_own_class_Q4.csv'), index=False)
    pd.concat(P['gee_tabs']).to_csv(os.path.join(RES, 'gee_models.csv'), index=False)
    P['ct'].to_csv(os.path.join(RES, 'direction_concordance_WT_vs_G527R.csv'))
    P['ct_sig'].to_csv(os.path.join(RES, 'direction_concordance_sig_WT_vs_G527R.csv'))

    for stale in ('Q1_bulk_step_responsive_vs_not.png', 'Q1A_step_responsive_vs_did_not_pass.png',
                  'Q2_step_by_type_responsive_vs_not.png'):
        if os.path.exists(os.path.join(FIG, stale)):
            os.remove(os.path.join(FIG, stale))      # pass/fail versions are archived
    figs = [fig_q1a(tabs, shufs, P['stat_rows']),
            fig_q1b(tabs, 'Unperturbed elements only', ['Unperturbed'],
                    'Q1B_step_vs_expression_unperturbed.png'),
            fig_q1b(tabs, 'Unperturbed + perturbed elements (all motif families)', MOTIF_TYPES,
                    'Q1B_step_vs_expression_unperturbed_plus_perturbed.png'),
            fig_q1c(tabs, shufs, P['q1c_labels']),
            fig_profiles(tabs, shufs), fig_types(tabs, shufs, P['stat_rows']),
            fig_q3(P['q3rows'], P['q3tests']), fig_q3(P['q3rows'], P['q3tests'], title=False, ext='pdf'),
            fig_genotype(tabs, P['j'], P['g4'], P['own'], P['q3rows'], P['ct'])]
    lines = P['lines'] + ['', 'Direction concordance, paired-t p<0.05 calls, responsive in both '
                          '(rows WT, cols G527R):', P['ct_sig'].to_string()]
    with open(os.path.join(RES, 'summary.txt'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('\nwrote', *figs, sep='\n  ')


if __name__ == '__main__':
    main()
