# -*- coding: utf-8 -*-
#%%
# ---------- Approach 6: Plate calibration onto the all-genotype reference -----
#
# WHAT THIS DOES DIFFERENTLY FROM APPROACH 5
# ------------------------------------------
# Approach 5 fits  MYT1L_indiv ~ slope * MYT1L_sb  and then *reports*
# slope * MYT1L_sb.  The returned vector is therefore a rescaled copy of the
# reference plate: replicate 2 of the per-genotype plate contributes to the
# slope but contributes nothing to the exported concentrations, and the
# per-genotype plate's own replicate structure is discarded.
#
# Approach 6 inverts the direction of transfer.  The reference (all-genotype)
# plate defines the SCALE; the per-genotype plates supply the REPLICATES.
# Each per-genotype plate is mapped onto the reference scale by a single
# multiplicative plate factor, and both replicates are then averaged on that
# common scale.
#
# WHY A SINGLE SCALAR IS THE RIGHT MODEL
# --------------------------------------
# Let a_M, a_B be the per-channel gains (antibody lot, exposure, capillary
# efficiency) on plate a and b_M, b_B on plate b, for the same lysate:
#     (a_M * M) / (a_B * B)  ÷  (b_M * M) / (b_B * B)  =  (a_M/b_M)/(a_B/b_B)
# The sample-specific term M/B cancels exactly.  Whatever the individual
# channel gains are, the plate effect on the MYT1L/Bactin ratio collapses to
# one constant per plate -- i.e. an additive offset in log space.  This is why
# the factor is estimated in log space and why a per-condition correction is
# neither needed nor identifiable.
#
# ESTIMATOR
# ---------
#     log f_g = median over anchor conditions of  log( own_anchor / reference )
# Median rather than mean: robust to failed lanes and to the RFP lane, where
# MYT1L is near the detection floor and the ratio-of-ratios is unreliable.
#
# ANCHOR REPLICATE
# ----------------
# Only the replicate that was physically run on BOTH plates is a technical
# anchor.  The other replicate is a distinct biological sample; its deviation
# from the reference is signal, not plate effect, and must not enter the
# factor.  Replicate labels are not fully consistent between the two files
# (see the H542R RFP lane), so ANCHOR_REP='auto' picks, per genotype, the
# replicate whose log-ratio to the reference is most constant across bins --
# which is the operational definition of "same lysate, different plate".

import numpy as np
import pandas as pd
from scipy.stats import linregress

# ── config ───────────────────────────────────────────────────────────────────
ANCHOR_REP        = 'auto'   # 'auto', or dict e.g. {'WT':1,'H542R':1,'G527R':1}
FACTOR_CONDITIONS = CONDITION_ORDER[1:]   # bins only; RFP excluded (see below)
COMBINE           = 'geometric'           # 'geometric' (matches the multiplicative
                                          #  noise model) or 'arithmetic'
NONLINEARITY_WARN = 0.15     # warn if |log-log slope - 1| exceeds this
FACTOR_CV_WARN    = 25.0     # warn if the plate factor is this variable (%)


def _plate_factor(ref_by_cond, own_by_cond, conditions):
    """Median log-space factor own/ref over `conditions`. Returns (f, log2 resids)."""
    cs = [c for c in conditions
          if c in ref_by_cond.index and c in own_by_cond.index
          and np.isfinite(ref_by_cond[c]) and np.isfinite(own_by_cond[c])
          and ref_by_cond[c] > 0 and own_by_cond[c] > 0]
    if len(cs) < 3:
        return np.nan, {}, cs
    lr = np.log(np.array([own_by_cond[c] / ref_by_cond[c] for c in cs]))
    f = float(np.exp(np.median(lr)))
    resid = {c: float(np.log2((own_by_cond[c] / f) / ref_by_cond[c])) for c in cs}
    return f, resid, cs


# ── 1. reference plate ───────────────────────────────────────────────────────
ref = pd.read_csv(os.path.join(DATA_DIR, SINGLEBATCH_CSV))
ref['Genotype'] = ref['Sample'].apply(
    lambda s: next((g for p, g in SINGLEBATCH_GENOTYPE_PREFIXES.items()
                    if s.startswith(p + '_')), None))
ref['Condition']    = ref['Sample'].apply(extract_condition)
ref['MYT1L/Bactin'] = ref['MYT1L'] / ref['Bactin']
ref = ref[ref['Genotype'].notna()].copy()

ref_mb = (ref.groupby(['Genotype', 'Condition'])['MYT1L/Bactin']
             .mean().rename('ref_MB'))

# ── 2. per-genotype plates, replicate-resolved ───────────────────────────────
own = data[~data['Outlier_Bactin']].copy()
own['Rep'] = own['Sample'].str.extract(r'_[Rr]ep(\d+)$').astype(float)

# ── 3. estimate one plate factor per genotype ────────────────────────────────
plate_factors, factor_report = {}, []
for geno in ['WT', 'H542R', 'G527R']:
    if geno not in ref_mb.index.get_level_values(0):
        continue
    r = ref_mb.loc[geno]
    reps_avail = sorted(own.loc[own['Genotype'] == geno, 'Rep'].dropna().unique())

    candidates = {}
    for rp in reps_avail:
        o = (own[(own['Genotype'] == geno) & (own['Rep'] == rp)]
             .set_index('Condition')['MYT1L/Bactin'])
        f, resid, cs = _plate_factor(r, o, FACTOR_CONDITIONS)
        if not np.isfinite(f):
            continue
        spread = float(np.std(list(resid.values()), ddof=1))  # log2 SD of residuals
        candidates[rp] = dict(f=f, resid=resid, conds=cs, spread=spread, own=o)

    if not candidates:
        print(f"  [Approach 6] {geno}: no usable anchor replicate — skipped.")
        continue

    if ANCHOR_REP == 'auto':
        anchor = min(candidates, key=lambda k: candidates[k]['spread'])
    else:
        anchor = float(ANCHOR_REP[geno])

    c = candidates[anchor]
    plate_factors[geno] = c['f']

    # nonlinearity check: log(own) vs log(ref) should have slope 1
    x = np.log(np.array([r[k] for k in c['conds']]))
    y = np.log(np.array([c['own'][k] for k in c['conds']]))
    lr = linregress(x, y)
    fvals = np.array([c['own'][k] / r[k] for k in c['conds']])
    cv = 100 * fvals.std(ddof=1) / fvals.mean()

    factor_report.append(dict(
        Genotype=geno, anchor_rep=int(anchor), plate_factor=c['f'],
        factor_CV_pct=cv, loglog_slope=lr.slope,
        loglog_slope_CI=1.96 * lr.stderr, R2=lr.rvalue ** 2,
        resid_SD_log2=c['spread'], n_anchor=len(c['conds']),
        runner_up_spread=(min(v['spread'] for k, v in candidates.items()
                              if k != anchor) if len(candidates) > 1 else np.nan)))

factor_df = pd.DataFrame(factor_report)

print("\n" + "=" * 78)
print("APPROACH 6 — PLATE FACTORS (own plate -> all-genotype reference scale)")
print("=" * 78)
if len(factor_df):
    print(factor_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
for _, row in factor_df.iterrows():
    if abs(row['loglog_slope'] - 1) > NONLINEARITY_WARN:
        print(f"  WARNING {row['Genotype']}: log-log slope {row['loglog_slope']:.3f} "
              f"— plate effect is not a pure scalar (signal compression/saturation).")
    if row['factor_CV_pct'] > FACTOR_CV_WARN:
        print(f"  WARNING {row['Genotype']}: plate factor CV {row['factor_CV_pct']:.1f}% "
              f"— anchor replicate may not be the same lysate on both plates.")
    if np.isfinite(row['runner_up_spread']) and \
       row['runner_up_spread'] < row['resid_SD_log2'] * 1.3:
        print(f"  NOTE {row['Genotype']}: anchor assignment is ambiguous "
              f"(rep{row['anchor_rep']} SD={row['resid_SD_log2']:.3f} vs next "
              f"best {row['runner_up_spread']:.3f}) — verify sample identity.")

# ── 4. apply the factor to BOTH replicates, then combine ─────────────────────
cal_records = []
for geno, f in plate_factors.items():
    sub = own[own['Genotype'] == geno].copy()
    sub['cal_MB'] = sub['MYT1L/Bactin'] / f
    for cond_, g in sub.groupby('Condition', observed=True):
        v = g['cal_MB'].values
        v = v[np.isfinite(v) & (v > 0)]
        if len(v) == 0:
            continue
        if COMBINE == 'geometric':
            m   = float(np.exp(np.mean(np.log(v))))
            sem = (float(m * np.std(np.log(v), ddof=1) / np.sqrt(len(v)))
                   if len(v) > 1 else np.nan)
        else:
            m   = float(np.mean(v))
            sem = float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan
        cal_records.append({'Genotype': geno, 'Condition': cond_,
                            'plate_calibrated': m,
                            'plate_calibrated_SEM': sem,
                            'N_reps': int(len(v))})

conc_pc = pd.DataFrame(cal_records)

# ── 5. residual diagnostic: does the anchor reproduce the reference? ─────────
print("\n" + "=" * 78)
print("APPROACH 6 — ANCHOR RESIDUALS (log2 calibrated_anchor / reference)")
print("RFP is reported but EXCLUDED from the factor: near the detection floor")
print("the ratio-of-ratios is unstable and would bias the whole plate.")
print("=" * 78)
for geno, f in plate_factors.items():
    arep = int(factor_df.loc[factor_df.Genotype == geno, 'anchor_rep'].iloc[0])
    r = ref_mb.loc[geno]
    o = (own[(own['Genotype'] == geno) & (own['Rep'] == arep)]
         .set_index('Condition')['MYT1L/Bactin'])
    print(f"\n  {geno}  (f = {f:.4f}, anchor = rep{arep})")
    for c_ in CONDITION_ORDER:
        if c_ in r.index and c_ in o.index:
            tag = '' if c_ in FACTOR_CONDITIONS else '   [not in fit]'
            print(f"    {c_:8s} ref={r[c_]:8.3f}  cal={o[c_]/f:8.3f}  "
                  f"log2={np.log2((o[c_]/f)/r[c_]):+6.3f}{tag}")

print("\n" + "=" * 78)
print("APPROACH 6 — CALIBRATED CONCENTRATIONS (reference-plate scale)")
print("=" * 78)
_pc = conc_pc.copy()
_pc['Condition'] = pd.Categorical(_pc['Condition'],
                                  categories=CONDITION_ORDER, ordered=True)
print(_pc.sort_values(['Genotype', 'Condition']).to_string(index=False))

# ── 6. merge into `approaches` ───────────────────────────────────────────────
# Run this cell AFTER the "Merge all approaches" block; it adds two columns.
approaches = approaches.merge(
    conc_pc[['Genotype', 'Condition', 'plate_calibrated', 'plate_calibrated_SEM']],
    on=['Genotype', 'Condition'], how='left')

# To export:  EXPORT_APPROACH = 'plate_calibrated'
