#!/usr/bin/env python3
"""
dose_response_FAST_new.py  (v3 – native Cython LM bootstrap)
=============================================================
Fast Dose-Response Analysis – tiered acceleration backend

Acceleration tiers (auto-detected at import time):
  Tier 1 – Cython   : dose_response_cy compiled extension (v3+)
                       Main fit  : scipy curve_fit with Cython math kernels
                                   (hill_equation / logistic_three_param are
                                   fully-typed C loops; each curve_fit eval is C-speed)
                       Bootstrap : native Levenberg-Marquardt entirely in Cython
                                   (bootstrap_hill_cy / bootstrap_logistic_cy)
                                   – zero Python re-entry per resample
                                   – analytical Jacobian → quadratic convergence
                                   – expected 20-50× faster than curve_fit bootstrap
                       Bootstrap N: 200 iterations

  Tier 2 – Numba    : @jit-compiled math kernels
                       Main fit  : curve_fit
                       Bootstrap : curve_fit from best-fit params
                       Bootstrap N: 50 iterations

  Tier 3 – Pure Py  : unaccelerated NumPy
                       Main fit  : curve_fit
                       Bootstrap : curve_fit from best-fit params
                       Bootstrap N: 20 iterations

Bootstrap design (Tier 1)
  For each of n_boot resamples:
    1. Draw N indices with replacement (xorshift32 RNG, no GIL)
    2. Run _lm_hill_nogil / _lm_logistic_nogil from the main-fit params as
       starting point.  Because bootstrap resamples are small perturbations
       of the original data, the optimum is always near the starting point
       and LM converges in ~5-15 iterations with the analytical Jacobian.
    3. Store fitted parameters.
  The entire loop runs without releasing or acquiring the Python GIL.

v3 changes vs v2
  - bootstrap_hill_cy / bootstrap_logistic_cy in dose_response_cy now use
    the native LM optimizer instead of scipy curve_fit.
  - _patched_fit_element (Tier 1 path) calls the Cython bootstrap directly.
  - Main fit and all Tier 2/3 code unchanged.

v2 changes vs v1 (kept for reference)
  Bug 1 – optimizer inconsistency: fixed (curve_fit only in all tiers).
  Bug 2 – degenerate coordinate-descent bootstrap: fixed (LM in Tier 1,
           curve_fit bootstrap in Tier 2/3).

Compile Cython extension once:
    python setup_dose_response_cy.py build_ext --inplace

Author: Doc Lab Analysis Pipeline
Date: 2026-02-14  (v2: 2026-02-17, v3: 2026-02-17)
"""
#%%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import platform
import warnings
import time
import types
import os

# os.chdir('C:/Users/cflor/Desktop/Myt1l/sequencing/sortSeq/2B11_Lib1/dose_response_modeling/newCythonOptimized')
os.chdir('C:/Users/jdlab/Desktop/myt1l/lentiMPRA/sortSeq_all/all_posthoc_and_plotting/\BC_recount2_data/dose_response')
# os.chdir('C:/Users/jdlab/Desktop/myt1l/lentiMPRA/sortSeq_all/Claude_code_combine lib1_2_unperturbed')

from scipy.optimize import curve_fit
# from dose_response_analyzer_v3 import DoseResponseAnalyzer, DoseResponseParams
from dose_response_analyzer_v4 import DoseResponseAnalyzer, DoseResponseParams
#%%
# ==============================================================================
# TIER DETECTION
# ==============================================================================

TIER = 3
TIER_NAME = "Pure Python"
BOOTSTRAP_N_DEFAULT = 20
USE_ROBUST_DEFAULT  = False

try:
    import dose_response_cy_v3 as _cy
    TIER = 1
    TIER_NAME = "Cython (native LM bootstrap + fast RSS kernels)"
    BOOTSTRAP_N_DEFAULT = 200
    USE_ROBUST_DEFAULT  = False
    # Check whether the Cython module has the v3 native LM bootstrap.
    # If it only has the v1 coordinate-descent bootstrap we fall back to
    # curve_fit bootstrap (Tier 1 math kernels still accelerate the main fit).
    _HAS_LM_BOOTSTRAP = hasattr(_cy, 'lm_hill_fit')
    if _HAS_LM_BOOTSTRAP:
        print("Check Cython extension v3 detected - TIER 1 (native LM bootstrap)")
        print("  Main fit : curve_fit with Cython math kernels")
        print("  Bootstrap: native Levenberg-Marquardt in Cython (no Python re-entry)")
    else:
        print("Check Cython extension v1/v2 detected - TIER 1 (curve_fit bootstrap)")
        print("  Tip: recompile dose_response_cy_v3.pyx for native LM bootstrap speedup")
        print("  Main fit : curve_fit with Cython math kernels")
        print("  Bootstrap: curve_fit with Cython math kernels")
    print(f"  Bootstrap iterations: {BOOTSTRAP_N_DEFAULT}")

except ImportError:
    try:
        from numba import jit as _numba_jit
        TIER = 2
        TIER_NAME = "Numba JIT"
        BOOTSTRAP_N_DEFAULT = 50
        USE_ROBUST_DEFAULT  = False
        _HAS_LM_BOOTSTRAP   = False
        print("Check Numba detected - TIER 2 (curve_fit, 50 bootstrap iter)")
        print("  Tip: compile dose_response_cy for ~5-10x additional speedup")

    except ImportError:
        print("Warning No accelerator - TIER 3 (pure Python, 20 bootstrap iter)")
        print("  Speedup options:")
        print("    Cython: python setup_dose_response_cy.py build_ext --inplace")
        print("    Numba : pip install numba")
        _HAS_LM_BOOTSTRAP = False
        def _numba_jit(*args, **kwargs):
            def decorator(func):
                return func
            return decorator
#%%
# ==============================================================================
# MATH KERNELS
# ==============================================================================

if TIER == 1:
    def hill_equation(concentration, ec50, e_max, e_basal, n):
        return _cy.hill_equation(
            np.asarray(concentration, dtype=np.float64),
            float(ec50), float(e_max), float(e_basal), float(n))

    def logistic_three_param(concentration, ec50, e_max, e_basal):
        return _cy.logistic_three_param(
            np.asarray(concentration, dtype=np.float64),
            float(ec50), float(e_max), float(e_basal))

elif TIER == 2:
    @_numba_jit(nopython=True, cache=True)
    def _hill_nb(concentration, ec50, e_max, e_basal, n):
        conc_n = np.power(concentration, n)
        ec50_n = np.power(ec50, n)
        return e_basal + (e_max - e_basal) * conc_n / (ec50_n + conc_n)

    def hill_equation(concentration, ec50, e_max, e_basal, n):
        return _hill_nb(np.asarray(concentration, dtype=np.float64),
                        ec50, e_max, e_basal, n)

    @_numba_jit(nopython=True, cache=True)
    def _logistic_nb(concentration, ec50, e_max, e_basal):
        return e_basal + (e_max - e_basal) * concentration / (ec50 + concentration)

    def logistic_three_param(concentration, ec50, e_max, e_basal):
        return _logistic_nb(np.asarray(concentration, dtype=np.float64),
                            ec50, e_max, e_basal)

else:
    def hill_equation(concentration, ec50, e_max, e_basal, n):
        conc_n = np.power(concentration, n)
        ec50_n = np.power(ec50, n)
        return e_basal + (e_max - e_basal) * conc_n / (ec50_n + conc_n)

    def logistic_three_param(concentration, ec50, e_max, e_basal):
        return e_basal + (e_max - e_basal) * concentration / (ec50 + concentration)

# ==============================================================================
# BOUNDS/GUESS HELPERS
# ==============================================================================

# def _hill_bounds_and_guess(concentrations, expressions):
def _hill_bounds_and_guess(concentrations, expressions, rfp_expression=None):
    e_min   = np.min(expressions);  e_max_v = np.max(expressions)
    e_mean  = np.mean(expressions); e_range  = e_max_v - e_min
    if e_range < 0.1:
        # e_min_b = e_mean - 1.0;  e_max_b = e_mean + 1.0
        e_min_b = e_mean - 0.05;  e_max_b = e_mean + 0.05
    else:
        e_min_b = e_min  #- 0.1 # * abs(e_range)
        e_max_b = e_max_v #+ 0.1 # * abs(e_range)
    conc_min = np.min(concentrations);  conc_max = np.max(concentrations)
    # lb = [max(0.1, conc_min * 0.1),
    #       min(e_min_b, e_max_b) - abs(e_range),
    #       min(e_min_b, e_max_b) - abs(e_range),
    #       0.01]
    # ub = [conc_max * 20,
    #       max(e_min_b, e_max_b) + abs(e_range),
    #       max(e_min_b, e_max_b) + abs(e_range),
    #       150.0]
    # lb = [max(0.1, conc_min),
    #       min(e_min_b, e_max_b) - abs(e_range),
    #       min(e_min_b, e_max_b) - abs(e_range),
    #       0.01]
    # ub = [conc_max * 1.5,
    #       max(e_min_b, e_max_b) + abs(e_range),
    #       max(e_min_b, e_max_b) + abs(e_range),
    #       150.0]
    # if e_min_b < e_max_b: # maybe come back to this thought to conditionally split them
    lb = [conc_min, # max(0.01, conc_min),
          min(e_min_b, e_max_b) - 0.05, # - abs(e_range), # E_max
          min(e_min_b, e_max_b),# - 0.1, # - abs(e_range), # E_basal
          0.01]
    ub = [conc_max * 1.5,
          max(e_min_b, e_max_b) + 0.05, # + abs(e_range), # E_max
          max(e_min_b, e_max_b), # + abs(e_range), # E_basal
          150.0]
    for i, (lo, hi) in enumerate(zip(lb, ub)):
        if lo >= hi:
            ub[i] = lo * 10 if i == 0 else lo + 0.1
    # ec50_g = np.clip(np.median(concentrations), lb[0], ub[0])
    # if e_max_v > e_min + 0.1:
    #     em_g = np.clip(e_max_v, lb[1], ub[1])
    #     eb_g = np.clip(e_min,   lb[2], ub[2])
    # else:
    #     # em_g = np.clip(e_mean + 0.5 * abs(e_range), lb[1], ub[1])
    #     # eb_g = np.clip(e_mean - 0.5 * abs(e_range), lb[2], ub[2])
    #     em_g = np.clip(e_mean + 0.1, lb[1], ub[1])
    #     eb_g = np.clip(e_mean - 0.1, lb[2], ub[2])
    # return [ec50_g, em_g, eb_g, 1.0], lb, ub
    
    # --- RFP baseline constraint -------------------------------------------
    # e_basal (params[2]) is the Hill model value at concentration = 0, which
    # is exactly the RFP condition (no MYT1L).  When rfp_expression is provided
    # and falls at one extreme of the observed range (repressor: RFP is the
    # upper Emax; activator: RFP is the lower Emin), tighten the e_basal bounds
    # to anchor the curve at the empirical baseline.  Also restrict e_max
    # (params[1]) so it cannot rise above RFP for a repressor or fall below it
    # for an activator, preventing the model from predicting super-baseline
    # expression in the wrong direction.
    rfp_is_max = rfp_is_min = False
    if rfp_expression is not None:
        thresh = max(0.05, 0.20 * abs(e_range))
        rfp_is_max = rfp_expression >= e_max_v - thresh  # repressor direction
        rfp_is_min = rfp_expression <= e_min   + thresh  # activator direction
        if rfp_is_max or rfp_is_min:
            rfp_tol = max(0.03, 0.05 * abs(e_range))
            lb[2] = rfp_expression - rfp_tol
            ub[2] = rfp_expression + rfp_tol
            if rfp_is_max:
                # Repressor: e_max must not exceed the baseline
                ub[1] = min(ub[1], rfp_expression)
            else:
                # Activator: e_max must not fall below the baseline
                lb[1] = max(lb[1], rfp_expression)
            # Guard against degenerate bounds after constraint
            if lb[2] >= ub[2]:
                ub[2] = lb[2] + 0.1
            if lb[1] >= ub[1]:
                ub[1] = lb[1] + 0.1
    # -----------------------------------------------------------------------

    ec50_g = np.clip(np.median(concentrations), lb[0], ub[0])
    if rfp_expression is not None and (rfp_is_max or rfp_is_min):
        # Pin e_basal guess to observed RFP value; steer e_max guess toward the
        # opposite extreme so the optimizer starts in the correct direction.
        eb_g = np.clip(rfp_expression, lb[2], ub[2])
        em_g = (np.clip(e_min,   lb[1], ub[1]) if rfp_is_max else
                np.clip(e_max_v, lb[1], ub[1]))
    elif e_max_v > e_min + 0.1:
        em_g = np.clip(e_max_v, lb[1], ub[1])
        eb_g = np.clip(e_min,   lb[2], ub[2])
    else:
        em_g = np.clip(e_mean + 0.5 * abs(e_range), lb[1], ub[1])
        eb_g = np.clip(e_mean - 0.5 * abs(e_range), lb[2], ub[2])
    return [ec50_g, em_g, eb_g, 1.0], lb, ub


def _logistic_bounds_and_guess(concentrations, expressions):
    e_min   = np.min(expressions);  e_max_v = np.max(expressions)
    e_mean  = np.mean(expressions); e_range  = e_max_v - e_min
    if e_range < 0.1:
        e_min_b = e_mean - 1.0;  e_max_b = e_mean + 1.0
    else:
        e_min_b = e_min  - 0.5 * abs(e_range)
        e_max_b = e_max_v + 0.5 * abs(e_range)
    conc_min = np.min(concentrations);  conc_max = np.max(concentrations)
    lb = [max(0.1, conc_min), # [max(0.1, conc_min * 0.1),
          min(e_min_b, e_max_b) - abs(e_range),
          min(e_min_b, e_max_b) - abs(e_range)]
    ub = [conc_max * 1.5, # [conc_max * 20,
          max(e_min_b, e_max_b) + abs(e_range),
          max(e_min_b, e_max_b) + abs(e_range)]
    for i, (lo, hi) in enumerate(zip(lb, ub)):
        if lo >= hi:
            ub[i] = lo * 10 if i == 0 else lo + 0.1
    ec50_g = np.clip(np.median(concentrations), lb[0], ub[0])
    if e_max_v > e_min + 0.1:
        em_g = np.clip(e_max_v, lb[1], ub[1]);  eb_g = np.clip(e_min, lb[2], ub[2])
    else:
        em_g = np.clip(e_mean + 0.5 * abs(e_range), lb[1], ub[1])
        eb_g = np.clip(e_mean - 0.5 * abs(e_range), lb[2], ub[2])
    return [ec50_g, em_g, eb_g], lb, ub


def _gof_metrics(expressions, predicted, k):
    n    = len(expressions);  rss = np.sum((expressions - predicted) ** 2)
    ss_t = np.sum((expressions - np.mean(expressions)) ** 2)
    r2   = 1.0 - rss / ss_t if ss_t > 0 else 0.0
    aic  = n * np.log(rss / n) + 2 * k
    bic  = n * np.log(rss / n) + k * np.log(n)
    return r2, aic, bic


# ==============================================================================
# PATCHED FITTING ROUTINES
# ==============================================================================

def _patched_fit_hill(self, concentrations, expressions):
    """
    Replacement for DoseResponseAnalyzer._fit_hill_model.

    Uses curve_fit in all tiers.  In the Cython tier the speed advantage
    comes from hill_equation being a fully-typed C loop, so every internal
    Jacobian and residual evaluation inside curve_fit runs at C speed.
    """
    guess, lb, ub = _hill_bounds_and_guess(concentrations, expressions)
    try:
        params, cov = curve_fit(
            hill_equation, concentrations, expressions,
            p0=guess, bounds=(lb, ub), maxfev=7500)
    except Exception as exc:
        raise RuntimeError(f"Hill curve_fit failed: {exc}")
    r2, aic, bic = _gof_metrics(
        expressions, hill_equation(concentrations, *params), k=4)
    return params, cov, r2, aic, bic

# def _patched_fit_hill(self, concentrations, expressions, rfp_expression=None):
#     """
#     Replacement for DoseResponseAnalyzer._fit_hill_model.

#     Uses curve_fit in all tiers.  In the Cython tier the speed advantage
#     comes from hill_equation being a fully-typed C loop, so every internal
#     Jacobian and residual evaluation inside curve_fit runs at C speed.

#     rfp_expression : float or None
#         Observed mean expression at [MYT1L] = 0 (RFP condition).  When
#         provided and at an extreme of the observed range, e_basal is
#         constrained near this value (see _hill_bounds_and_guess).
#     """
#     guess, lb, ub = _hill_bounds_and_guess(concentrations, expressions, rfp_expression)
#     try:
#         params, cov = curve_fit(
#             hill_equation, concentrations, expressions,
#             p0=guess, bounds=(lb, ub), maxfev=7500)
#     except Exception as exc:
#         raise RuntimeError(f"Hill curve_fit failed: {exc}")
#     r2, aic, bic = _gof_metrics(
#         expressions, hill_equation(concentrations, *params), k=4)
#     return params, cov, r2, aic, bic


def _patched_fit_logistic(self, concentrations, expressions):
    """
    Replacement for DoseResponseAnalyzer._fit_logistic_model.
    curve_fit only; Cython logistic_three_param accelerates all evaluations.
    """
    guess, lb, ub = _logistic_bounds_and_guess(concentrations, expressions)
    try:
        params, cov = curve_fit(
            logistic_three_param, concentrations, expressions,
            p0=guess, bounds=(lb, ub), maxfev=5000)
    except Exception as exc:
        raise RuntimeError(f"Logistic curve_fit failed: {exc}")
    r2, aic, bic = _gof_metrics(
        expressions, logistic_three_param(concentrations, *params), k=3)
    return params, cov, r2, aic, bic


def _patched_fit_element(self, element_id, genotype,
                          model='hill', bootstrap_n=None):
    """
    Replacement for DoseResponseAnalyzer.fit_element_dose_response.

    Main fit (once per element): scipy curve_fit with Cython math kernels.

    Bootstrap strategy (per tier):
      Tier 1 + v3 Cython (preferred):
        Calls bootstrap_hill_cy / bootstrap_logistic_cy – the entire bootstrap
        loop (resample + LM optimize with analytical Jacobian) runs in Cython
        without Python re-entry.  Expected 20-50× faster than curve_fit bootstrap.

      Tier 1 + v1/v2 Cython, or Tier 2/3:
        Falls back to scipy curve_fit from the best-fit starting point.
        Cython math kernels still accelerate every curve_fit evaluation in Tier 1.
    """
    if bootstrap_n is None:
        bootstrap_n = BOOTSTRAP_N_DEFAULT

    df           = self.dose_response_data[genotype]
    element_data = df[df['element_id'] == element_id].copy()
    if len(element_data) < self.min_replicates:
        return None

    c = element_data['myt1l_concentration'].values
    e = element_data['expression'].values
    ok = ~(np.isnan(c) | np.isnan(e))
    c = c[ok];  e = e[ok]
    if len(c) < self.min_replicates:
        return None

    try:
        if model == 'hill':
            params, cov, r2, aic, bic = self._fit_hill_model(c, e)
            _, lb, ub = _hill_bounds_and_guess(c, e)
            n_params = 4

        elif model == 'logistic':
            params, cov, r2, aic, bic = self._fit_logistic_model(c, e)
            _, lb, ub = _logistic_bounds_and_guess(c, e)
            n_params = 3

        elif model == 'linear':
            return DoseResponseAnalyzer.fit_element_dose_response(
                self, element_id, genotype, model, bootstrap_n)
        else:
            raise ValueError(f"Unknown model: {model}")

        # ---- Bootstrap -------------------------------------------------------
        param_se = None

        # Path A: native Cython LM bootstrap (Tier 1 + v3 Cython)
        if TIER == 1 and _HAS_LM_BOOTSTRAP:
            try:
                lb_arr = np.array(lb, dtype=np.float64)
                ub_arr = np.array(ub, dtype=np.float64)
                p0_arr = np.array(params, dtype=np.float64)

                if model == 'hill':
                    boots_arr = _cy.bootstrap_hill_cy(
                        np.ascontiguousarray(c, dtype=np.float64),
                        np.ascontiguousarray(e, dtype=np.float64),
                        p0_arr, lb_arr, ub_arr,
                        n_boot=bootstrap_n)
                else:  # logistic
                    boots_arr = _cy.bootstrap_logistic_cy(
                        np.ascontiguousarray(c, dtype=np.float64),
                        np.ascontiguousarray(e, dtype=np.float64),
                        p0_arr, lb_arr, ub_arr,
                        n_boot=bootstrap_n)

                # nanstd ignores failed rows (NaN)
                n_valid = np.sum(~np.isnan(boots_arr[:, 0]))
                if n_valid > 10:
                    param_se = _cy.bootstrap_se(boots_arr)

            except Exception as exc:
                # Graceful fallback if the C bootstrap fails unexpectedly
                warnings.warn(
                    f"Cython LM bootstrap failed for {element_id} "
                    f"({genotype}): {exc} – falling back to curve_fit bootstrap",
                    RuntimeWarning)
                param_se = None  # trigger Path B below

        # Path B: scipy curve_fit bootstrap (all other tiers, or fallback)
        if param_se is None:
            boots = []
            fit_fn = hill_equation if model == 'hill' else logistic_three_param
            for _ in range(bootstrap_n):
                idx = np.random.choice(len(c), size=len(c), replace=True)
                try:
                    p_b, _ = curve_fit(fit_fn, c[idx], e[idx],
                                       p0=params, bounds=(lb, ub), maxfev=3000)
                    boots.append(p_b)
                except Exception:
                    continue

            if len(boots) > 10:
                param_se = np.std(np.array(boots), axis=0)

        # Final fallback: covariance-matrix SEs
        if param_se is None:
            if cov is not None:
                param_se = np.sqrt(np.diag(cov))
            else:
                param_se = np.full(n_params, np.nan)

        # ---- Assemble result -------------------------------------------------
        if model == 'hill':
            return DoseResponseParams(
                ec50=params[0],       ec50_se=param_se[0],
                e_max=params[1],      e_max_se=param_se[1],
                e_basal=params[2],    e_basal_se=param_se[2],
                hill_coef=params[3],  hill_coef_se=param_se[3],
                r_squared=r2, aic=aic, bic=bic,
                converged=True, fit_type='hill')
        else:
            return DoseResponseParams(
                ec50=params[0],     ec50_se=param_se[0],
                e_max=params[1],    e_max_se=param_se[1],
                e_basal=params[2],  e_basal_se=param_se[2],
                hill_coef=1.0,      hill_coef_se=0.0,
                r_squared=r2, aic=aic, bic=bic,
                converged=True, fit_type='logistic')

    except Exception as exc:
        print(f"Warning: Fitting failed for {element_id} ({genotype}): {exc}")
        return None

# def _patched_fit_element(self, element_id, genotype,
#                           model='hill', bootstrap_n=None):
#     """
#     Replacement for DoseResponseAnalyzer.fit_element_dose_response.

#     Main fit (once per element): scipy curve_fit with Cython math kernels.

#     Bootstrap strategy (per tier):
#       Tier 1 + v3 Cython (preferred):
#         Calls bootstrap_hill_cy / bootstrap_logistic_cy – the entire bootstrap
#         loop (resample + LM optimize with analytical Jacobian) runs in Cython
#         without Python re-entry.  Expected 20-50× faster than curve_fit bootstrap.

#       Tier 1 + v1/v2 Cython, or Tier 2/3:
#         Falls back to scipy curve_fit from the best-fit starting point.
#         Cython math kernels still accelerate every curve_fit evaluation in Tier 1.
#     """
#     if bootstrap_n is None:
#         bootstrap_n = BOOTSTRAP_N_DEFAULT

#     df           = self.dose_response_data[genotype]
#     element_data = df[df['element_id'] == element_id].copy()
#     if len(element_data) < self.min_replicates:
#         return None

#     c = element_data['myt1l_concentration'].values
#     e = element_data['expression'].values
#     ok = ~(np.isnan(c) | np.isnan(e))
#     c = c[ok];  e = e[ok]
#     if len(c) < self.min_replicates:
#         return None

#     # Identify RFP expression as the mean expression at [MYT1L] = 0.
#     # Falls back to the minimum-concentration points if no exact zero exists.
#     rfp_mask = (c == 0.0)
#     if not rfp_mask.any():
#         rfp_mask = (c == c.min())
#     rfp_expression = float(np.mean(e[rfp_mask])) if rfp_mask.any() else None

#     try:
#         if model == 'hill':
#             params, cov, r2, aic, bic = self._fit_hill_model(c, e, rfp_expression)
#             _, lb, ub = _hill_bounds_and_guess(c, e, rfp_expression)
#             n_params = 4

#         elif model == 'logistic':
#             params, cov, r2, aic, bic = self._fit_logistic_model(c, e)
#             _, lb, ub = _logistic_bounds_and_guess(c, e)
#             n_params = 3

#         elif model == 'linear':
#             return DoseResponseAnalyzer.fit_element_dose_response(
#                 self, element_id, genotype, model, bootstrap_n)
#         else:
#             raise ValueError(f"Unknown model: {model}")

#         # ---- Bootstrap -------------------------------------------------------
#         param_se = None

#         # Path A: native Cython LM bootstrap (Tier 1 + v3 Cython)
#         if TIER == 1 and _HAS_LM_BOOTSTRAP:
#             try:
#                 lb_arr = np.array(lb, dtype=np.float64)
#                 ub_arr = np.array(ub, dtype=np.float64)
#                 p0_arr = np.array(params, dtype=np.float64)

#                 if model == 'hill':
#                     boots_arr = _cy.bootstrap_hill_cy(
#                         np.ascontiguousarray(c, dtype=np.float64),
#                         np.ascontiguousarray(e, dtype=np.float64),
#                         p0_arr, lb_arr, ub_arr,
#                         n_boot=bootstrap_n)
#                 else:  # logistic
#                     boots_arr = _cy.bootstrap_logistic_cy(
#                         np.ascontiguousarray(c, dtype=np.float64),
#                         np.ascontiguousarray(e, dtype=np.float64),
#                         p0_arr, lb_arr, ub_arr,
#                         n_boot=bootstrap_n)

#                 # nanstd ignores failed rows (NaN)
#                 n_valid = np.sum(~np.isnan(boots_arr[:, 0]))
#                 if n_valid > 10:
#                     param_se = _cy.bootstrap_se(boots_arr)

#             except Exception as exc:
#                 # Graceful fallback if the C bootstrap fails unexpectedly
#                 warnings.warn(
#                     f"Cython LM bootstrap failed for {element_id} "
#                     f"({genotype}): {exc} – falling back to curve_fit bootstrap",
#                     RuntimeWarning)
#                 param_se = None  # trigger Path B below

#         # Path B: scipy curve_fit bootstrap (all other tiers, or fallback)
#         if param_se is None:
#             boots = []
#             fit_fn = hill_equation if model == 'hill' else logistic_three_param
#             for _ in range(bootstrap_n):
#                 idx = np.random.choice(len(c), size=len(c), replace=True)
#                 try:
#                     p_b, _ = curve_fit(fit_fn, c[idx], e[idx],
#                                        p0=params, bounds=(lb, ub), maxfev=3000)
#                     boots.append(p_b)
#                 except Exception:
#                     continue

#             if len(boots) > 10:
#                 param_se = np.std(np.array(boots), axis=0)

#         # Final fallback: covariance-matrix SEs
#         if param_se is None:
#             if cov is not None:
#                 param_se = np.sqrt(np.diag(cov))
#             else:
#                 param_se = np.full(n_params, np.nan)

#         # ---- Assemble result -------------------------------------------------
#         if model == 'hill':
#             return DoseResponseParams(
#                 ec50=params[0],       ec50_se=param_se[0],
#                 e_max=params[1],      e_max_se=param_se[1],
#                 e_basal=params[2],    e_basal_se=param_se[2],
#                 hill_coef=params[3],  hill_coef_se=param_se[3],
#                 r_squared=r2, aic=aic, bic=bic,
#                 converged=True, fit_type='hill')
#         else:
#             return DoseResponseParams(
#                 ec50=params[0],     ec50_se=param_se[0],
#                 e_max=params[1],    e_max_se=param_se[1],
#                 e_basal=params[2],  e_basal_se=param_se[2],
#                 hill_coef=1.0,      hill_coef_se=0.0,
#                 r_squared=r2, aic=aic, bic=bic,
#                 converged=True, fit_type='logistic')

#     except Exception as exc:
#         print(f"Warning: Fitting failed for {element_id} ({genotype}): {exc}")
#         return None


# ==============================================================================
# APPLY PATCHES
# ==============================================================================

def _patch_analyzer(analyzer_instance):
    """
    Monkey-patch a DoseResponseAnalyzer instance with corrected, accelerated methods.
    Call immediately after DoseResponseAnalyzer() construction.
    """
    DoseResponseAnalyzer.hill_equation        = staticmethod(hill_equation)
    DoseResponseAnalyzer.logistic_three_param = staticmethod(logistic_three_param)

    analyzer_instance._fit_hill_model           = types.MethodType(_patched_fit_hill,     analyzer_instance)
    analyzer_instance._fit_logistic_model       = types.MethodType(_patched_fit_logistic, analyzer_instance)
    analyzer_instance.fit_element_dose_response = types.MethodType(_patched_fit_element,  analyzer_instance)
    analyzer_instance.use_robust_fitting        = USE_ROBUST_DEFAULT

    bootstrap_mode = (
        "native Cython LM (no Python re-entry)"
        if (TIER == 1 and _HAS_LM_BOOTSTRAP) else
        "curve_fit from best-fit params"
    )
    print(f"Check Analyzer patched: {TIER_NAME}")
    print(f"  Main fit : curve_fit with {'Cython kernels' if TIER == 1 else 'NumPy'}")
    print(f"  Bootstrap: {bootstrap_mode}  ({BOOTSTRAP_N_DEFAULT} iter)")
    return analyzer_instance

#%%
# ==============================================================================
# MAIN WORKFLOW
# ==============================================================================

def main():
    print("=" * 80)
    print(f"DOSE-RESPONSE ANALYSIS  |  acceleration tier: {TIER_NAME}")
    print("=" * 80)

    is_windows = platform.system() == 'Windows'

    print(f"\nConfiguration:")
    print(f"  Tier         : {TIER} - {TIER_NAME}")
    bootstrap_mode = (
        "native Cython LM (no Python re-entry)"
        if (TIER == 1 and _HAS_LM_BOOTSTRAP) else
        "curve_fit from best-fit params"
    )
    print(f"  Bootstrap    : {bootstrap_mode}")
    print(f"  Bootstrap N  : {BOOTSTRAP_N_DEFAULT}")
    if is_windows:
        print("  OS           : Windows - sequential processing")

    print("\nStep 1: Loading data...")

    analyzer = DoseResponseAnalyzer(
        fluorescence_data_path='protein_concentrations_for_dose_response_raw_allGenotypes.csv',
        expression_data_paths={
            # 'WT': 'WT_Lib2_v9_minCount25_noRFP.csv',
            # 'G527R': 'G527R_Lib2_v9_minCount25_noRFP.csv',
            # 'WT': 'WT_Lib2_v9_newBC_minCount25_noRFP.csv',
            # 'G527R': 'G527R_Lib2_v9_newBC_minCount25_noRFP.csv',
            # 'WT': 'WT_Lib2_v9_newBC_minCount25_responsive_families_p01_plusLib1cal_noRFP.csv',
            # 'G527R': 'G527R_Lib2_v9_newBC_minCount25_responsive_families_p01_plusLib1cal_noRFP.csv',
            'WT': 'WT_Lib2_v9_responsiveFamilies_p0.1_noRFP.csv',
            'G527R': 'G527R_Lib2_v9_responsiveFamilies_p0.1_noRFP.csv',
            # 'WT': 'WT_Lib2_v9_responsive_families_p005_plusLib1cal.csv',
            # 'G527R': 'G527R_Lib2_v9_responsive_families_p005_plusLib1cal.csv',
            # 'WT': 'WT_Lib2_v9_minCount25_responsive_families_p005_plusLib1cal.csv',
            # 'G527R': 'G527R_Lib2_v9_minCount25_responsive_families_p005_plusLib1cal.csv',
            # 'WT': 'WT_Lib2_v9_newBC_minCount25_responsive_families_p005_plusLib1cal.csv',
            # 'G527R': 'G527R_Lib2_v9_newBC_minCount25_responsive_families_p005_plusLib1cal.csv',
            # 'WT': 'WT_Lib2_v9_final_responsive_families_p005_plusLib1cal.csv',
            # 'G527R': 'G527R_Lib2_v9_final_responsive_families_p005_plusLib1cal.csv',
            # 'WT': 'WT_Lib2_v9_final_responsive_families_p005_plusLib1cal_noRFP.csv',
            # 'G527R': 'G527R_Lib2_v9_final_responsive_families_p005_plusLib1cal_noRFP.csv',
        },
        min_replicates=2,
        fit_method='hill',
        use_robust_fitting=USE_ROBUST_DEFAULT,
        concentration_source='myt1l_raw',
        fit_in_log=True
    )
    _patch_analyzer(analyzer)

    print("\nStep 2: Fitting dose-response curves...\n")

    fitted_params = analyzer.fit_all_elements(
        # genotypes=['WT'],
        genotypes=['WT', 'G527R'],
        model='hill',
        n_workers=1
    )

    print("\nCheck Fitting complete!\n")

    # for genotype in ['WT']:
    for genotype in ['WT', 'G527R']:
        params = fitted_params.get(genotype, {})
        if not params:
            continue
        r2_arr = np.array([p.r_squared for p in params.values()])
        print(f"{genotype}:")
        print(f"  Elements fit : {len(params)}")
        print(f"  Median R2    : {np.median(r2_arr):.3f}")
        print(f"  R2 > 0.5     : {np.sum(r2_arr > 0.5)}  ({100 * np.mean(r2_arr > 0.5):.1f}%)")
        print(f"  R2 > 0.3     : {np.sum(r2_arr > 0.3)}  ({100 * np.mean(r2_arr > 0.3):.1f}%)\n")
    
#     return fitted_params, analyzer
# #%%
    print("Step 3: Comparing genotypes...")

    comparative_results = analyzer.compare_genotypes(
        # wt_genotype='WT', mutant_genotype='H542R',
        wt_genotype='WT', mutant_genotype='G527R',
        min_r_squared=0.2, fold_change_threshold=0.25)

    print(f"\nCheck Compared {len(comparative_results)} elements\n")

    classifications = [r.classification for r in comparative_results]
    for cls in ['affinity_shift', 'activity_shift', 'combined', 'no_change']:
        count = classifications.count(cls)
        pct   = 100 * count / len(classifications) if classifications else 0
        print(f"  {cls}: {count} ({pct:.1f}%)")

    n_act  = sum(1 for r in comparative_results if r.wt_is_activator)
    n_rep  = sum(1 for r in comparative_results if not r.wt_is_activator)
    n_diff = sum(1 for r in comparative_results if r.classification != 'no_change')

    print(f"\n  Activators : {n_act}  ({100 * n_act / len(comparative_results):.1f}%)")
    print(f"  Repressors : {n_rep} ({100 * n_rep / len(comparative_results):.1f}%)")
    if n_rep > n_act:
        print("\n  Arrow MYT1L acts primarily as a REPRESSOR")

    print("\nStep 4: Exporting results...")
    analyzer.export_results(output_dir='dose_response_results')

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\n  Tier         : {TIER_NAME}")
    print(f"  Bootstrap N  : {BOOTSTRAP_N_DEFAULT}")
    print(f"  Elements fit : {len(fitted_params.get('WT', {}))}")
    print(f"  Repressive   : {n_rep} ({100 * n_rep / len(comparative_results):.1f}%)")
    print(f"  Geno. diff.  : {n_diff}")
    print("=" * 80 + "\n")
    
    return fitted_params, comparative_results, classifications, analyzer

#%%
if __name__ == '__main__':
    start = time.time()
    fitted_params, comparative_results, classifications, analyzer = main()
    # fitted_params, analyzer = main()
    print(f"Total execution time: {time.time() - start:.1f} s")
#%%
# ==============================================================================
# RFP CONCENTRATION NORMALIZER
# ==============================================================================

def normalize_concentrations_to_rfp(analyzer, rfp_condition='RFP'):
    """
    Background-subtract the RFP protein quantity from every condition so that
    the RFP condition becomes concentration = 0 and all other conditions
    represent *excess* MYT1L above the RFP background.

    Must be called after DoseResponseAnalyzer.__init__() and before any call
    to fit_element_dose_response / fit_all_elements.  Modifies
    analyzer.intensity_map and analyzer.dose_response_data in-place.

    Parameters
    ----------
    analyzer : DoseResponseAnalyzer
        Fully constructed analyzer instance (both intensity_map and
        dose_response_data must already exist).
    rfp_condition : str, default='RFP'
        The condition label for the no-exogenous-MYT1L bins.  Must match
        the 'analysis_pipeline_condition' entries used when building
        intensity_map (i.e. the same string as in the fluorescence CSV
        and in the expression column headers, e.g. 'RFP_rep1').

    Returns
    -------
    rfp_values : dict
        {genotype: rfp_concentration} — the per-genotype background values
        that were subtracted, for audit/logging purposes.

    Raises
    ------
    KeyError
        If the RFP condition is absent from intensity_map for any genotype.
    RuntimeError
        If normalization has already been applied (detected via the
        _rfp_normalized flag).

    Notes
    -----
    Background subtraction per genotype
        Each genotype carries its own RFP protein level, so the subtraction
        is done independently per genotype.  This preserves the correct
        relative concentrations when comparing WT vs mutant fits.

    Clamping
        Any non-RFP condition that measures *below* the RFP background
        (measurement noise) is clamped to 0 rather than allowed to go
        negative.  The RFP rows are set to exactly 0.0 (not clamped) to
        avoid floating-point dust.

    Hill model compatibility
        After normalization the Hill equation receives a true zero for the
        RFP condition, so e_basal = Hill(conc=0) = RFP expression exactly.
        The rfp_expression constraint in _hill_bounds_and_guess (Patch 3 of
        dose_response_FAST_v5.py) therefore operates on the correct anchor.

    EC50 floor
        _hill_bounds_and_guess sets lb[0] = max(0.1, conc_min).  With
        conc_min = 0 after normalization this evaluates to 0.1, giving a
        hard EC50 lower bound of 0.1 concentration units.  If your protein
        ratio units place the dynamic range well below 0.1, lower that
        floor manually in _hill_bounds_and_guess.
    """
    if getattr(analyzer, '_rfp_normalized', False):
        raise RuntimeError(
            "normalize_concentrations_to_rfp() has already been applied to "
            "this analyzer.  Call it only once, before fitting."
        )

    print("=" * 60)
    print("RFP CONCENTRATION NORMALIZATION")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Collect per-genotype RFP concentrations from intensity_map
    # ------------------------------------------------------------------
    genotypes = sorted({gt for gt, _ in analyzer.intensity_map})
    rfp_values = {}

    for genotype in genotypes:
        rfp_key = (genotype, rfp_condition)
        if rfp_key not in analyzer.intensity_map:
            available = sorted(
                c for g, c in analyzer.intensity_map if g == genotype
            )
            raise KeyError(
                f"RFP condition '{rfp_condition}' not found in intensity_map "
                f"for genotype '{genotype}'.  Available conditions: {available}"
            )
        rfp_values[genotype] = analyzer.intensity_map[rfp_key]
        print(f"  {genotype}: RFP background = "
              f"{rfp_values[genotype]:.6g}  ({analyzer.conc_units})")

    # ------------------------------------------------------------------
    # 2. Update intensity_map in-place
    # ------------------------------------------------------------------
    for (genotype, condition) in list(analyzer.intensity_map.keys()):
        raw      = analyzer.intensity_map[(genotype, condition)]
        rfp_conc = rfp_values[genotype]
        if condition == rfp_condition:
            analyzer.intensity_map[(genotype, condition)] = 0.0
        else:
            analyzer.intensity_map[(genotype, condition)] = max(0.0, raw - rfp_conc)

    # ------------------------------------------------------------------
    # 3. Update dose_response_data in-place
    # ------------------------------------------------------------------
    for genotype, df in analyzer.dose_response_data.items():
        rfp_conc = rfp_values[genotype]

        shifted = (df['myt1l_concentration'] - rfp_conc).clip(lower=0.0)

        # Force RFP rows to exact zero — clip can leave floating-point dust
        # when raw == rfp_conc but not exactly representable
        rfp_rows = df['condition'] == rfp_condition
        shifted.loc[rfp_rows] = 0.0

        df['myt1l_concentration'] = shifted

    # ------------------------------------------------------------------
    # 4. Update concentration label to reflect normalization
    # ------------------------------------------------------------------
    analyzer.conc_label = (
        analyzer.conc_label.rstrip(')')
        + ', RFP-background-subtracted)'
    )

    # ------------------------------------------------------------------
    # 5. Summary
    # ------------------------------------------------------------------
    print("\n  Post-normalization concentration ranges:")
    for genotype, df in analyzer.dose_response_data.items():
        lo = df.loc[df['condition'] != rfp_condition, 'myt1l_concentration'].min()
        hi = df['myt1l_concentration'].max()
        n_clamped = (
            (df['condition'] != rfp_condition) &
            (df['myt1l_concentration'] == 0.0)
        ).sum()
        print(f"    {genotype}:  non-RFP range {lo:.4g} – {hi:.4g} "
              f"({analyzer.conc_units})"
              + (f"  [{n_clamped} rows clamped to 0]" if n_clamped else ""))

    analyzer._rfp_normalized = True
    print("\n  Done.  Call fit_all_elements / fit_element_dose_response next.")
    print("=" * 60)

    return rfp_values
#%% 
# main fitting function with [MYT1L] background subtraction ([MYT1L:RFP]=0)
analyzer = DoseResponseAnalyzer(
    fluorescence_data_path='protein_concentrations_for_dose_response_raw_allGenotypes.csv',
    expression_data_paths={'WT': 'WT_Lib2_v9_minCount25_responsive_families_p005_plusLib1cal.csv',
    'G527R': 'G527R_Lib2_v9_minCount25_responsive_families_p005_plusLib1cal.csv'},
    concentration_source='myt1l_raw',
    fit_in_log=True
)
_patch_analyzer(analyzer)

rfp_background = normalize_concentrations_to_rfp(analyzer)   # <-- here

fitted_params = analyzer.fit_all_elements(genotypes=['WT', 'G527R'], model='hill')
#%%
# ==============================================================================
# RESPONSIVE-ELEMENT OVERLAP BETWEEN GENOTYPES (raw CSVs, not fitted elements)
# ==============================================================================

RESPONSIVE_CSVS = {
    # 'WT':    'WT_Lib2_responsiveFamilies_p0.1.csv',
    # 'G527R': 'G527R_Lib2_responsive_families_p01.csv',
    # 'WT':    'WT_Lib2_v9_responsive_families_p005_plusLib1cal.csv',
    # 'G527R': 'G527R_Lib2_v9_responsive_families_p005_plusLib1cal.csv',
    # 'WT':    'WT_Lib2_v9_minCount25_responsive_families_p005_plusLib1cal.csv',
    # 'G527R': 'G527R_Lib2_v9_minCount25_responsive_families_p005_plusLib1cal.csv',
    'WT':    'WT_Lib2_v9_responsiveFamilies_p0.1_noRFP.csv',
    'G527R': 'G527R_Lib2_v9_responsiveFamilies_p0.1_noRFP.csv',
    # 'WT': 'WT_Lib2_v9_responsive_families_p01_plusLib1cal.csv',
    # 'G527R': 'G527R_Lib2_responsive_families_p01.csv'
}


def load_responsive_ids(csv_path, drop_empty_rows=True):
    """Read a raw responsive-element CSV and return its element IDs.

    Rows carrying no expression values at all (placeholder parents written out
    with the family) are dropped by default so the Venn counts only elements
    that actually have data.
    """
    df = pd.read_csv(csv_path, index_col=0)
    if drop_empty_rows:
        df = df.dropna(how='all')
    ids = pd.Index(df.index.astype(str).str.strip()).unique()
    return set(ids)


def family_of(element_id):
    """Family (locus) ID for an element: everything before the ';'."""
    return element_id.split(';')[0]


def plot_responsive_venn(csv_paths=RESPONSIVE_CSVS,
                         genotype_wt='WT',
                         genotype_mut='G527R',
                         drop_empty_rows=True,
                         save_path='responsive_element_overlap_venn.png'):
    """Venn of responsive elements shared between two genotypes.

    Left panel  : element level  (locus + perturbed-motif combination)
    Right panel : family level   (locus only)

    Sets come straight from the raw responsive CSVs, so this is independent of
    which elements survived Hill fitting.
    """
    from matplotlib_venn import venn2, venn2_circles

    COLOR_WT  = '#3F3F3F'   # charcoal (fig_style.WT)
    COLOR_MUT = '#B8860B'   # goldenrod (fig_style.G527R)

    elems = {g: load_responsive_ids(csv_paths[g], drop_empty_rows)
             for g in (genotype_wt, genotype_mut)}
    fams  = {g: {family_of(e) for e in s} for g, s in elems.items()}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    for ax, sets, level in zip(axes,
                               (elems, fams),
                               ('Elements', 'Families (loci)')):
        s_wt, s_mut = sets[genotype_wt], sets[genotype_mut]
        v = venn2([s_wt, s_mut],
                  set_labels=(genotype_wt, genotype_mut),
                  set_colors=(COLOR_WT, COLOR_MUT),
                  alpha=0.55, ax=ax)
        venn2_circles([s_wt, s_mut], linewidth=1.2, color='0.3', ax=ax)

        for lbl in v.set_labels:
            if lbl is not None:
                lbl.set_fontsize(13)
                lbl.set_fontweight('bold')
        for lbl in v.subset_labels:
            if lbl is not None:
                lbl.set_fontsize(12)

        n_shared = len(s_wt & s_mut)
        n_union  = len(s_wt | s_mut)
        jaccard  = n_shared / n_union if n_union else float('nan')
        ax.set_title(
            f'{level}\n'
            f'{genotype_wt}: {len(s_wt)}   {genotype_mut}: {len(s_mut)}   '
            f'shared: {n_shared}   Jaccard: {jaccard:.2f}',
            fontsize=11, fontweight='bold'
        )

    plt.suptitle(
        f'Responsive-element overlap: {genotype_wt} vs {genotype_mut}  '
        '(raw responsive CSVs)',
        fontsize=14, fontweight='bold', y=1.02
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

    print(f"\nResponsive-element overlap ({genotype_wt} vs {genotype_mut}):")
    for level, sets in (('Elements', elems), ('Families', fams)):
        s_wt, s_mut = sets[genotype_wt], sets[genotype_mut]
        print(f"  {level:9s}  {genotype_wt}-only: {len(s_wt - s_mut):4d}   "
              f"shared: {len(s_wt & s_mut):4d}   "
              f"{genotype_mut}-only: {len(s_mut - s_wt):4d}")

    return fig, elems, fams


venn_fig, responsive_elements, responsive_families = plot_responsive_venn()

#%%
import re
#%%
def parse_element_metadata(element_id):
    # Example ID: chr8:85025210-85025804;(141, 354)
    # Split ID to get the genomic coordinates (Family ID) and the motif positions
    parts = element_id.split(';')
    if len(parts) == 2:
        family_id = parts[0]
        motif_info = parts[1]
    else:
        family_id = parts
        motif_info = '()'
    
    # Extract numbers within parentheses to count motifs
    motifs = re.findall(r'\d+', motif_info)
    n_motifs = len(motifs) if motif_info != '0' else 0
    
    return family_id, n_motifs

# Apply to your fitted_params dictionary
results_list = []
for eid, params in fitted_params['WT'].items():
    family, n = parse_element_metadata(eid)
    results_list.append({
        'element_id': eid,
        'family_id': family,
        'n_motifs': n,
        'e_max': params.e_max,
        'e_basal': params.e_basal,
        'hill_coef': params.hill_coef,
        'delta_emax': params.e_max - params.e_basal # Induction magnitude
    })

df = pd.DataFrame(results_list)

#%%
# ==============================================================================
# Visualize Fit Quality Distribution
# ==============================================================================

print("\n" + "="*80)
print("Quality Control Visualization")
print("="*80)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# for idx, genotype in enumerate(['WT']):
for idx, genotype in enumerate(['WT', 'G527R']):
    # params = fitted_params[genotype]
    params = fitted_params.get(genotype, {})
    r2_values = [p.r_squared for p in params.values()]
    
    axes[idx].hist(r2_values, bins=50, alpha=0.7, edgecolor='black')
    axes[idx].axvline(0.3, color='red', linestyle='--', linewidth=2, label='Min threshold (0.3)')
    axes[idx].axvline(0.5, color='orange', linestyle='--', linewidth=2, label='Good fit (0.5)')
    axes[idx].set_xlabel('R² (Goodness of Fit)', fontsize=12)
    axes[idx].set_ylabel('Number of Elements', fontsize=12)
    axes[idx].set_title(f'{genotype} Fit Quality Distribution', fontsize=14, fontweight='bold')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
# plt.savefig('fit_quality_distribution.png', dpi=300, bbox_inches='tight')
# print("\n Saved: fit_quality_distribution.png")
# plt.close()
#%%
# ==============================================================================
# Visualize Example Elements
# ==============================================================================

print("\n" + "="*80)
print("STEP 5: Visualizing Example Dose-Response Curves")
print("="*80)

# Select representative examples from each classification
examples = {}
for cls in ['affinity_shift', 'activity_shift', 'combined', 'no_change']:
    cls_elements = [r for r in comparative_results if r.classification == cls]
    if len(cls_elements) > 0:
        # Sort by R² quality and pick best one
        best = sorted(cls_elements, 
                     key=lambda r: min(r.wt_params.r_squared, r.mutant_params.r_squared),
                     reverse=True)[0]
        examples[cls] = best.element_id

print(f"\nGenerating plots for {len(examples)} example elements...")

# analyzer = DoseResponseAnalyzer(
#     fluorescence_data_path='FACSdata.csv',
#     expression_data_paths={
#         'WT':    'WT_elementExpDF_zscore_sub.csv',
#         'H542R': 'H542R_elementExpDF_zscore_sub.csv'
#     })

for cls, element_id in examples.items():
    print(f"  Plotting {cls}: {element_id}")
    
    analyzer.plot_dose_response_comparison(
        element_id=element_id,
        wt_genotype='WT',
        mutant_genotype='G527R'
        # mutant_genotype='H542R' #,
        # save_path=f'example_{cls}_{element_id.replace(":", "_").replace(">", "")}.png'
    )

print("\n Example plots saved!")
#%%
# from dose_response_analyzer_v3 import plot_dose_response_normalized
# for cls, element_id in examples.items():
#     analyzer.plot_dose_response_normalized(
#     element_id=element_id,
#     wt_genotype='WT',
#     mutant_genotype='H542R'
#     )

#%%
# ==============================================================================
# STEP 6: Parameter Comparison Scatter Plots
# ==============================================================================

print("\n" + "="*80)
print("STEP 6: Parameter Comparison Visualizations")
print("="*80)

parameters = ['ec50', 'e_max', 'hill_coef']

for param in parameters:
    print(f"  Generating {param} comparison scatter plot...")
    
    # for version 4
    analyzer.plot_parameter_comparison_scatter(
        wt_genotype='WT',
        # mutant_genotype=None, 
        # mutant_genotype='H542R',
        mutant_genotype='G527R',
        parameter=param,
        log_scale=False,
        split_axis_threshold=50,
        dense_ratio=0.70 # adjust this for how much to give the axes
        # save_path='ec50_comparison_scatter_broken.png'
    )
    # analyzer.plot_parameter_comparison_scatter(
    #     wt_genotype='WT',
    #     mutant_genotype='H542R',
    #     parameter=param,
    #     # log_scale=(param == 'ec50'),
    #     highlight_significant=True,
        # save_path=f'{param}_comparison_scatter.png'
    # )

print("\n Parameter comparison plots saved!")


#%%
# ==============================================================================
# MULTI-GENOTYPE ANALYSIS: Helper + Comparison Plots
# ==============================================================================
#
# Functions added here extend dose_response_FAST_new.py with two comparisons
# from dose_response_FAST_v5.py, adapted to support multiple genotypes:
#
#   _build_paramsUpDown()         – extract per-element Hill parameters into a
#                                   long-format DataFrame (up/down split)
#   plotUpVsDownParams_multi()    – box/pointplot of hill_coef or ec50 by
#                                   motif count × direction, one panel per
#                                   genotype; N annotations are split by
#                                   direction (bug fix vs v5 single-geno version)
#   plot_ec50_cdf_multi()         – empirical CDF of EC50 by motif count,
#                                   activator/repressor panels, genotype
#                                   differentiated by linestyle
#
# Usage cells at the bottom of this section show the calls for WT and G527R.
# ==============================================================================

import seaborn as sns
from matplotlib.lines import Line2D
import statsmodels.api as _sm
from statsmodels.formula.api import ols as _ols
from scipy import stats as _st


# ------------------------------------------------------------------------------
# _build_paramsUpDown
# ------------------------------------------------------------------------------

def _build_paramsUpDown(fitted_params_geno, r_squared_threshold=0.3,
                         excluded_prefixes=None):#('CFH', 'LRIG3', 'POU1F1', 'RARB')):
    """
    Build a long-format parameter DataFrame from a single genotype's
    fitted_params dict.

    Each element is classified as an activator ('up', e_basal < e_max) or
    repressor ('down', e_basal >= e_max) and assigned a motif_count derived
    from the standard Library 2 element-ID suffix:
        ';0'           → 0 intact motifs
        ';N'           → 1 intact motif  (bare integer, no parentheses)
        ';(N1_N2_…)'   → len(split('_')) intact motifs

    Parameters
    ----------
    fitted_params_geno : dict  { element_id : DoseResponseParams }
        Single entry from fitted_params, e.g. fitted_params['WT'].
    r_squared_threshold : float
        Elements with R² below this value are excluded.
    excluded_prefixes : tuple[str]
        Element IDs starting with any of these strings are skipped
        (e.g. synthetic constructs that break motif-count parsing).

    Returns
    -------
    pd.DataFrame with columns:
        ec50, hill_coef, e_delta, motif_count,
        log10_hill_coef, log10_ec50, direction  ('up' | 'down')
    Index: element_id strings.
    """
    rows_up   = {}
    rows_down = {}

    for elem, p in fitted_params_geno.items():

        # ── Exclusions ────────────────────────────────────────────────────
        if excluded_prefixes and any(elem.startswith(pfx)
                                     for pfx in excluded_prefixes):
            continue
        if p.r_squared < r_squared_threshold:
            continue

        # ── Parse motif count from element-ID suffix ──────────────────────
        try:
            motif_suffix = elem.split(';')[1]
        except IndexError:
            continue   # no semicolon → open-chrom / no-motif control; skip

        if motif_suffix == '0':
            num_motifs = 0
        else:
            # Works for both ';N' (single bare int) and ';(N1_N2_…)'
            num_motifs = len(motif_suffix.split('_'))

        # ── Classify direction ────────────────────────────────────────────
        row = [p.ec50, p.hill_coef, abs(p.e_max - p.e_basal), num_motifs,
               p.r_squared, elem.split(';')[0]]
        if p.e_basal < p.e_max:
            rows_up[elem]   = row
        else:
            rows_down[elem] = row

    cols = ['ec50', 'hill_coef', 'e_delta', 'motif_count',
            'r_squared', 'family']
    dfUp   = pd.DataFrame.from_dict(rows_up,   orient='index', columns=cols)
    dfDown = pd.DataFrame.from_dict(rows_down, orient='index', columns=cols)

    for df in (dfUp, dfDown):
        df['log10_hill_coef'] = np.log10(df['hill_coef'])
        df['log10_ec50']      = np.log10(df['ec50'])

    dfUp['direction']   = 'up'
    dfDown['direction'] = 'down'

    return pd.concat([dfUp, dfDown], ignore_index=False)


# ------------------------------------------------------------------------------
# Element subsets – shared `subset=` argument for every plotting function
# ------------------------------------------------------------------------------
#
# "Unperturbed" (native) element = the family member whose intact-motif set is
# the FULL native set for that locus, i.e. nothing knocked out.
#
# NOTE: unperturbed.txt / openChrom_v2.txt / unperturbed_noMotif.txt do NOT
# identify these.  Those list a different, disjoint collection of loci -- zero
# of the 40 responsive-family loci appear in any of them -- so they cannot be
# used to pick the native member of a responsive family.
#
# The native set is instead derived from the full library: for each locus, take
# the union of every motif position seen across all its variants, then the
# native element is the one whose intact-motif set equals that union.  Validated
# against the Lib1 calibration file: all 22 Lib1-covered responsive elements are
# native under this rule, with no disagreement.

NATIVE_REFERENCE_CSV = 'WT_Lib2_recount2.csv'   # full (unfiltered) Library 2 table

_NATIVE_CACHE = {}


def _motif_positions(element_id):
    """Set of intact-motif positions encoded in an element ID."""
    parts = element_id.split(';')
    if len(parts) < 2 or parts[1] == '0':
        return frozenset()
    return frozenset(parts[1].strip('()').split('_'))


def unperturbed_element_ids(reference_csv=None):
    """Element IDs whose motifs are all intact (native / unperturbed).

    Derived from the full library table so that a family whose fully-intact
    member failed the responsiveness filter is not silently misrepresented by
    its most-intact surviving member.
    """
    reference_csv = reference_csv or NATIVE_REFERENCE_CSV
    if reference_csv in _NATIVE_CACHE:
        return _NATIVE_CACHE[reference_csv]

    idx = pd.read_csv(reference_csv, index_col=0).index.astype(str)
    native_set = {}
    for e in idx:
        native_set.setdefault(e.split(';')[0], set()).update(_motif_positions(e))
    ids = {e for e in idx
           if _motif_positions(e) and _motif_positions(e) == native_set[e.split(';')[0]]}
    _NATIVE_CACHE[reference_csv] = ids
    print(f"  native/unperturbed elements in {reference_csv}: {len(ids)}")
    return ids


def _resolve_subset(subset):
    """Normalise the `subset` argument to a set of element IDs, or None."""
    if subset is None:
        return None
    if isinstance(subset, str):
        if subset in ('unperturbed', 'native'):
            return unperturbed_element_ids()
        raise ValueError(f"unknown subset {subset!r}; use 'unperturbed', "
                         "None, or an explicit collection of element IDs")
    return set(subset)


def _apply_subset(df, subset, label=''):
    """Restrict a per-element DataFrame to `subset` (already resolved)."""
    if subset is None:
        return df
    keep = df.index.isin(subset)
    if keep.sum() == 0:
        print(f"  WARNING: subset removed every element{' for ' + label if label else ''}")
    return df[keep]


def _subset_note(subset):
    return 'unperturbed only' if subset is not None else 'all elements'


# ------------------------------------------------------------------------------
# _PARAM_META – display labels for each plottable parameter
# ------------------------------------------------------------------------------

_PARAM_META = {
    'log10_hill_coef': dict(
        title="Hill Coefficient Cooperativity by Motif Count",
        ylabel=r"$\log_{10}$(Hill Coefficient)",
    ),
    'log10_ec50': dict(
        title=r"Half Maximal Response (EC$_{50}$) by Motif Count",
        ylabel=r"$\log_{10}$(EC$_{50}$)",
    ),
    'e_delta': dict(
        title=r"Absolute Response (E$_{\Delta}$) by Motif Count",
        ylabel=r"E$_{\Delta}$",
    ),
}


# ------------------------------------------------------------------------------
# plotUpVsDownParams_multi
# ------------------------------------------------------------------------------

def plotUpVsDownParams_multi(param, paramsUpDown_dict, showfliers=True,
                              sharey=True, auto_log=False, robust_ylim=True,
                              density_norm='width', bw_adjust=0.9, min_n=3,
                              subset=None, kind='violin', swarm_size=None,
                              violin_alpha=None, axes=None, bin_tests=False,
                              p_adjust='bh'):
    """
    Box/pointplot of a fitted Hill parameter stratified by motif count and
    activator/repressor direction, with one subplot per genotype.

    Parameters
    ----------
    param : str
        Column to plot: 'log10_hill_coef', 'log10_ec50', or 'e_delta'.
    paramsUpDown_dict : dict  { genotype_label : pd.DataFrame }
        Build each DataFrame with _build_paramsUpDown(fitted_params[geno]).
        Required columns: [param], 'direction' ('up'|'down'), 'motif_count'.
    showfliers : bool
        Draw outlier points in the boxplot (True) or suppress (False).
    sharey : bool
        Share the y-axis across genotype panels for direct comparison.
    auto_log : bool
        Silently redirect 'hill_coef' -> 'log10_hill_coef' and 'ec50' ->
        'log10_ec50'.  Both span orders of magnitude, so on a linear axis the
        IQR occupies ~6% of the axis and every violin renders as a needle.
    robust_ylim : bool
        Clip the y-axis to the 0.5-99.5 percentile of the pooled data.  A large
        minority of EC50 fits sit exactly on an optimiser bound; unclipped they
        dominate the axis.  Applied to the pooled data so panels stay comparable
        under sharey.
    density_norm, bw_adjust
        Violin shape controls -- see the _VIOLIN_KW note above.  'width' (the
        default) gives every violin the same maximum width, so width no longer
        encodes spread; group size is carried by the n= annotations instead.
    min_n : int
        Strata with fewer than this many elements are drawn as individual points
        rather than a violin.  A KDE over 1-2 observations renders as a
        degenerate sliver that reads as a real distribution.  Ignored when
        kind='swarm', which plots every point regardless of group size.
    kind : {'violin', 'box', 'swarm'}
        'swarm' draws every element as a non-overlapping point, dodged by
        direction, and keeps the median trend line.  Because the motif strata
        here are small (mostly n = 1-31), the swarm shows the actual per-stratum
        sample rather than a KDE fitted to a handful of points -- it is usually
        the more honest read of this figure.
    swarm_size : float or None
        Marker size for kind='swarm'.  None auto-scales from the busiest
        (motif_count, direction) cell, halved for the hue dodge.
    violin_alpha : float or None
        Opacity of the violin fill (kind='violin').  None leaves it opaque;
        0.25 matches the translucent style used by plot_params_by_genotype.
    subset : None | 'unperturbed' | collection of element IDs
        Restrict to a subset of elements.  Note that with subset='unperturbed'
        there is exactly one element per family, so the motif-count axis
        collapses to whatever native motif counts happen to be present -- this
        plot is of limited use on that subset.
    axes : sequence of matplotlib Axes, optional
        One axis per genotype to draw into (used by plot_hill_summary_figure).
        When given, no new figure is created and tight_layout is skipped; the
        shared y-range still comes from the pooled robust limits.
    bin_tests : bool or collection of genotype labels
        Activator vs repressor within each motif-count bin: two-sided
        Mann-Whitney U, drawn as a bracket over each bin's pair of boxes, with
        p adjusted across the bins of that panel (p_adjust: 'bh', 'holm' or
        None).  Bins with fewer than 3 elements in either direction are marked
        'n/a'.  The panel's stats box also gets a two-way ANOVA
        (param ~ direction * motif bin): a significant direction term with a
        non-significant interaction is the formal test that the activator /
        repressor difference holds across motif counts.  True applies it to
        every genotype; a list such as ['WT'] limits it to those panels.  Extra
        headroom is added to every panel so shared y-limits stay identical.

    N-label design
    --------------
    v5 single-genotype version showed the *total* N (up + down combined) above
    each motif-count group.  This function annotates N separately for activators
    ('up') and repressors ('down'), placed at the ±0.2 offset that matches
    seaborn's two-hue dodge layout.  Color of the label matches the direction.
    """
    sns.set_theme(style="whitegrid")

    # Raw hill_coef / ec50 on a linear axis is the root cause of the needle
    # violins; redirect to the log10 columns _build_paramsUpDown already makes.
    if auto_log:
        param = {'hill_coef': 'log10_hill_coef',
                 'ec50':      'log10_ec50'}.get(param, param)

    custom_palette = {'up': '#D6302A', 'down': '#2166AC'}
    # Seaborn dodge offset for 2 hue groups: each box centre is ±0.2 from
    # the category tick.  This is the standard for dodge_gap=0 / width=0.8.
    hue_offset = {'up': -0.2, 'down': +0.2}

    subset = _resolve_subset(subset)
    paramsUpDown_dict = {g: _apply_subset(d, subset, g)
                         for g, d in paramsUpDown_dict.items()}

    genotypes = list(paramsUpDown_dict.keys())
    n_genos   = len(genotypes)

    own_fig = axes is None
    if own_fig:
        fig, axes = plt.subplots(1, n_genos,
                                 figsize=(12 * n_genos, 8),
                                 sharey=sharey, squeeze=False)
        axes_flat = axes[0]
    else:
        axes_flat = list(np.ravel(axes))
        if len(axes_flat) != n_genos:
            raise ValueError(f"axes has {len(axes_flat)} entries; need one per "
                             f"genotype ({n_genos})")
        fig = axes_flat[0].figure

    # Pooled robust limits, computed once so the panels stay comparable under
    # sharey and so a bound-pinned fit in one genotype cannot flatten both.
    pooled = []
    for _g in genotypes:
        _d = paramsUpDown_dict[_g]
        if param == 'e_delta':
            _d = _d[_d['e_delta'] >= 0.25]
        if param in _d:
            pooled.append(_d[param].to_numpy(dtype=float))
    pooled = np.concatenate(pooled) if pooled else np.array([np.nan])

    for ax, geno in zip(axes_flat, genotypes):
        data = paramsUpDown_dict[geno].copy()

        # e_delta: drop degenerate near-flat responses before plotting
        if param == 'e_delta':
            data = data[data['e_delta'] >= 0.25]

        # ── Plots ─────────────────────────────────────────────────────────
        mc_order = sorted(data['motif_count'].unique())
        base = dict(data=data, x='motif_count', y=param,
                    hue='direction', palette=custom_palette,
                    order=mc_order, hue_order=['up', 'down'], ax=ax)

        if kind == 'swarm':
            # Every point is drawn, so the min_n violin/point split is moot.
            size = (_swarm_size(data, param, by=['motif_count', 'direction'],
                                width_frac=0.5)
                    if swarm_size is None else swarm_size)
            n_unplaced = _swarmplot_quiet(dodge=True, size=size, alpha=0.85,
                                          linewidth=0.4, edgecolor='0.25',
                                          legend=False, **base)
            if n_unplaced:
                print(f"  {geno}/{param}: seaborn could not place every swarm "
                      f"point at size={size:.1f}; lower swarm_size.")

        elif kind == 'box':
            sns.boxplot(**base, showfliers=showfliers, width=0.7)

        elif kind == 'violin':
            # A KDE over 1-2 points is a degenerate sliver, not a distribution.
            # Draw those strata as raw points instead of a violin.
            grp_n = data.groupby(['motif_count', 'direction']).size()
            big   = data.set_index(['motif_count', 'direction']).index.map(
                lambda k: grp_n.get(k, 0) >= min_n)
            data_violin = data[np.asarray(big)]
            data_small  = data[~np.asarray(big)]

            sns.violinplot(
                **{**base, 'data': data_violin},
                **_violin_kw(density_norm=density_norm, bw_adjust=bw_adjust,
                             inner='quart')
            )
            if violin_alpha is not None:
                _fade_violin_faces(ax, violin_alpha)
            if not data_small.empty:
                sns.stripplot(
                    **{**base, 'data': data_small},
                    dodge=True, size=6, edgecolor='0.25', linewidth=0.6,
                    legend=False)
        else:
            raise ValueError(f"kind must be 'violin', 'box' or 'swarm', "
                             f"got {kind!r}")

        sns.pointplot(
            data=data, x='motif_count', y=param,
            # estimator=np.mean,
            estimator=np.median,
            hue='direction', palette=custom_palette,
            order=mc_order,
            hue_order=['up', 'down'],
            markers=['o', 's'], linestyles=['-', '--'],
            errorbar=None, ax=ax
        )

        # ── Linear trend with motif count (computed per genotype) ─────────
        # motif_count enters as a NUMERIC predictor, so the 1-df F-test from
        # anova_lm is the OLS slope test (F = t^2), not a one-way ANOVA across
        # motif bins -- hence the 'Linear trend ... OLS p' label.
        stats_lines = []
        # for dir_label, dir_key in [('Up (act.)', 'up'), ('Down (rep.)', 'down')]:
        for dir_label, dir_key in [('Up', 'up'), ('Down', 'down')]:
            sub = data[data['direction'] == dir_key].dropna(
                subset=[param, 'motif_count'])
            if len(sub) < 4:
                continue
            try:
                mdl     = _ols(f'{param} ~ motif_count', data=sub).fit()
                anova_t = _sm.stats.anova_lm(mdl, typ=2)
                p_val   = anova_t['PR(>F)'].iloc[0]
                stats_lines.append(
                    f"Linear trend ({dir_label}):\n"
                    f"  OLS p = {p_val:.2e}"  # R\u00b2 = {mdl.rsquared:.3f}"
                )
            except Exception:
                pass

        do_bins = (bin_tests is True) or (bin_tests and geno in bin_tests)
        if do_bins:
            try:
                tw = data.dropna(subset=[param]).copy()
                tw['_mbin'] = tw['motif_count'].astype(str)
                aov = _sm.stats.anova_lm(
                    _ols(f'{param} ~ C(direction) * C(_mbin)', data=tw).fit(), typ=2)
                p_dir = aov.loc['C(direction)', 'PR(>F)']
                p_int = aov.loc['C(direction):C(_mbin)', 'PR(>F)']
                # one aligned line per test so the taller box stays compact
                # ('=' signs aligned: trend lines read 'OLS p', two-way 'p')
                stats_lines = [f"{s.split(':')[0]:<21}OLS p = {s.split('p = ')[1]}"
                               for s in stats_lines]
                stats_lines.append(f"{'2-way dir.':<21}    p = {p_dir:.2e}\n"
                                   f"{'2-way dir.xmotif':<21}    p = {p_int:.2f}")
            except Exception as exc:
                print(f"  {geno}/{param}: two-way ANOVA failed ({exc})")

        if stats_lines:
            # Bottom-left: the top band is reserved for the n= annotations and
            # the bottom-right for the direction legend.
            ax.text(0.02, 0.03, ('\n' if do_bins else '\n\n').join(stats_lines),
                    transform=ax.transAxes, va='bottom',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                              alpha=0.8, edgecolor='gray'),
                    fontsize=9, family='monospace')

        # ── N annotations: one label per (motif_count, direction) ─────────
        # Use sorted unique motif_count values to build the category list;
        # this is more reliable than parsing tick labels (which may be empty
        # if the canvas has not been rendered yet).
        mc_vals    = sorted(data['motif_count'].unique())
        categories = [str(mc) for mc in mc_vals]

        # Expand y-axis to create headroom above the highest box/whisker
        if robust_ylim:
            _robust_ylim(ax, pooled, headroom=0.14)
            y_lo, y_hi = ax.get_ylim()
            y_range   = y_hi - y_lo
            n_label_y = y_hi - 0.11 * y_range   # inside the headroom band
        else:
            y_lo, y_hi = ax.get_ylim()
            y_range    = y_hi - y_lo if y_hi > y_lo else 1.0
            n_label_y  = y_hi + 0.02 * y_range   # baseline for N text
            ax.set_ylim(y_lo, y_hi + 0.14 * y_range)

        for i, mc in enumerate(mc_vals):
            for direction in ('up', 'down'):
                # NB: named `cell`, not `subset` -- `subset` is the
                # function's element-filter argument and must not be shadowed.
                cell   = data[(data['motif_count'] == mc) &
                              (data['direction']   == direction)]
                n_obs  = cell[param].dropna().shape[0]
                if n_obs == 0:
                    continue
                ax.text(i + hue_offset[direction], n_label_y,
                        f'n={n_obs}',
                        ha='center', va='bottom', size='x-small',
                        color=custom_palette[direction], weight='semibold')

        # ── Per-bin activator vs repressor brackets (above the n labels) ──
        if bin_tests:
            # every panel gets the same extra room so shared limits stay
            # equal: top for the brackets, bottom so the taller stats box
            # sits below the data instead of over the first bins
            y_top = ax.get_ylim()[1]
            ax.set_ylim(y_lo - 0.16 * y_range, y_top + 0.13 * y_range)
        if do_bins:
            rows = []
            for i, mc in enumerate(mc_vals):
                a = data.loc[(data['motif_count'] == mc) &
                             (data['direction'] == 'up'), param].dropna()
                b = data.loc[(data['motif_count'] == mc) &
                             (data['direction'] == 'down'), param].dropna()
                p, dlt = _mwu_test(a, b)
                rows.append(dict(genotype=geno, parameter=param, motif_count=mc,
                                 n_up=len(a), n_down=len(b), p_raw=p,
                                 cliffs_delta=dlt, x=i))
            adj_fn = _PADJUST.get(p_adjust)
            p_adj  = adj_fn([r['p_raw'] for r in rows]) if adj_fn \
                else [r['p_raw'] for r in rows]
            for r, pa in zip(rows, p_adj):
                r['p_adj'] = pa
                if r['n_up'] == 0 or r['n_down'] == 0:
                    continue                      # nothing to compare
                txt = (f'{_pstars(pa)}\np={pa:.2g}' if np.isfinite(pa)
                       else 'n/a\n(n<3)')
                _draw_bracket(ax, r['x'] - 0.2, r['x'] + 0.2,
                              y_top + 0.015 * y_range, 0.02 * y_range, txt,
                              fontsize=8)
            bt = pd.DataFrame(rows).drop(columns='x')
            print(f"\n{geno} {param}: activator vs repressor per motif bin "
                  f"(Mann-Whitney U, p_adjust={p_adjust})")
            print(bt.to_string(index=False, float_format=lambda v: f'{v:.4g}'))

        # ── Formatting ────────────────────────────────────────────────────
        meta = _PARAM_META.get(param, {'title': param, 'ylabel': param})
        ax.set_title(f"{meta['title']}\n{geno}  ({_subset_note(subset)})",
                     fontsize=13, fontweight='bold')
        ax.set_ylabel(meta['ylabel'], fontsize=12)
        ax.set_xlabel("Number of Intact Motifs", fontsize=12)

        # Remove duplicate legend entries introduced by overlapping boxplot
        # and pointplot handles
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[:2], labels[:2], title='Direction',
                  loc='lower right', fontsize=10)

    if own_fig:
        plt.tight_layout()
    # plt.show()
    return fig


# ------------------------------------------------------------------------------
# plot_ec50_cdf_multi
# ------------------------------------------------------------------------------

def plot_ec50_cdf_multi(paramsUpDown_dict, min_n=5, subset=None):
    """
    Empirical cumulative distribution of EC50 by motif count for multiple
    genotypes, with activators and repressors in separate panels.

    Parameters
    ----------
    paramsUpDown_dict : dict  { genotype_label : pd.DataFrame }
        Each DataFrame must have columns: 'ec50', 'motif_count', 'direction'.
        Build with _build_paramsUpDown(fitted_params[geno]).
    min_n : int
        Minimum number of elements per (genotype, direction, motif_count) group
        required to draw a CDF curve.  Groups smaller than min_n are silently
        skipped.
    subset : None | 'unperturbed' | collection of element IDs
        Restrict to a subset of elements before building the CDFs.

    Visual encoding
    ---------------
    Color     → motif count  (viridis palette, consistent across panels)
    Linestyle → genotype     (solid, dashed, dotted, dash-dot)
    """
    subset = _resolve_subset(subset)
    paramsUpDown_dict = {g: _apply_subset(d, subset, g)
                         for g, d in paramsUpDown_dict.items()}

    genotypes  = list(paramsUpDown_dict.keys())
    directions = [('down', 'Repressors'), ('up', 'Activators')]

    ls_cycle = ['-', '--', ':', '-.']
    geno_ls  = {g: ls_cycle[i % len(ls_cycle)] for i, g in enumerate(genotypes)}

    # Collect all unique motif counts present across all genotypes
    all_mc = sorted({
        int(mc)
        for df in paramsUpDown_dict.values()
        for mc in df['motif_count'].unique()
    })
    mc_colors = dict(zip(all_mc, sns.color_palette('viridis', len(all_mc))))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (direction, dir_label) in zip(axes, directions):

        for geno in genotypes:
            df  = paramsUpDown_dict[geno]
            sub = df[df['direction'] == direction].dropna(subset=['ec50'])
            ls  = geno_ls[geno]

            for mc in all_mc:
                grp = sub[sub['motif_count'] == mc]['ec50'].values
                if len(grp) < min_n:
                    continue
                x_sorted = np.sort(grp)
                y_cdf    = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
                ax.step(x_sorted, y_cdf,
                        color=mc_colors[mc], linestyle=ls, linewidth=2.0,
                        where='post', alpha=0.9)

        # ── Legend ────────────────────────────────────────────────────────
        legend_handles = []

        for mc, color in mc_colors.items():
            has_data = any(
                len(df[(df['direction'] == direction) &
                       (df['motif_count'] == mc)]) >= min_n
                for df in paramsUpDown_dict.values()
            )
            if not has_data:
                continue
            plural = '' if mc == 1 else 's'
            legend_handles.append(
                Line2D([0], [0], color=color, lw=2,
                       label=f'{mc} intact motif{plural}'))

        for geno in genotypes:
            legend_handles.append(
                Line2D([0], [0], color='gray', linestyle=geno_ls[geno],
                       lw=2, label=geno))

        ax.legend(handles=legend_handles, fontsize=9, loc='upper left')
        ax.set_xscale('log')
        ax.set_title(f'{dir_label}\n\u2014' + r'EC$_{50}$ CDF by Motif Count',
                     fontsize=13, fontweight='bold')
        ax.set_xlabel(r'EC$_{50}$ (Concentration)', fontsize=12)
        ax.set_ylabel('Cumulative Proportion', fontsize=12)
        ax.set_ylim(0, 1.05)
        ax.grid(True, which='both', ls='-', alpha=0.3)

    plt.suptitle(
        r'EC$_{50}$ Cumulative Distribution: Activators vs Repressors\n'
        'Genotypes: ' + ' vs '.join(genotypes),
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    # plt.show()
    # return fig


# ------------------------------------------------------------------------------
# plot_params_by_genotype – collapsed (no motif-count stratification)
# ------------------------------------------------------------------------------

_COLLAPSED_META = {
    'hill_coef': dict(label='Hill coefficient (n)',       log=True),
    'ec50':      dict(label=r'EC$_{50}$',                  log=True),
    'e_delta':   dict(label=r'Response magnitude (E$_\Delta$)', log=False),
}

_GENO_COLORS = {'WT': '#3F3F3F', 'G527R': '#B8860B'}

# ------------------------------------------------------------------------------
# Violin appearance
# ------------------------------------------------------------------------------
# Why the raw-scale violins render as needles:
#
#   1. Heavy right tail.  hill_coef spans 0.03-120 and EC50 spans one bounded
#      decade, so on a linear axis the IQR occupies ~6% of the axis (WT) and the
#      whole distribution collapses into a spike.  log10 is the single biggest
#      improvement.
#   2. seaborn's default density_norm='area' gives every violin the SAME AREA,
#      so a wide-spread stratum is drawn thin and a narrow-spread stratum fat.
#      Width then encodes spread rather than density, which is what makes the
#      motif-stratified panels look erratic.  density_norm='width' fixes this.
#   3. cut=2 (default) extends the KDE two bandwidths past the data, producing
#      the impossible sub-zero tails; cut=0 clips to the observed range.
#
# NOTE: density_norm='width' deliberately discards n, so every function below
# annotates n explicitly.  Use density_norm='count' if you want width to encode
# group size instead.

_VIOLIN_KW = dict(density_norm='width', cut=0, bw_adjust=0.9, inner='box',
                  linewidth=1.0)


def _violin_kw(**overrides):
    kw = dict(_VIOLIN_KW)
    kw.update(overrides)
    return kw


def _fade_violin_faces(ax, alpha):
    """Make the violin FILL translucent while leaving the outline opaque.

    Passing alpha= straight to sns.violinplot fades the whole PolyCollection,
    edge included, which leaves the violin shape hard to read once the fill is
    mostly transparent.  Setting the face RGBA directly keeps the outline and
    the inner box (drawn as Line2D, untouched here) at full strength.

    Only PolyCollections are altered, so an overlaid stripplot -- a
    PathCollection -- keeps its own alpha.
    """
    from matplotlib.collections import PolyCollection
    for coll in ax.collections:
        if not isinstance(coll, PolyCollection):
            continue
        fc = coll.get_facecolor().copy()
        if fc.size:
            fc[:, 3] = alpha
            coll.set_facecolor(fc)


def _swarm_size(d, ycol, fallback=3.0, by='genotype', width_frac=1.0):
    """Marker size for a swarm, scaled down as the busiest group grows.

    seaborn lays swarm points out without overlap and warns once it runs out of
    room; shrinking the marker with n keeps that from happening on the ~200-
    element panels while leaving small subsets (e.g. unperturbed) readable.

    by : column(s) defining one swarm cluster -- 'genotype' for the collapsed
        panels, ['motif_count', 'direction'] for the dodged motif-stratified
        ones.
    width_frac : fraction of a category slot one cluster occupies.  Dodged
        hue groups get half the width, so their markers must be smaller again.
    """
    n = d.groupby(by)[ycol].size().max() if len(d) else 0
    base = max(fallback, 5.0) if n <= 30 else float(45.0 / np.sqrt(n))
    return float(np.clip(base * width_frac, 1.5, 6.0))


def _swarmplot_quiet(**kwargs):
    """sns.swarmplot, returning the number of points seaborn could not place.

    seaborn raises a UserWarning per overcrowded group; this collapses them
    into a count the caller can report once.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', UserWarning)
        sns.swarmplot(**kwargs)
    return sum(1 for w in caught if 'points cannot be placed' in str(w.message).lower())


def _robust_ylim(ax, values, lo_q=0.005, hi_q=0.995, pad=0.08, headroom=0.0):
    """Set y-limits from robust quantiles so bound-pileup outliers do not
    stretch the axis.  Returns the (lo, hi) actually applied."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return ax.get_ylim()
    lo, hi = np.quantile(v, lo_q), np.quantile(v, hi_q)
    if hi <= lo:
        lo, hi = v.min(), v.max()
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    ax.set_ylim(lo - pad * span, hi + (pad + headroom) * span)
    return ax.get_ylim()


def report_bound_pileup(fitted_params, r_squared_threshold=0.3, tol=1e-3):
    """Fraction of fits sitting exactly on the EC50 / Hill optimiser bounds.

    A fit pinned to a bound is not an estimate -- it means the dose range did
    not bracket the element's EC50.  These points are a genuine spike of
    identical values, so they distort any density estimate; this reports how
    many there are rather than hiding them.
    """
    rows = []
    for geno, params in fitted_params.items():
        p = [v for v in params.values() if v.r_squared >= r_squared_threshold]
        if not p:
            continue
        ec = np.array([v.ec50 for v in p])
        hc = np.array([v.hill_coef for v in p])
        lo, hi = ec.min(), ec.max()
        rows.append(dict(
            genotype=geno, n=len(p),
            ec50_at_low=float(np.mean(ec <= lo * (1 + tol))),
            ec50_at_high=float(np.mean(ec >= hi * (1 - tol))),
            hill_gt_50=float(np.mean(hc > 50)),
            hill_at_ub150=float(np.mean(hc >= 150 * (1 - tol)))))
    df = pd.DataFrame(rows)
    print("\nOptimiser-bound pileup (fraction of fits at a bound):")
    print(df.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return df


def _pstars(p):
    if not np.isfinite(p):
        return 'n/a'
    if p < 1e-3:
        return '***'
    if p < 1e-2:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def _cliffs_delta(a, b):
    """Cliff's delta from the Mann-Whitney U statistic (a vs b)."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return np.nan
    u = _st.mannwhitneyu(a, b, alternative='two-sided').statistic
    return 2.0 * u / (n1 * n2) - 1.0


def _draw_bracket(ax, x1, x2, y, h, text, fontsize=11):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
            lw=1.3, c='0.25', clip_on=False)
    ax.text((x1 + x2) / 2, y + h, text,
            ha='center', va='bottom', fontsize=fontsize,
            color='0.15', clip_on=False)


def plot_params_by_genotype(paramsUpDown_dict,
                            genotype_wt='WT',
                            genotype_mut='G527R',
                            params=('hill_coef', 'ec50', 'e_delta'),
                            kind='violin',
                            # kind='swarm',
                            paired=False,
                            rollup='element',
                            subset=None,
                            e_delta_min=None,
                            show_points=True,
                            violin_alpha=0.25,
                            point_size=3.0,
                            point_alpha=0.55,
                            swarm_size=None,
                            robust_ylim=True,
                            density_norm='width',
                            bw_adjust=0.9,
                            save_path='hill_params_by_genotype.png',
                            axes=None):
    """Collapsed genotype comparison of fitted Hill parameters.

    All elements are pooled: no motif-count stratification and no
    activator/repressor split.  One panel per parameter, with a significance
    bracket carrying the p-value.

    Parameters
    ----------
    paramsUpDown_dict : dict { genotype : DataFrame }
        Built with _build_paramsUpDown(fitted_params[geno]); the R2 threshold
        and synthetic-element exclusions applied there carry through here.
    params : tuple[str]
        Any of 'hill_coef', 'ec50', 'e_delta'.  hill_coef and EC50 are drawn on
        a log10 axis because both span orders of magnitude.
    kind : {'violin', 'box', 'swarm'}
        'swarm' plots every element as a non-overlapping point and overlays a
        slim unfilled box for the median/IQR, which a bare swarm cannot show.
        It suppresses the stripplot overlay (the swarm already is the points).
        Best on the smaller subsets -- at ~200 elements per group the markers
        shrink a long way to fit; 'violin' stays more legible there.
    paired : bool
        False -> Mann-Whitney U across all fitted elements per genotype
                 (the two sets are not identical), effect size Cliff's delta.
        True  -> restrict to elements fit in BOTH genotypes and run a Wilcoxon
                 signed-rank test on the per-element pairs.  Fewer elements, but
                 it removes element identity as a confounder.
    rollup : {'element', 'family'}
        'element' -> one observation per fitted element (default).
        'family'  -> collapse each locus to its median first, so loci
                     contributing 30 perturbation variants do not outweigh loci
                     contributing 3.  Families vary widely in size here, so the
                     element-level test is effectively family-size weighted.
    subset : None | 'unperturbed' | collection of element IDs
        Restrict to a subset of elements.  subset='unperturbed' keeps only the
        native, all-motifs-intact member of each family -- one element per
        locus, so rollup becomes a no-op and n drops sharply.  Check the printed
        n before reading the p-values.
    e_delta_min : float or None
        Optional floor on E_delta, mirroring the 0.25 cut used in the
        motif-count plots to drop degenerate near-flat fits.  None = no filter.
    violin_alpha : float
        Opacity of the violin FILL only; 0.25 = ~75% transparent.  The outline
        and the inner box stay opaque so the shape reads against the points.
        Ignored when kind='box'.
    point_size, point_alpha : float
        Overlaid stripplot markers.  Sized to stay legible now that the fill is
        translucent; drop point_size or set show_points=False for dense panels.
    swarm_size : float or None
        Marker size for kind='swarm'.  None auto-scales it from the largest
        group so seaborn can place every point; set it explicitly to override.
    robust_ylim : bool
        Clip the y-axis to the 0.5-99.5 percentile range.  ~10-18% of EC50 fits
        sit exactly on an optimiser bound (see report_bound_pileup); without
        this they stretch the axis and flatten the visible distribution.
    density_norm, bw_adjust
        Violin shape controls -- see the _VIOLIN_KW note above.
    axes : sequence of matplotlib Axes, optional
        One axis per parameter to draw into (used by plot_hill_summary_figure).
        When given, the suptitle, tight_layout, save and show are all skipped.
    """
    sns.set_theme(style='whitegrid')

    genos   = [genotype_wt, genotype_mut]
    palette = {g: _GENO_COLORS.get(g, c)
               for g, c in zip(genos, ['#3F3F3F', '#B8860B'])}

    # ── Assemble a long frame, one row per (element, genotype) ────────────────
    subset = _resolve_subset(subset)
    frames = []
    for g in genos:
        df = _apply_subset(paramsUpDown_dict[g], subset, g).copy()
        if e_delta_min is not None:
            df = df[df['e_delta'] >= e_delta_min]
        df['genotype']   = g
        df['element_id'] = df.index
        if rollup == 'family':
            num = [c for c in ('ec50', 'hill_coef', 'e_delta') if c in df]
            df = (df.groupby('family')[num].median().reset_index()
                    .rename(columns={'family': 'element_id'}))
            df['genotype'] = g
        frames.append(df)
    long = pd.concat(frames, ignore_index=True)

    if paired:
        shared = set(frames[0]['element_id']) & set(frames[1]['element_id'])
        long   = long[long['element_id'].isin(shared)]
        print(f"Paired mode: {len(shared)} elements fit in both genotypes")

    own_fig = axes is None
    if own_fig:
        fig, axes = plt.subplots(1, len(params),
                                 figsize=(5.2 * len(params), 5.8))
        axes = np.atleast_1d(axes)
    else:
        axes = list(np.ravel(axes))
        if len(axes) != len(params):
            raise ValueError(f"axes has {len(axes)} entries; need one per "
                             f"parameter ({len(params)})")
        fig = axes[0].figure

    stats_rows = []

    for ax, param in zip(axes, params):
        meta   = _COLLAPSED_META[param]
        use_log = meta['log']
        ycol   = f'_plot_{param}'

        d = long.dropna(subset=[param]).copy()
        if use_log:
            d = d[d[param] > 0]
            d[ycol] = np.log10(d[param])
        else:
            d[ycol] = d[param]

        base = dict(data=d, x='genotype', y=ycol, order=genos,
                    hue='genotype', hue_order=genos, palette=palette,
                    legend=False, ax=ax)

        if kind == 'violin':
            sns.violinplot(**base,
                           **_violin_kw(density_norm=density_norm,
                                        bw_adjust=bw_adjust))
            _fade_violin_faces(ax, violin_alpha)

        elif kind == 'box':
            sns.boxplot(**base, showfliers=False)

        elif kind == 'swarm':
            # The swarm IS the data layer, so the stripplot overlay is
            # suppressed below.  A slim unfilled box is kept on top purely for
            # the median / IQR, which a bare swarm does not convey.
            size = _swarm_size(d, ycol, point_size) if swarm_size is None \
                else swarm_size
            n_unplaced = _swarmplot_quiet(size=size, alpha=0.85,
                                          linewidth=0.4, edgecolor='0.25',
                                          **base)
            if n_unplaced:
                print(f"  {param}: seaborn could not place every swarm point "
                      f"at size={size:.1f}. Lower swarm_size, or use "
                      f"kind='violin' at this n.")
            sns.boxplot(**base, showfliers=False, width=0.28, fill=False,
                        linewidth=1.4, zorder=4)

        else:
            raise ValueError(f"kind must be 'violin', 'box' or 'swarm', "
                             f"got {kind!r}")

        if show_points and kind != 'swarm':
            sns.stripplot(data=d, x='genotype', y=ycol, order=genos,
                          color='0.15', size=point_size, alpha=point_alpha,
                          jitter=0.18, ax=ax, zorder=3)

        a = d.loc[d['genotype'] == genotype_wt,  ycol].to_numpy()
        b = d.loc[d['genotype'] == genotype_mut, ycol].to_numpy()

        # ── Test ─────────────────────────────────────────────────────────────
        if paired:
            wide = (d.pivot_table(index='element_id', columns='genotype',
                                  values=ycol, aggfunc='median')
                      .dropna(subset=genos))
            a, b = wide[genotype_wt].to_numpy(), wide[genotype_mut].to_numpy()
            if len(a) >= 6 and np.any(a != b):
                res = _st.wilcoxon(a, b, alternative='two-sided')
                p, stat_name = res.pvalue, 'Wilcoxon'
            else:
                p, stat_name = np.nan, 'Wilcoxon'
            effect = np.median(b - a)
            eff_name = 'median paired diff'
        else:
            if len(a) >= 3 and len(b) >= 3:
                p = _st.mannwhitneyu(a, b, alternative='two-sided').pvalue
            else:
                p = np.nan
            stat_name = 'Mann-Whitney U'
            effect    = _cliffs_delta(a, b)
            eff_name  = "Cliff's delta"

        # ── Axis limits, then bracket in the headroom above the data ─────────
        if robust_ylim:
            _robust_ylim(ax, d[ycol], headroom=0.22)
        else:
            y_lo, y_hi = ax.get_ylim()
            ax.set_ylim(y_lo, y_hi + 0.22 * (y_hi - y_lo))

        y_lo, y_hi = ax.get_ylim()
        span   = y_hi - y_lo
        y_brac = y_hi - 0.17 * span
        p_txt  = f"{_pstars(p)}   p = {p:.2e}" if np.isfinite(p) else 'p = n/a'
        _draw_bracket(ax, 0, 1, y_brac, 0.035 * span, p_txt)

        # ── Formatting ───────────────────────────────────────────────────────
        ylab = meta['label']
        ax.set_ylabel(rf'$\log_{{10}}$({ylab})' if use_log else ylab,
                      fontsize=12)
        ax.set_xlabel('')
        ax.set_title(meta['label'], fontsize=13, fontweight='bold')
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f'{genos[0]}\nn={len(a)}',
                            f'{genos[1]}\nn={len(b)}'], fontsize=11)

        stats_rows.append(dict(
            parameter=param, test=stat_name,
            n_wt=len(a), n_mut=len(b),
            median_wt=float(np.median(a)) if len(a) else np.nan,
            median_mut=float(np.median(b)) if len(b) else np.nan,
            p_value=p, effect=effect, effect_name=eff_name,
            log10_scale=use_log))

    mode = 'paired, shared elements' if paired else 'unpaired, all fitted elements'
    unit = 'families' if rollup == 'family' else 'elements'
    mode = f'{mode}; unit = {unit}; {_subset_note(subset)}'
    if own_fig:
        plt.suptitle(
            f'Hill parameters: {genotype_wt} vs {genotype_mut}  ({mode})',
            fontsize=15, fontweight='bold', y=1.01)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    stats_df = pd.DataFrame(stats_rows)
    print(f"\nCollapsed parameter comparison ({mode}):")
    print(stats_df.to_string(index=False,
                             float_format=lambda v: f'{v:.4g}'))
    return fig, stats_df


# ------------------------------------------------------------------------------
# plot_params_anyVsNone_by_genotype – simplified bulk + any/none comparison
# ------------------------------------------------------------------------------

def _mwu_test(a, b):
    """Two-sided Mann-Whitney U p-value and Cliff's delta; NaN if a group < 3."""
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    p = _st.mannwhitneyu(a, b, alternative='two-sided').pvalue
    return p, _cliffs_delta(a, b)


def _median_raw(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else np.nan


def _holm(pvals):
    """Holm-Bonferroni step-down adjustment over the finite entries of pvals."""
    p = np.asarray(pvals, float)
    out = np.full(p.shape, np.nan)
    idx = np.where(np.isfinite(p))[0]
    if idx.size == 0:
        return out
    order = idx[np.argsort(p[idx])]
    m = idx.size
    running = 0.0
    for rank, oi in enumerate(order):
        running = max(running, (m - rank) * p[oi])
        out[oi] = min(running, 1.0)
    return out


def _benjamini_hochberg(pvals):
    """Benjamini-Hochberg FDR adjustment over the finite entries of pvals.

    Returns BH-adjusted p-values (q-values) controlling the expected PROPORTION
    of false positives among the rejected tests -- more powerful than Holm's
    family-wise control, and the appropriate choice for an exploratory screen.
    Non-finite inputs (tests skipped for small n) pass through as NaN and are
    excluded from the test count m.
    """
    p = np.asarray(pvals, float)
    out = np.full(p.shape, np.nan)
    idx = np.where(np.isfinite(p))[0]
    m = idx.size
    if m == 0:
        return out
    order  = idx[np.argsort(p[idx])]                 # positions, ascending p
    ranked = p[order]
    adj    = ranked * m / np.arange(1, m + 1)         # p * m / rank
    adj    = np.minimum.accumulate(adj[::-1])[::-1]   # enforce monotonicity
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


# Registry so p_adjust dispatches to a method (or raw when unrecognised/None).
_PADJUST = {'bh': _benjamini_hochberg, 'fdr_bh': _benjamini_hochberg,
            'fdr': _benjamini_hochberg, 'holm': _holm}
_PADJUST_LABEL = {'bh': 'BH-FDR', 'fdr_bh': 'BH-FDR', 'fdr': 'BH-FDR',
                  'holm': 'Holm'}


_DIR_COLORS = {'up': '#D6302A', 'down': '#2166AC'}   # activator red, repressor blue
_DIR_LABEL  = {'up': 'Activator', 'down': 'Repressor'}


def plot_params_anyVsNone_by_genotype(
        paramsUpDown_dict,
        genotype_wt='WT', genotype_mut='G527R',
        params=('hill_coef', 'ec50', 'e_delta'),
        any_motifs=None,
        include_bulk=False,
        collapse_motifs=False,
        subset=None,
        e_delta_min=None,
        alpha_wt=0.95,
        alpha_mut=0.40,
        p_adjust='bh',
        save_path='hill_params_anyVsNone_by_genotype.png',
        axes=None,
        direction_tests=False):
    """Simplified sibling of plot_params_by_genotype(): bulk + any/none boxplots.

    Each parameter panel is split by BOTH activator/repressor and genotype.
    Encoding:
        fill COLOUR  -> direction  (activator = red, repressor = blue)
        fill ALPHA   -> genotype   (WT opaque = alpha_wt, mutant faint = alpha_mut)
    x-axis motif groups (each drawn only if it has data):

        'None (0)'      0 intact motifs (perturbation ';0' elements)
        'Any (motifs)'  every motif-bearing element (default, any_motifs=None);
                        capped to 'Any (1-4)' etc. if any_motifs is given.
        'All (bulk)'    every fitted element, motifs 0-7   [only if include_bulk=True]

    By default just the two meaningful categories are shown -- 'Any' vs 'None (0)'.
    An empty group is dropped, so subset='unperturbed' (no 0-motif member) collapses
    to a single 'Any' category instead of duplicating it as a redundant bulk box.
    Set include_bulk=True only if you also want the pooled 0-7 box.

    collapse_motifs=True drops the motif split entirely: each panel shows a
    single 'All elements' category (every fitted element, motifs 0-7) with the
    four direction x genotype boxes.  Overrides any_motifs / include_bulk; the
    within-genotype None-vs-Any test is skipped (no NONE/ANY groups exist), so
    the stats table holds only the per-direction WT-vs-mutant comparisons (plus
    the activator-vs-repressor tests when direction_tests=True).

    0-motif group: _build_paramsUpDown skips bare-locus IDs, so the native
    bound-no-motif and open-chromatin controls (no ';' suffix) are already out;
    'None (0)' therefore holds only perturbation-derived ';0' elements -- the
    motif-matched contrast to 'Any'.  Elements with 5-7 motifs are excluded from
    'Any' (per the 1-4 definition) but still count in 'All (bulk)'.

    Tests (Mann-Whitney U, Cliff's delta; rank-based, so the log10 axis on
    hill_coef / EC50 leaves the p-values unchanged), all computed WITHIN a single
    direction so activators and repressors are never mixed:
      * between genotype : WT vs mutant, per (group x direction) -- drawn as a
        bracket over each same-colour alpha pair.
      * within  genotype : None (0) vs Any (1-4), per (genotype x direction) --
        reported in the returned table (not drawn, to keep the 12-box panel legible).
      * activator vs repressor (direction_tests=True only) : within each
        genotype, per group -- the one comparison that deliberately crosses
        directions.  Drawn as two stacked brackets above the between-genotype
        ones (lower = WT, upper = mutant), each tagged with its genotype.
    p-values are Benjamini-Hochberg FDR-adjusted across the figure by default
    (p_adjust='bh'); pass p_adjust='holm' for Holm FWER, or None for raw p.  The
    adjustment family is every test in the figure (all comparison types, all
    three parameters), so switching direction_tests on also shifts the adjusted
    p of the between-genotype brackets slightly.  n per box is printed under the
    boxes and in the table.

    axes : one matplotlib Axes per parameter to draw into (used by
    plot_hill_summary_figure).  When given, the suptitle, tight_layout, save and
    show are skipped; the legend still goes on the last axis.

    Returns (fig, stats_df).
    """
    from matplotlib.patches import Patch
    import matplotlib.colors as mcolors
    sns.set_theme(style='whitegrid')
    genos = [genotype_wt, genotype_mut]
    alpha = {genotype_wt: alpha_wt, genotype_mut: alpha_mut}

    # 'Any' = every motif-bearing element by default (any_motifs=None -> count>=1),
    # or a capped set if any_motifs is given, e.g. (1,2,3,4).  'None (0)' is the
    # 0-motif contrast; it is auto-dropped below when a subset has no 0-motif
    # member (e.g. subset='unperturbed'), leaving a single 'Any' category rather
    # than duplicating it as a redundant 'All (bulk)'.
    if any_motifs is None:
        ANY = 'Any (motifs)'
        _any_mask = lambda mc: mc >= 1
    else:
        any_motifs = tuple(sorted(set(int(m) for m in any_motifs)))
        ANY = f'Any ({min(any_motifs)}-{max(any_motifs)})'
        _any_mask = lambda mc: mc.isin(any_motifs)
    NONE = 'None (0)'
    ALL  = 'All elements' if collapse_motifs else 'All (bulk)'
    if collapse_motifs:
        include_bulk = True
        group_order  = [ALL]
    else:
        group_order = ([ALL] if include_bulk else []) + [NONE, ANY]

    # combined hue = 'direction|genotype'; colour from direction, alpha from genotype
    hue_order = [f'{d}|{g}' for d in ('up', 'down') for g in genos]
    hue_off   = dict(zip(hue_order, [-0.3, -0.1, 0.1, 0.3]))   # seaborn 4-hue dodge
    def _rgba(key):
        d, g = key.split('|')
        return (*mcolors.to_rgb(_DIR_COLORS[d]), alpha[g])
    hue_palette = {k: _rgba(k) for k in hue_order}

    # ── Long frame: one row per (element, genotype, motif-group) ─────────────
    subset = _resolve_subset(subset)
    frames = []
    for g in genos:
        df = _apply_subset(paramsUpDown_dict[g], subset, g).copy()
        if e_delta_min is not None:
            df = df[df['e_delta'] >= e_delta_min]
        df['genotype'] = g
        df['hue_key']  = df['direction'].astype(str) + '|' + g
        buckets = []
        if include_bulk:
            b = df.copy();                                 b['mgroup'] = ALL;  buckets.append(b)
        if not collapse_motifs:
            b = df[df['motif_count'] == 0].copy();         b['mgroup'] = NONE; buckets.append(b)
            b = df[_any_mask(df['motif_count'])].copy();   b['mgroup'] = ANY;  buckets.append(b)
        frames.append(pd.concat(buckets, ignore_index=True))
    long = pd.concat(frames, ignore_index=True)

    # drop motif groups with no data at all (request 1: unperturbed -> no None)
    present = [grp for grp in group_order if (long['mgroup'] == grp).any()]
    dropped_groups = [grp for grp in group_order if grp not in present]
    if dropped_groups:
        print(f"  omitted empty group(s): {dropped_groups}")

    own_fig = axes is None
    if own_fig:
        panel_w = 3.6 if len(present) == 1 else 5.8
        fig, axes = plt.subplots(1, len(params), figsize=(panel_w * len(params), 6.0))
        axes = np.atleast_1d(axes)
    else:
        axes = list(np.ravel(axes))
        if len(axes) != len(params):
            raise ValueError(f"axes has {len(axes)} entries; need one per "
                             f"parameter ({len(params)})")
        fig = axes[0].figure

    stats_rows    = []
    bracket_specs = []   # (ax_index, stat_idx, x1, x2, tier, tag)
    ax_geom       = {}   # ax_index -> (data_hi, head)

    # Bracket tiers, as fractions of the headroom above the data:
    #   0 = between-genotype (short, side by side), 1 = WT act-vs-rep,
    #   2 = mutant act-vs-rep.  Tiers 1-2 overlap horizontally, so they stack.
    if direction_tests:
        head_frac = 0.75
        tier_y    = {0: 0.06, 1: 0.38, 2: 0.70}
    else:
        head_frac = 0.30
        tier_y    = {0: 0.45}

    for ai, (ax, param) in enumerate(zip(axes, params)):
        meta    = _COLLAPSED_META[param]
        use_log = meta['log']
        ycol    = f'_plot_{param}'

        d = long.dropna(subset=[param]).copy()
        if use_log:
            d = d[d[param] > 0]
            d[ycol] = np.log10(d[param])
        else:
            d[ycol] = d[param]

        sns.boxplot(data=d, x='mgroup', y=ycol, order=present,
                    hue='hue_key', hue_order=hue_order, palette=hue_palette,
                    saturation=1.0, showfliers=False, ax=ax)
        ax.legend_.remove() if ax.legend_ else None

        def _v(grp, direction, g):
            m = ((d['mgroup'] == grp) & (d['direction'] == direction)
                 & (d['genotype'] == g))
            return d.loc[m, ycol].to_numpy()
        def _rv(grp, direction, g):
            m = ((d['mgroup'] == grp) & (d['direction'] == direction)
                 & (d['genotype'] == g))
            return d.loc[m, param].to_numpy()

        # between-genotype (WT vs mut), per (group x direction)
        for gi, grp in enumerate(present):
            for direction in ('up', 'down'):
                a = _v(grp, direction, genotype_wt)
                b = _v(grp, direction, genotype_mut)
                p, dlt = _mwu_test(a, b)
                stats_rows.append(dict(
                    parameter=param, comparison='between-genotype',
                    group=grp, direction=_DIR_LABEL[direction],
                    g1=genotype_wt, g2=genotype_mut, n1=len(a), n2=len(b),
                    median1=_median_raw(_rv(grp, direction, genotype_wt)),
                    median2=_median_raw(_rv(grp, direction, genotype_mut)),
                    p_raw=p, cliffs_delta=dlt, log10_scale=use_log))
                if np.isfinite(p):
                    bracket_specs.append((
                        ai, len(stats_rows) - 1,
                        gi + hue_off[f'{direction}|{genotype_wt}'],
                        gi + hue_off[f'{direction}|{genotype_mut}'], 0, ''))

        # activator vs repressor, within each genotype, per group
        if direction_tests:
            for gi, grp in enumerate(present):
                for tier, g in enumerate(genos, start=1):
                    a = _v(grp, 'up',   g)
                    b = _v(grp, 'down', g)
                    p, dlt = _mwu_test(a, b)
                    stats_rows.append(dict(
                        parameter=param, comparison='activator-vs-repressor',
                        group=grp, direction='Activator vs Repressor',
                        g1=g, g2=g, n1=len(a), n2=len(b),
                        median1=_median_raw(_rv(grp, 'up',   g)),
                        median2=_median_raw(_rv(grp, 'down', g)),
                        p_raw=p, cliffs_delta=dlt, log10_scale=use_log))
                    if np.isfinite(p):
                        bracket_specs.append((
                            ai, len(stats_rows) - 1,
                            gi + hue_off[f'up|{g}'],
                            gi + hue_off[f'down|{g}'], tier, g))

        # within-genotype (None vs Any), per (genotype x direction) -- table only
        if NONE in present and ANY in present:
            for g in genos:
                for direction in ('up', 'down'):
                    a = _v(NONE, direction, g)
                    b = _v(ANY,  direction, g)
                    p, dlt = _mwu_test(a, b)
                    stats_rows.append(dict(
                        parameter=param, comparison='within-genotype',
                        group=f'{NONE} vs {ANY}', direction=_DIR_LABEL[direction],
                        g1=g, g2=g, n1=len(a), n2=len(b),
                        median1=_median_raw(_rv(NONE, direction, g)),
                        median2=_median_raw(_rv(ANY, direction, g)),
                        p_raw=p, cliffs_delta=dlt, log10_scale=use_log))

        # robust y-limits + headroom for the between-genotype brackets
        v = d[ycol].to_numpy(); v = v[np.isfinite(v)]
        lo, hi = (np.quantile(v, 0.005), np.quantile(v, 0.995)) if v.size else (0, 1)
        if hi <= lo:
            hi = lo + 1.0
        rng     = hi - lo
        data_lo = lo - 0.08 * rng
        data_hi = hi + 0.08 * rng
        head    = head_frac * rng
        ax.set_ylim(data_lo, data_hi + head)
        ax_geom[ai] = (data_hi, head)

        # n under each of the up-to-4 boxes per group
        for gi, grp in enumerate(present):
            for key in hue_order:
                direction, g = key.split('|')
                n = len(_v(grp, direction, g))
                if n == 0:
                    continue
                ax.text(gi + hue_off[key], data_lo + 0.01 * rng, str(n),
                        ha='center', va='bottom', fontsize=7,
                        color=_DIR_COLORS[direction], weight='semibold')

        ylab = meta['label']
        ax.set_ylabel(rf'$\log_{{10}}$({ylab})' if use_log else ylab, fontsize=12)
        ax.set_xlabel('')
        ax.set_title(ylab, fontsize=13, fontweight='bold')

    # ── Multiple-comparison adjust across every test in the figure ───────────
    adj_fn  = _PADJUST.get(p_adjust)          # None -> raw (no adjustment)
    use_adj = adj_fn is not None
    p_adj   = adj_fn([r['p_raw'] for r in stats_rows]) if use_adj \
        else [np.nan] * len(stats_rows)
    for r, pa in zip(stats_rows, p_adj):
        r['p_adj'] = pa

    for ai, sidx, x1, x2, tier, tag in bracket_specs:
        ax = axes[ai]
        data_hi, head = ax_geom[ai]
        p = stats_rows[sidx]['p_adj'] if use_adj else stats_rows[sidx]['p_raw']
        # keep the tick height constant in data units whatever head_frac is
        _draw_bracket(ax, x1, x2, data_hi + tier_y[tier] * head,
                      0.015 * head / head_frac,
                      f'{_pstars(p)} ({tag})' if tag else _pstars(p),
                      fontsize=8)

    # shared legend: colour = direction, alpha = genotype
    legend_handles = [
        Patch(facecolor=_rgba(f'{d}|{g}'), edgecolor='0.3',
              label=f'{_DIR_LABEL[d]}, {g}')
        for d in ('up', 'down') for g in genos]
    # right side, raised off the bottom: 'lower right' sat on the repressor
    # boxes and their n labels
    axes[-1].legend(handles=legend_handles, title='', fontsize=8,
                    loc='center right', framealpha=0.9)

    ptag = f'{_PADJUST_LABEL[p_adjust]}-adjusted' if use_adj else 'raw'
    if own_fig:
        plt.suptitle(
            f'Hill parameters: {genotype_wt} vs {genotype_mut}  '
            f'(colour = activator/repressor, alpha = genotype; '
            f'{_subset_note(subset)}; brackets = between-genotype, p {ptag})',
            fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    stats_df = pd.DataFrame(stats_rows)
    print("\nAny-vs-None / bulk comparison, split by direction "
          f"(Mann-Whitney U, Cliff's delta; p_adjust={p_adjust}):")
    print(stats_df.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    return fig, stats_df


# ------------------------------------------------------------------------------
# load_fitted_params_from_export – re-plot without refitting
# ------------------------------------------------------------------------------

class _ExportedParams:
    """Duck-type of DoseResponseParams built from an exported CSV row."""
    __slots__ = ('ec50', 'e_max', 'e_basal', 'hill_coef', 'r_squared',
                 'converged', 'fit_type')

    def __init__(self, row):
        self.ec50      = row['ec50']
        self.e_max     = row['e_max']
        self.e_basal   = row['e_basal']
        self.hill_coef = row['hill_coef']
        self.r_squared = row['r_squared']
        self.converged = True
        self.fit_type  = row.get('fit_type', 'hill')


def load_fitted_params_from_export(output_dir='dose_response_results',
                                   genotypes=('WT', 'G527R')):
    """Rebuild a fitted_params-shaped dict from analyzer.export_results() output.

    Lets every plot below be regenerated without paying for another fit.
    Only the fields the plotting code touches are populated -- standard errors,
    AIC/BIC and bootstrap CIs are not restored.
    """
    out = {}
    for g in genotypes:
        path = os.path.join(output_dir, f'{g}_dose_response_params.csv')
        if not os.path.exists(path):
            print(f"  skip {g}: {path} not found")
            continue
        df = pd.read_csv(path, index_col=0)
        out[g] = {idx: _ExportedParams(row) for idx, row in df.iterrows()}
        print(f"  {g}: {len(out[g])} elements loaded from {path}")
    return out


# ==============================================================================
# ADDITIONAL ANALYSES  (1-6)
# ==============================================================================

# ------------------------------------------------------------------------------
# (1) Fit-quality control panel
# ------------------------------------------------------------------------------

def plot_fit_quality(fitted_params,
                     genotype_wt='WT', genotype_mut='G527R',
                     r_squared_threshold=0.3,
                     subset=None,
                     save_path='fit_quality_by_genotype.png',
                     axes=None):
    """R-squared distribution per genotype, on the UNFILTERED fits.

    Read this before any parameter comparison.  If one genotype fits
    systematically worse, its surviving elements are a more selected subset, and
    a difference in EC50 or Hill partly reflects that selection rather than
    biology.  The pass-rate panel shows exactly how selective the R2 filter is
    in each genotype.

    axes : three matplotlib Axes (violin, ECDF, pass rate) to draw into, used by
    plot_hill_summary_figure.  When given, the suptitle, tight_layout, save and
    show are skipped.
    """
    sns.set_theme(style='whitegrid')
    genos   = [genotype_wt, genotype_mut]
    palette = {g: _GENO_COLORS.get(g, c)
               for g, c in zip(genos, ['#3F3F3F', '#B8860B'])}

    subset = _resolve_subset(subset)
    r2 = {g: np.array([p.r_squared for e, p in fitted_params[g].items()
                       if subset is None or e in subset])
          for g in genos}
    long = pd.concat([pd.DataFrame({'genotype': g, 'r_squared': v})
                      for g, v in r2.items()], ignore_index=True)

    own_fig = axes is None
    if own_fig:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    else:
        axes = list(np.ravel(axes))
        if len(axes) != 3:
            raise ValueError(f"axes has {len(axes)} entries; need 3")
        fig = axes[0].figure

    # -- violin --------------------------------------------------------------
    sns.violinplot(data=long, x='genotype', y='r_squared', order=genos,
                   hue='genotype', hue_order=genos, palette=palette,
                   legend=False, ax=axes[0], **_violin_kw())
    sns.stripplot(data=long, x='genotype', y='r_squared', order=genos,
                  color='0.2', size=2.0, alpha=0.3, jitter=0.18, ax=axes[0])
    axes[0].axhline(r_squared_threshold, ls='--', c='0.35', lw=1.2)
    axes[0].text(0.98, r_squared_threshold, f' filter = {r_squared_threshold}',
                 transform=axes[0].get_yaxis_transform(),
                 ha='right', va='bottom', fontsize=9, color='0.25')

    a, b = r2[genotype_wt], r2[genotype_mut]
    p_mw = _st.mannwhitneyu(a, b, alternative='two-sided').pvalue
    y_lo, y_hi = axes[0].get_ylim()
    axes[0].set_ylim(y_lo, y_hi + 0.18 * (y_hi - y_lo))
    y_lo, y_hi = axes[0].get_ylim()
    _draw_bracket(axes[0], 0, 1, y_hi - 0.14 * (y_hi - y_lo),
                  0.035 * (y_hi - y_lo),
                  f'{_pstars(p_mw)}   p = {p_mw:.2e}')
    axes[0].set_title('Fit quality (all fits)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel(r'$R^2$', fontsize=12)
    axes[0].set_xlabel('')
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels([f'{genos[0]}\nn={len(a)}', f'{genos[1]}\nn={len(b)}'])

    # -- ECDF ----------------------------------------------------------------
    for g in genos:
        v = np.sort(r2[g])
        axes[1].step(v, np.arange(1, len(v) + 1) / len(v), where='post',
                     lw=2, color=palette[g], label=f'{g} (n={len(v)})')
    axes[1].axvline(r_squared_threshold, ls='--', c='0.35', lw=1.2)
    ks = _st.ks_2samp(a, b)
    axes[1].set_title(f'ECDF   KS D={ks.statistic:.3f}, p={ks.pvalue:.2e}',
                      fontsize=12, fontweight='bold')
    axes[1].set_xlabel(r'$R^2$', fontsize=12)
    axes[1].set_ylabel('Cumulative fraction', fontsize=12)
    axes[1].legend(fontsize=10)

    # -- pass rate -----------------------------------------------------------
    rates = {g: float(np.mean(r2[g] >= r_squared_threshold)) for g in genos}
    bars  = axes[2].bar(genos, [100 * rates[g] for g in genos],
                        color=[palette[g] for g in genos], alpha=0.85,
                        edgecolor='0.3')
    for g, bar in zip(genos, bars):
        n_pass = int(np.sum(r2[g] >= r_squared_threshold))
        axes[2].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 1.2,
                     f'{100 * rates[g]:.1f}%\n{n_pass}/{len(r2[g])}',
                     ha='center', va='bottom', fontsize=10, fontweight='semibold')

    tbl = np.array([[int(np.sum(r2[g] >= r_squared_threshold)),
                     int(np.sum(r2[g] < r_squared_threshold))] for g in genos])
    p_fisher = _st.fisher_exact(tbl)[1]
    axes[2].set_ylim(0, max(100 * max(rates.values()) + 18, 20))
    axes[2].set_title(
        f'Pass rate at $R^2 \\geq$ {r_squared_threshold}\n'
        f"Fisher exact p = {p_fisher:.3g}",
        fontsize=12, fontweight='bold')
    axes[2].set_ylabel('% of fits passing', fontsize=12)

    if own_fig:
        plt.suptitle(f'Fit-quality control: {genotype_wt} vs {genotype_mut}  '
                     f'({_subset_note(subset)})',
                     fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    summary = pd.DataFrame({
        'genotype': genos,
        'n_fits': [len(r2[g]) for g in genos],
        'median_r2': [float(np.median(r2[g])) for g in genos],
        'pass_rate': [rates[g] for g in genos]})
    print("\nFit quality:")
    print(summary.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print(f"  Mann-Whitney p = {p_mw:.3g};  KS p = {ks.pvalue:.3g};  "
          f"pass-rate Fisher p = {p_fisher:.3g}")
    if p_fisher < 0.05:
        print("  WARNING: pass rates differ between genotypes. The R2 filter is\n"
              "  selecting differently in each, which confounds every downstream\n"
              "  parameter comparison made on filtered elements.")
    return fig, summary


# ------------------------------------------------------------------------------
# (2) Paired per-element scatter
# ------------------------------------------------------------------------------

def plot_paired_param_scatter(paramsUpDown_dict,
                              genotype_wt='WT', genotype_mut='G527R',
                              params=('hill_coef', 'ec50', 'e_delta'),
                              color_by='direction',
                              subset=None,
                              save_path='paired_param_scatter.png'):
    """Per-element WT vs mutant scatter with a y=x reference.

    Distinguishes a coherent shift (cloud displaced off the diagonal) from a
    few large movers dragging a median -- which the violins cannot show.
    Restricted to elements fit in both genotypes.
    """
    sns.set_theme(style='whitegrid')
    subset = _resolve_subset(subset)
    dw = _apply_subset(paramsUpDown_dict[genotype_wt], subset, genotype_wt)
    dm = _apply_subset(paramsUpDown_dict[genotype_mut], subset, genotype_mut)
    shared = dw.index.intersection(dm.index)
    print(f"Paired scatter ({_subset_note(subset)}): {len(shared)} elements "
          f"fit in both genotypes")
    if len(shared) < 6:
        print("  WARNING: fewer than 6 paired elements -- the Wilcoxon test "
              "cannot reach p < 0.05 at this n and is reported as n/a.")

    fig, axes = plt.subplots(1, len(params), figsize=(5.4 * len(params), 5.4))
    axes = np.atleast_1d(axes)
    rows = []

    for ax, param in zip(axes, params):
        meta = _COLLAPSED_META[param]
        x = dw.loc[shared, param].to_numpy(dtype=float)
        y = dm.loc[shared, param].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if meta['log']:
            ok &= (x > 0) & (y > 0)
            x, y = np.log10(np.where(ok, x, np.nan)), np.log10(np.where(ok, y, np.nan))
        x, y = x[ok], y[ok]
        keys = shared[ok]

        if color_by == 'direction':
            dirs = dw.loc[keys, 'direction'].to_numpy()
            for dval, col, lab in [('up', '#D6302A', 'activator'),
                                   ('down', '#2166AC', 'repressor')]:
                m = dirs == dval
                ax.scatter(x[m], y[m], s=18, alpha=0.6, color=col,
                           edgecolor='none', label=f'{lab} (n={int(m.sum())})')
            ax.legend(fontsize=9, loc='upper left')
        else:
            ax.scatter(x, y, s=18, alpha=0.6, color='#444444', edgecolor='none')

        lim = [np.nanmin([x.min(), y.min()]), np.nanmax([x.max(), y.max()])]
        pad = 0.05 * (lim[1] - lim[0] if lim[1] > lim[0] else 1.0)
        lim = [lim[0] - pad, lim[1] + pad]
        ax.plot(lim, lim, ls='--', c='0.35', lw=1.3, zorder=0)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')

        n_above = int(np.sum(y > x))
        n_below = int(np.sum(y < x))
        if len(x) >= 6 and np.any(x != y):
            p = _st.wilcoxon(x, y, alternative='two-sided').pvalue
        else:
            p = np.nan
        rho = _st.spearmanr(x, y).statistic if len(x) >= 3 else np.nan
        p_sign = _st.binomtest(n_above, n_above + n_below).pvalue \
            if (n_above + n_below) else np.nan

        lab = rf'$\log_{{10}}$({meta["label"]})' if meta['log'] else meta['label']
        ax.set_xlabel(f'{genotype_wt}   {lab}', fontsize=11)
        ax.set_ylabel(f'{genotype_mut}   {lab}', fontsize=11)
        ax.set_title(
            f"{meta['label']}\n"
            f"above y=x: {n_above}  below: {n_below}  (sign p={p_sign:.2g})\n"
            f"Wilcoxon p={p:.2e}   Spearman rho={rho:.2f}",
            fontsize=10, fontweight='bold')
        rows.append(dict(parameter=param, n=len(x), n_above=n_above,
                         n_below=n_below, sign_p=p_sign, wilcoxon_p=p,
                         spearman_rho=rho, log10_scale=meta['log']))

    plt.suptitle(f'Per-element paired comparison: {genotype_wt} vs '
                 f'{genotype_mut}  ({_subset_note(subset)})',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    stats_df = pd.DataFrame(rows)
    print("\nPaired per-element comparison:")
    print(stats_df.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    return fig, stats_df


# ------------------------------------------------------------------------------
# (3) ECDF overlays
# ------------------------------------------------------------------------------

def plot_param_ecdf(paramsUpDown_dict,
                    genotype_wt='WT', genotype_mut='G527R',
                    params=('hill_coef', 'ec50', 'e_delta'),
                    subset=None,
                    save_path='param_ecdf_by_genotype.png'):
    """Empirical CDF overlay per parameter, collapsed, with a KS test.

    Better than a violin for a difference confined to one tail: the KS statistic
    is the maximum vertical gap, and the plot shows where along the range it
    occurs.
    """
    sns.set_theme(style='whitegrid')
    genos   = [genotype_wt, genotype_mut]
    palette = {g: _GENO_COLORS.get(g, c)
               for g, c in zip(genos, ['#3F3F3F', '#B8860B'])}

    subset = _resolve_subset(subset)
    paramsUpDown_dict = {g: _apply_subset(paramsUpDown_dict[g], subset, g)
                         for g in genos}

    fig, axes = plt.subplots(1, len(params), figsize=(5.4 * len(params), 5.0))
    axes = np.atleast_1d(axes)
    rows = []

    for ax, param in zip(axes, params):
        meta = _COLLAPSED_META[param]
        vals = {}
        for g in genos:
            v = paramsUpDown_dict[g][param].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            if meta['log']:
                v = np.log10(v[v > 0])
            vals[g] = np.sort(v)
            ax.step(vals[g], np.arange(1, len(vals[g]) + 1) / len(vals[g]),
                    where='post', lw=2, color=palette[g],
                    label=f'{g} (n={len(vals[g])})')

        a, b = vals[genotype_wt], vals[genotype_mut]
        ks = _st.ks_2samp(a, b)

        # Mark where the maximum vertical gap occurs
        grid = np.union1d(a, b)
        ca = np.searchsorted(a, grid, side='right') / len(a)
        cb = np.searchsorted(b, grid, side='right') / len(b)
        i  = int(np.argmax(np.abs(ca - cb)))
        ax.vlines(grid[i], min(ca[i], cb[i]), max(ca[i], cb[i]),
                  color='0.25', lw=2.0, ls=':')

        lab = rf'$\log_{{10}}$({meta["label"]})' if meta['log'] else meta['label']
        ax.set_xlabel(lab, fontsize=11)
        ax.set_ylabel('Cumulative fraction', fontsize=11)
        ax.set_title(f"{meta['label']}\nKS D={ks.statistic:.3f}, "
                     f"p={ks.pvalue:.2e}  {_pstars(ks.pvalue)}",
                     fontsize=11, fontweight='bold')
        ax.legend(fontsize=9, loc='lower right')
        rows.append(dict(parameter=param, n_wt=len(a), n_mut=len(b),
                         ks_D=ks.statistic, ks_p=ks.pvalue,
                         max_gap_at=grid[i], log10_scale=meta['log']))

    plt.suptitle(f'Parameter ECDFs: {genotype_wt} vs {genotype_mut}  '
                 f'({_subset_note(subset)})',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    stats_df = pd.DataFrame(rows)
    print("\nECDF / KS comparison:")
    print(stats_df.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    return fig, stats_df


# ------------------------------------------------------------------------------
# (4) Activator / repressor proportion
# ------------------------------------------------------------------------------

def plot_direction_proportion(paramsUpDown_dict,
                              genotype_wt='WT', genotype_mut='G527R',
                              by_motif=True,
                              subset=None,
                              save_path='direction_proportion.png'):
    """Activator vs repressor composition per genotype, with Fisher's exact.

    A shift in the activator fraction is a different claim from a shift in EC50
    or Hill: it says the mutant changes which elements respond at all, not how
    they respond.

    by_motif is honoured regardless of `subset`, but the right-hand panel means
    something different on the unperturbed subset: there is one element per
    locus, so motif_count is that locus's NATIVE motif content rather than a
    perturbation dosage.  "Do motif-rich loci tend to activate?" instead of
    "does knocking motifs out flip direction?".  Strata are small there -- read
    the per-point n= labels.
    """
    sns.set_theme(style='whitegrid')
    genos = [genotype_wt, genotype_mut]
    COLOR_ACT, COLOR_REP = '#D6302A', '#2166AC'

    subset = _resolve_subset(subset)
    paramsUpDown_dict = {g: _apply_subset(paramsUpDown_dict[g], subset, g)
                         for g in genos}

    counts = {g: paramsUpDown_dict[g]['direction'].value_counts()
              for g in genos}
    n_up   = np.array([int(counts[g].get('up', 0))   for g in genos])
    n_down = np.array([int(counts[g].get('down', 0)) for g in genos])
    tot    = n_up + n_down
    pct_up = 100 * n_up / np.where(tot == 0, 1, tot)

    ncols = 2 if by_motif else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 5.4), squeeze=False)
    ax = axes[0][0]

    ax.bar(genos, pct_up, color=COLOR_ACT, alpha=0.85,
           edgecolor='0.3', label='Activator')
    ax.bar(genos, 100 - pct_up, bottom=pct_up, color=COLOR_REP, alpha=0.85,
           edgecolor='0.3', label='Repressor')
    for i, g in enumerate(genos):
        ax.text(i, pct_up[i] / 2, f'{n_up[i]}\n({pct_up[i]:.1f}%)',
                ha='center', va='center', fontsize=11, color='white',
                fontweight='bold')
        ax.text(i, pct_up[i] + (100 - pct_up[i]) / 2,
                f'{n_down[i]}\n({100 - pct_up[i]:.1f}%)',
                ha='center', va='center', fontsize=11, color='white',
                fontweight='bold')

    table = np.array([[n_up[0], n_down[0]], [n_up[1], n_down[1]]])
    odds, p_fisher = _st.fisher_exact(table)
    ax.set_ylim(0, 112)
    ax.set_ylabel('% of fitted elements', fontsize=12)
    ax.set_title(f'Direction composition\nFisher exact p = {p_fisher:.3g} '
                 f'{_pstars(p_fisher)}   OR = {odds:.2f}',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')

    # -- optional: activator fraction vs motif count -------------------------
    if by_motif:
        ax2 = axes[0][1]
        for g, col in zip(genos, [_GENO_COLORS.get(g) for g in genos]):
            d = paramsUpDown_dict[g]
            frac = d.groupby('motif_count')['direction'].apply(
                lambda s: (s == 'up').mean() * 100)
            nobs = d.groupby('motif_count').size()
            ax2.plot(frac.index, frac.values, 'o-', color=col, lw=2,
                     label=g, markersize=7)
            for mc, fv in frac.items():
                ax2.annotate(f'n={nobs[mc]}', (mc, fv), textcoords='offset points',
                             xytext=(0, 8), ha='center', fontsize=8, color=col)
        # On the unperturbed subset motif_count is the locus's NATIVE motif
        # content, not a perturbation dosage -- a different question, so it is
        # labelled differently.
        native_axis = subset is not None
        ax2.set_xlabel('Native motifs at locus' if native_axis
                       else 'Number of intact motifs', fontsize=12)
        ax2.set_ylabel('% activators', fontsize=12)
        ax2.set_ylim(-5, 112)
        ax2.set_title('Activator fraction by native motif content'
                      if native_axis else
                      'Activator fraction by motif count',
                      fontsize=12, fontweight='bold')
        ax2.legend(fontsize=10)

        thin = {g: int((paramsUpDown_dict[g].groupby('motif_count').size()
                        < 3).sum()) for g in genos}
        if any(thin.values()):
            print(f"  note: motif-count strata with n < 3 -- "
                  + ', '.join(f'{g}: {v}' for g, v in thin.items())
                  + ". Read the per-point n= labels before the trend.")

    plt.suptitle(f'Direction composition: {genotype_wt} vs {genotype_mut}  '
                 f'({_subset_note(subset)})',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    summary = pd.DataFrame({'genotype': genos, 'n_activator': n_up,
                            'n_repressor': n_down, 'pct_activator': pct_up})
    print("\nDirection composition:")
    print(summary.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print(f"  Fisher exact p = {p_fisher:.3g}, odds ratio = {odds:.3f}")
    return fig, summary


# ------------------------------------------------------------------------------
# (5) Classification breakdown
# ------------------------------------------------------------------------------

def plot_classification_breakdown(comparative_results,
                                  genotype_wt='WT', genotype_mut='G527R',
                                  split_by_direction=True,
                                  subset=None,
                                  save_path='classification_breakdown.png'):
    """Bar chart of compare_genotypes() classifications.

    main() prints these counts but never plots them.  Splitting by WT direction
    shows whether the mutant's effect falls on activators or repressors.
    """
    sns.set_theme(style='whitegrid')
    order  = ['no_change', 'affinity_shift', 'activity_shift', 'combined']
    colors = {'no_change': '#B8B8B8', 'affinity_shift': '#1B9E77',
              'activity_shift': '#E6AB02', 'combined': '#6A3D9A'}   # not directions: no red / blue

    subset = _resolve_subset(subset)
    results = [r for r in comparative_results
               if subset is None or getattr(r, 'element_id', None) in subset]
    if subset is not None:
        print(f"Classification ({_subset_note(subset)}): "
              f"{len(results)} of {len(comparative_results)} compared elements")

    df = pd.DataFrame([
        dict(classification=r.classification,
             direction='activator' if r.wt_is_activator else 'repressor')
        for r in results])
    if df.empty:
        print("No comparative results to plot.")
        return None, df

    ncols = 2 if split_by_direction else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.0 * ncols, 5.4), squeeze=False)

    counts = df['classification'].value_counts().reindex(order, fill_value=0)
    ax = axes[0][0]
    bars = ax.bar(order, counts.values,
                  color=[colors[c] for c in order], alpha=0.9, edgecolor='0.3')
    for bar, c in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{c}\n({100 * c / counts.sum():.1f}%)',
                ha='center', va='bottom', fontsize=10, fontweight='semibold')
    ax.set_ylim(0, counts.max() * 1.22 if counts.max() else 1)
    ax.set_ylabel('Elements', fontsize=12)
    ax.set_title(f'Classification (n = {int(counts.sum())})',
                 fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', rotation=20)

    if split_by_direction:
        ax2 = axes[0][1]
        ct = (df.pivot_table(index='classification', columns='direction',
                             aggfunc='size', fill_value=0)
                .reindex(order, fill_value=0))
        ct_pct = 100 * ct.div(ct.sum(axis=0), axis=1)
        ct_pct.plot(kind='bar', ax=ax2, width=0.78,
                    color={'activator': '#D6302A', 'repressor': '#2166AC'},
                    edgecolor='0.3', alpha=0.9)
        ax2.set_ylabel('% within direction', fontsize=12)
        ax2.set_xlabel('')
        ax2.set_title('Classification by WT direction',
                      fontsize=12, fontweight='bold')
        ax2.tick_params(axis='x', rotation=20)
        ax2.legend(title='WT direction', fontsize=10)

        # Chi-square: does classification depend on direction?
        if (ct.values.sum() > 0) and (ct.shape[1] == 2):
            keep = ct[(ct.T != 0).any()]
            if keep.shape[0] >= 2:
                chi2, p_chi, _, _ = _st.chi2_contingency(keep.values)
                ax2.set_title('Classification by WT direction\n'
                              f'chi2 p = {p_chi:.3g} {_pstars(p_chi)}',
                              fontsize=12, fontweight='bold')

    plt.suptitle(f'Genotype-difference classification: {genotype_wt} vs '
                 f'{genotype_mut}  ({_subset_note(subset)})',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    print("\nClassification breakdown:")
    print(counts.to_string())
    return fig, df


# ------------------------------------------------------------------------------
# (6) Family-size diagnostic  (the rollup itself is plot_params_by_genotype
#     with rollup='family')
# ------------------------------------------------------------------------------

def plot_family_sizes(paramsUpDown_dict,
                      genotype_wt='WT', genotype_mut='G527R',
                      subset=None,
                      save_path='family_sizes.png'):
    """How many fitted elements each locus contributes.

    Motivates rollup='family': at element level a locus contributing 30 variants
    carries 10x the weight of one contributing 3, so the element-level test is
    implicitly family-size weighted.
    """
    sns.set_theme(style='whitegrid')
    genos   = [genotype_wt, genotype_mut]
    palette = {g: _GENO_COLORS.get(g, c)
               for g, c in zip(genos, ['#3F3F3F', '#B8860B'])}

    subset = _resolve_subset(subset)
    if subset is not None:
        print("  note: subset='unperturbed' leaves one element per family, so "
              "every family size is 1 by construction.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    rows = []
    for g in genos:
        sizes = _apply_subset(paramsUpDown_dict[g], subset, g).groupby('family').size()
        axes[0].hist(sizes.values, bins=np.arange(0.5, sizes.max() + 1.5, 1),
                     alpha=0.55, color=palette[g], label=f'{g} ({len(sizes)} families)',
                     edgecolor='0.3')
        v = np.sort(sizes.values)
        axes[1].step(v, np.cumsum(v) / v.sum(), where='post', lw=2,
                     color=palette[g], label=g)
        rows.append(dict(genotype=g, n_families=len(sizes),
                         n_elements=int(sizes.sum()),
                         median_size=float(np.median(sizes)),
                         max_size=int(sizes.max())))

    axes[0].set_xlabel('Fitted elements per family (locus)', fontsize=12)
    axes[0].set_ylabel('Families', fontsize=12)
    axes[0].set_title('Family size distribution', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=10)

    axes[1].set_xlabel('Family size', fontsize=12)
    axes[1].set_ylabel('Cumulative fraction of all elements', fontsize=12)
    axes[1].set_title('Share of elements contributed by family size',
                      fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=10)

    plt.suptitle('Family-size imbalance (motivates rollup="family")',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    summary = pd.DataFrame(rows)
    print("\nFamily sizes:")
    print(summary.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    return fig, summary


#%%
# ==============================================================================
# USAGE CELLS – run after main() has populated fitted_params
# ==============================================================================

# Build paramsUpDown for every genotype that was fitted.
# Adjust the list below to match the genotypes passed to fit_all_elements().
_genos_for_comparison = [g for g in ['WT', 'G527R'] if g in fitted_params]

# if all expression data is being used, load open chromatin and bound, no motif
# to exclude
openChrom = pd.read_csv('openChrom_v3.txt', header=None)
openChromList = [x[1:] for x in openChrom[0]]
bnm = pd.read_csv('unperturbed_noMotif.txt', header=None)
bnmList = [x[1:] for x in bnm[0]]
exclusionList = openChromList + bnmList

paramsUpDown_by_geno = {
    geno: _build_paramsUpDown(fitted_params[geno], excluded_prefixes=exclusionList)
    for geno in _genos_for_comparison
}

# Quick summary
for geno, df in paramsUpDown_by_geno.items():
    n_up   = (df['direction'] == 'up').sum()
    n_down = (df['direction'] == 'down').sum()
    print(f"{geno}: {n_up} activators, {n_down} repressors  "
          f"(R\u00b2 \u2265 0.3, synthetic outliers excluded)")

#%%
# Collapsed genotype comparison: Hill coefficient, EC50, E_delta.
# All fitted elements pooled - no motif-count or activator/repressor split.
fig_collapsed, collapsed_stats = plot_params_by_genotype(
    paramsUpDown_by_geno,
    genotype_wt='WT', genotype_mut='G527R',
    kind='violin', paired=False#, subset='unperturbed'
    #save_path='hill_params_by_genotype.png'
)

#%%
# Same comparison restricted to elements fit in BOTH genotypes (Wilcoxon
# signed-rank on per-element pairs) - removes element identity as a confounder.
fig_paired, paired_stats = plot_params_by_genotype(
    paramsUpDown_by_geno,
    genotype_wt='WT', genotype_mut='G527R',
    kind='violin', paired=True, #subset='unperturbed'
    #save_path='hill_params_by_genotype_paired.png'
)

#%%
# ==============================================================================
# ADDITIONAL ANALYSES 1-6
# ==============================================================================

# (1) Fit quality - run this FIRST. On the UNFILTERED fits, so it reports how
#     selective the R2 >= 0.3 filter is in each genotype.
fig_qc, qc_summary = plot_fit_quality(
    fitted_params, genotype_wt='WT', genotype_mut='G527R',
    r_squared_threshold=0.3)#, subset='unperturbed')

# How many fits are pinned to an optimiser bound rather than estimated.
bound_pileup = report_bound_pileup(fitted_params, r_squared_threshold=0.3)

#%%
# (2) Per-element paired scatter vs y=x - coherent shift or a few large movers?
fig_scatter, scatter_stats = plot_paired_param_scatter(
    paramsUpDown_by_geno, genotype_wt='WT', genotype_mut='G527R')

#%%
# (3) ECDF overlays + KS - catches differences confined to one tail.
fig_ecdf, ecdf_stats = plot_param_ecdf(
    paramsUpDown_by_geno, genotype_wt='WT', genotype_mut='G527R')

#%%
# (4) Activator / repressor composition + Fisher's exact.
fig_dir, dir_summary = plot_direction_proportion(
    paramsUpDown_by_geno, genotype_wt='WT', genotype_mut='G527R', subset='unperturbed')

#%%
# (5) Classification breakdown from compare_genotypes().
fig_cls, cls_df = plot_classification_breakdown(
    comparative_results, genotype_wt='WT', genotype_mut='G527R')

#%%
# (6) Family-level rollup: collapse each locus to its median first, so large
#     families do not dominate. Compare against the element-level figure above.
fig_famsize, famsize_summary = plot_family_sizes(
    paramsUpDown_by_geno, genotype_wt='WT', genotype_mut='G527R')

fig_family, family_stats = plot_params_by_genotype(
    paramsUpDown_by_geno,
    genotype_wt='WT', genotype_mut='G527R',
    rollup='family', 
    #save_path='hill_params_by_family.png'
    )

#%%
# Simplified boxplots: bulk + (Any 1-4 vs None 0), activators+repressors pooled.
# Within-genotype (None vs Any) and between-genotype (per group) tests, Holm-adj.
fig_anyNone, anyNone_stats = plot_params_anyVsNone_by_genotype(
    paramsUpDown_by_geno,
    # genotype_wt='WT', genotype_mut='G527R')
    genotype_wt='WT', genotype_mut='G527R', subset='unperturbed',)
    # save_path='hill_params_anyVsNone_by_genotype_unperturbed.png')
    # save_path='hill_params_anyVsNone_by_genotype.png')
#%%
# Same, but no motif split: all activators vs all repressors per genotype
# (every fitted element, motifs 0-7, in a single category per panel).
fig_dirGeno, dirGeno_stats = plot_params_anyVsNone_by_genotype(
    paramsUpDown_by_geno,
    genotype_wt='WT', genotype_mut='G527R',
    collapse_motifs=True,
    # save_path='hill_params_direction_by_genotype.png'
    )
#%%
# ==============================================================================
# COMPOSITE HILL-FITTING FIGURE  (panels A-M, see panels.txt)
# ==============================================================================
#
#   A-C  plot_fit_quality                     R2 violin | R2 ECDF | pass rate
#   D-F  plot_params_by_genotype              Hill n | EC50 | E_delta  (WT vs mut)
#   G-I  plot_params_anyVsNone_by_genotype    same 3 params, split by direction
#   J-K  plotUpVsDownParams_multi             log10 Hill by motif count (WT | mut)
#   L-M  plotUpVsDownParams_multi             log10 EC50 by motif count (WT | mut)
#
# Each source function draws into axes handed to it via `axes=`, so the panels
# are byte-for-byte the same plots as the standalone figures -- only the
# per-figure suptitles are dropped.  J-M each get a full half-row because the
# motif-count axis carries up to 16 dodged boxes per panel.

def _panel_label(ax, letter, fontsize=20):
    """Bold panel letter just outside the top-left corner of `ax`."""
    ax.annotate(letter, xy=(0, 1), xycoords='axes fraction',
                xytext=(-42, 14), textcoords='offset points',
                ha='left', va='bottom', fontsize=fontsize,
                fontweight='bold', annotation_clip=False)


def plot_hill_summary_figure(fitted_params,
                             paramsUpDown_dict,
                             genotype_wt='WT',
                             genotype_mut='G527R',
                             r_squared_threshold=0.3,
                             violin_kind='violin',
                             motif_kind='box',
                             subset=None,
                             figsize=(20, 32),
                             height_ratios=(1.0, 1.1, 1.1, 1.3, 1.3),
                             label_fontsize=20,
                             save_path='hill_fitting_summary_figure.png'):
    """One figure combining every Hill-fitting panel listed in panels.txt.

    Parameters
    ----------
    fitted_params : dict {genotype: {element_id: DoseResponseParams}}
        UNFILTERED fits -- feeds panels A-C.  load_fitted_params_from_export()
        output works here.
    paramsUpDown_dict : dict {genotype: DataFrame}
        _build_paramsUpDown() output (R2-filtered, controls excluded) -- feeds
        panels D-M.
    r_squared_threshold : float
        Only drawn in A-C as the filter line.  It must match the threshold used
        to build paramsUpDown_dict, otherwise A-C describe a different filter
        from the one D-M were built with.
    violin_kind : passed as kind= to plot_params_by_genotype (D-F).
    motif_kind  : passed as kind= to plotUpVsDownParams_multi (J-M).
    subset : None | 'unperturbed' | collection of element IDs
        Applied to every panel.
    figsize, height_ratios
        Overall size and the relative height of the five rows
        (A-C, D-F, G-I, J-K, L-M).
    save_path : str or None
        Saved at 300 dpi.  A .pdf path gives a vector figure.

    Returns
    -------
    (fig, stats) where stats is a dict of the DataFrames each source function
    returns: 'fit_quality', 'by_genotype', 'direction_by_genotype'.
    """
    genos = [genotype_wt, genotype_mut]
    missing = [g for g in genos if g not in paramsUpDown_dict]
    if missing:
        raise KeyError(f"paramsUpDown_dict lacks genotype(s) {missing}")
    # plotUpVsDownParams_multi draws one panel per dict entry, in dict order;
    # pin it to exactly (WT, mutant) so J/L are WT and K/M are the mutant.
    pud = {g: paramsUpDown_dict[g] for g in genos}

    sns.set_theme(style='whitegrid')
    fig = plt.figure(figsize=figsize, layout='constrained')
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.35, hspace=0.04, wspace=0.04)
    outer = fig.add_gridspec(5, 1, height_ratios=list(height_ratios))

    row_abc = outer[0].subgridspec(1, 3)
    row_def = outer[1].subgridspec(1, 3)
    row_ghi = outer[2].subgridspec(1, 3)
    row_jk  = outer[3].subgridspec(1, 2)
    row_lm  = outer[4].subgridspec(1, 2)

    ax_abc = [fig.add_subplot(row_abc[0, i]) for i in range(3)]
    ax_def = [fig.add_subplot(row_def[0, i]) for i in range(3)]
    ax_ghi = [fig.add_subplot(row_ghi[0, i]) for i in range(3)]
    ax_jk  = [fig.add_subplot(row_jk[0, i])  for i in range(2)]
    ax_lm  = [fig.add_subplot(row_lm[0, i])  for i in range(2)]

    stats = {}

    # A-C
    _, stats['fit_quality'] = plot_fit_quality(
        fitted_params, genotype_wt=genotype_wt, genotype_mut=genotype_mut,
        r_squared_threshold=r_squared_threshold, subset=subset,
        save_path=None, axes=ax_abc)

    # D-F
    _, stats['by_genotype'] = plot_params_by_genotype(
        pud, genotype_wt=genotype_wt, genotype_mut=genotype_mut,
        kind=violin_kind, paired=False, subset=subset,
        save_path=None, axes=ax_def)

    # G-I
    _, stats['direction_by_genotype'] = plot_params_anyVsNone_by_genotype(
        pud, genotype_wt=genotype_wt, genotype_mut=genotype_mut,
        collapse_motifs=True, subset=subset, direction_tests=True,
        save_path=None, axes=ax_ghi)

    # J-K, L-M
    plotUpVsDownParams_multi('log10_hill_coef', pud, kind=motif_kind,
                             subset=subset, axes=ax_jk)
    plotUpVsDownParams_multi('log10_ec50', pud, kind=motif_kind,
                             subset=subset, axes=ax_lm)

    all_axes = ax_abc + ax_def + ax_ghi + ax_jk + ax_lm
    for letter, ax in zip('ABCDEFGHIJKLM', all_axes):
        _panel_label(ax, letter, fontsize=label_fontsize)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  saved {save_path}")
    plt.show()
    return fig, stats


#%%
# Build the composite figure.  Re-uses the fits already in memory; if this cell
# is run in a fresh session it reloads them from dose_response_results_noRFP/ (fits made without the RFP condition) instead
# of refitting (only the fields the plots use are restored).
if 'fitted_params' not in globals():
    fitted_params = load_fitted_params_from_export('dose_response_results_noRFP')
if 'paramsUpDown_by_geno' not in globals():
    paramsUpDown_by_geno = {
        geno: _build_paramsUpDown(fitted_params[geno], r_squared_threshold=0.3,
                                  excluded_prefixes=exclusionList)
        for geno in ('WT', 'G527R')}

fig_summary, summary_stats = plot_hill_summary_figure(
    fitted_params, paramsUpDown_by_geno,
    genotype_wt='WT', genotype_mut='G527R',
    r_squared_threshold=0.3,
    save_path='hill_fitting_summary_figure.png',
)
fig_summary.savefig('hill_fitting_summary_figure.pdf', bbox_inches='tight')
#%%
# ==============================================================================
# UNPERTURBED-ONLY VARIANTS
# ==============================================================================
# Every function above takes subset='unperturbed', which keeps only the native
# (all-motifs-intact) member of each family - one element per locus, so this is
# already family-collapsed and rollup= has no further effect.
#
# CHECK THE PRINTED n FIRST. On the current fit, R2 >= 0.3 leaves 14 WT and 11
# G527R native elements, and only 2 native elements pass in BOTH genotypes - so
# paired=True is not usable on this subset without lowering the R2 threshold in
# _build_paramsUpDown().

UNPERTURBED = unperturbed_element_ids()

fig_qc_u, qc_u = plot_fit_quality(
    fitted_params, subset=UNPERTURBED, r_squared_threshold=0.3,
    save_path='fit_quality_unperturbed.png')

fig_unp, unp_stats = plot_params_by_genotype(
    paramsUpDown_by_geno, subset=UNPERTURBED,
    save_path='hill_params_unperturbed.png')

fig_ecdf_u, ecdf_u = plot_param_ecdf(
    paramsUpDown_by_geno, subset=UNPERTURBED,
    save_path='param_ecdf_unperturbed.png')

fig_dir_u, dir_u = plot_direction_proportion(
    paramsUpDown_by_geno, subset=UNPERTURBED,
    save_path='direction_proportion_unperturbed.png')

fig_cls_u, cls_u = plot_classification_breakdown(
    comparative_results, subset=UNPERTURBED,
    save_path='classification_breakdown_unperturbed.png')

fig_scatter_u, scatter_u = plot_paired_param_scatter(
    paramsUpDown_by_geno, subset=UNPERTURBED,
    save_path='paired_param_scatter_unperturbed.png')

#%%
# Hill coefficient by motif count x direction x genotype
# plotUpVsDownParams_multi('hill_coef', paramsUpDown_by_geno, kind='box')
# plotUpVsDownParams_multi('log10_hill_coef', paramsUpDown_by_geno)
plotUpVsDownParams_multi('log10_hill_coef', paramsUpDown_by_geno, kind='box')

#%%
# EC50 by motif count x direction x genotype
# plotUpVsDownParams_multi('ec50', paramsUpDown_by_geno)
# plotUpVsDownParams_multi('ec50', paramsUpDown_by_geno, kind='box')
plotUpVsDownParams_multi('log10_ec50', paramsUpDown_by_geno, kind='box')

#%%
# |delta-E| by motif count x direction x genotype
# (elements with |delta-E| < 0.5 are dropped as degenerate inside the function)
# plotUpVsDownParams_multi('e_delta', paramsUpDown_by_geno, showfliers=False)
plotUpVsDownParams_multi('e_delta', paramsUpDown_by_geno, kind='box', showfliers=False)

#%%
# EC50 CDF: activators vs repressors, both genotypes
plot_ec50_cdf_multi(paramsUpDown_by_geno)

#%%
# Single-genotype variants (mirrors the original v5 calls)
# Uncomment as needed:
# plotUpVsDownParams_multi('log10_hill_coef', {'WT': paramsUpDown_by_geno['WT']})
# plotUpVsDownParams_multi('log10_ec50',      {'WT': paramsUpDown_by_geno['WT']})
# plot_ec50_cdf_multi({'WT': paramsUpDown_by_geno['WT']})

#%% SINGLE GENOTYPE ACTIVATOR VS. REPRESSOR FOR HILL PARAMS
if '_st' not in globals():
    from scipy import stats as _st

if '_DIR_COLORS' not in globals():
    _DIR_COLORS = {'up': '#D6302A', 'down': '#2166AC'}   # activator red, repressor blue
if '_DIR_LABEL' not in globals():
    _DIR_LABEL = {'up': 'Activator', 'down': 'Repressor'}

if '_COLLAPSED_META' not in globals():
    _COLLAPSED_META = {
        'hill_coef': dict(label='Hill coefficient (n)',              log=True),
        'ec50':      dict(label=r'EC$_{50}$',                        log=True),
        'e_delta':   dict(label=r'Response magnitude (E$_\Delta$)',  log=False),
    }

if '_pstars' not in globals():
    def _pstars(p):
        if not np.isfinite(p):
            return 'n/a'
        if p < 1e-3:
            return '***'
        if p < 1e-2:
            return '**'
        if p < 0.05:
            return '*'
        return 'ns'

if '_cliffs_delta' not in globals():
    def _cliffs_delta(a, b):
        """Cliff's delta from the Mann-Whitney U statistic (a vs b)."""
        n1, n2 = len(a), len(b)
        if n1 == 0 or n2 == 0:
            return np.nan
        u = _st.mannwhitneyu(a, b, alternative='two-sided').statistic
        return 2.0 * u / (n1 * n2) - 1.0

if '_mwu_test' not in globals():
    def _mwu_test(a, b):
        """Two-sided Mann-Whitney U p-value and Cliff's delta; NaN if a group < 3."""
        a = np.asarray(a, float); a = a[np.isfinite(a)]
        b = np.asarray(b, float); b = b[np.isfinite(b)]
        if len(a) < 3 or len(b) < 3:
            return np.nan, np.nan
        p = _st.mannwhitneyu(a, b, alternative='two-sided').pvalue
        return p, _cliffs_delta(a, b)

if '_median_raw' not in globals():
    def _median_raw(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else np.nan

if '_holm' not in globals():
    def _holm(pvals):
        """Holm-Bonferroni step-down adjustment over the finite entries of pvals."""
        p = np.asarray(pvals, float)
        out = np.full(p.shape, np.nan)
        idx = np.where(np.isfinite(p))[0]
        if idx.size == 0:
            return out
        order = idx[np.argsort(p[idx])]
        m = idx.size
        running = 0.0
        for rank, oi in enumerate(order):
            running = max(running, (m - rank) * p[oi])
            out[oi] = min(running, 1.0)
        return out

if '_benjamini_hochberg' not in globals():
    def _benjamini_hochberg(pvals):
        """Benjamini-Hochberg FDR adjustment over the finite entries of pvals.

        Returns BH-adjusted p-values (q-values) controlling the expected
        PROPORTION of false positives among the rejected tests -- more powerful
        than Holm's family-wise control, and the appropriate choice for an
        exploratory screen.  Non-finite inputs pass through as NaN and are
        excluded from the test count m.
        """
        p = np.asarray(pvals, float)
        out = np.full(p.shape, np.nan)
        idx = np.where(np.isfinite(p))[0]
        m = idx.size
        if m == 0:
            return out
        order  = idx[np.argsort(p[idx])]                 # positions, ascending p
        ranked = p[order]
        adj    = ranked * m / np.arange(1, m + 1)         # p * m / rank
        adj    = np.minimum.accumulate(adj[::-1])[::-1]   # enforce monotonicity
        out[order] = np.clip(adj, 0.0, 1.0)
        return out

if '_PADJUST' not in globals():
    # dispatch p_adjust -> adjuster (or raw when unrecognised / None)
    _PADJUST = {'bh': _benjamini_hochberg, 'fdr_bh': _benjamini_hochberg,
                'fdr': _benjamini_hochberg, 'holm': _holm}
    _PADJUST_LABEL = {'bh': 'BH-FDR', 'fdr_bh': 'BH-FDR', 'fdr': 'BH-FDR',
                      'holm': 'Holm'}

if '_draw_bracket' not in globals():
    def _draw_bracket(ax, x1, x2, y, h, text, fontsize=11):
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y],
                lw=1.3, c='0.25', clip_on=False)
        ax.text((x1 + x2) / 2, y + h, text,
                ha='center', va='bottom', fontsize=fontsize,
                color='0.15', clip_on=False)

if '_resolve_subset' not in globals():
    # 'unperturbed' = the family member whose intact-motif set is the FULL native
    # set for its locus.  Derived from the full library table, NOT from
    # unperturbed.txt / openChrom_v2.txt, which list a disjoint set of loci.
    NATIVE_REFERENCE_CSV = 'WT_Lib2_v9_newBC.csv'
    _NATIVE_CACHE = {}

    def _motif_positions(element_id):
        """Set of intact-motif positions encoded in an element ID."""
        parts = element_id.split(';')
        if len(parts) < 2 or parts[1] == '0':
            return frozenset()
        return frozenset(parts[1].strip('()').split('_'))

    def unperturbed_element_ids(reference_csv=None):
        """Element IDs whose motifs are all intact (native / unperturbed)."""
        reference_csv = reference_csv or NATIVE_REFERENCE_CSV
        if reference_csv in _NATIVE_CACHE:
            return _NATIVE_CACHE[reference_csv]
        idx = pd.read_csv(reference_csv, index_col=0).index.astype(str)
        native_set = {}
        for e in idx:
            native_set.setdefault(e.split(';')[0], set()).update(_motif_positions(e))
        ids = {e for e in idx
               if _motif_positions(e) and _motif_positions(e) == native_set[e.split(';')[0]]}
        _NATIVE_CACHE[reference_csv] = ids
        print(f"  native/unperturbed elements in {reference_csv}: {len(ids)}")
        return ids

    def _resolve_subset(subset):
        """Normalise the `subset` argument to a set of element IDs, or None."""
        if subset is None:
            return None
        if isinstance(subset, str):
            if subset in ('unperturbed', 'native'):
                return unperturbed_element_ids()
            raise ValueError(f"unknown subset {subset!r}; use 'unperturbed', "
                             "None, or an explicit collection of element IDs")
        return set(subset)

    def _apply_subset(df, subset, label=''):
        """Restrict a per-element DataFrame to `subset` (already resolved)."""
        if subset is None:
            return df
        keep = df.index.isin(subset)
        if keep.sum() == 0:
            print(f"  WARNING: subset removed every element"
                  f"{' for ' + label if label else ''}")
        return df[keep]

    def _subset_note(subset):
        return 'unperturbed only' if subset is not None else 'all elements'


def plot_params_anyVsNone_single(
        paramsUpDown,
        genotype='WT',
        params=('hill_coef', 'ec50', 'e_delta'),
        any_motifs=None,
        include_bulk=False,
        subset=None,
        e_delta_min=None,
        p_adjust='bh',
        save_path='hill_params_anyVsNone_single.png',
        collapse_motifs=False,
        axes=None):
    """Simplified any/none boxplots for ONE genotype, split by direction.

    Encoding (one genotype, so no alpha dimension):
        fill COLOUR -> direction  (activator = red, repressor = blue)

    x-axis motif groups (each drawn only if it has data):

        'None (0)'      0 intact motifs (perturbation ';0' elements)
        'Any (motifs)'  every motif-bearing element (default, any_motifs=None);
                        capped to 'Any (1-4)' etc. if any_motifs is given.
        'All (bulk)'    every fitted element, motifs 0-7   [only if include_bulk=True]

    _build_paramsUpDown skips bare-locus IDs, so the native bound-no-motif and
    open-chromatin controls (no ';' suffix) are already out; 'None (0)' therefore
    holds only perturbation-derived ';0' elements -- the motif-matched contrast
    to 'Any'.

    Tests (Mann-Whitney U, Cliff's delta; rank-based, so the log10 axis on
    hill_coef / EC50 leaves the p-values unchanged):
      * within direction : None (0) vs Any, per direction -- DRAWN as a bracket
        spanning the two groups at that direction's dodge offset.
      * within group     : activator vs repressor -- reported in the returned
        table only, to keep the panel legible.  It is drawn instead when only one
        motif group survives (e.g. subset='unperturbed'), where it is the only
        comparison left.
    p-values are Benjamini-Hochberg FDR-adjusted across the figure by default
    (p_adjust='bh'); pass p_adjust='holm' for Holm FWER, or None for raw p.  The
    adjustment family is every test in the figure.  n per box is printed under
    the boxes and in the table.

    Parameters
    ----------
    paramsUpDown : pd.DataFrame or dict
        A single genotype's frame from _build_paramsUpDown(), or the
        paramsUpDown_by_geno dict -- in which case `genotype` selects the entry.
    genotype : str
        Label used in the title, and the key used if a dict is passed.
    collapse_motifs : bool
        Drop the motif split: a single 'All elements' category (every fitted
        element, motifs 0-7) with activator and repressor boxes, and the
        activator-vs-repressor bracket drawn.  Overrides any_motifs /
        include_bulk.  The single-genotype analogue of the collapse_motifs
        option in plot_params_anyVsNone_by_genotype.
    axes : one matplotlib Axes per parameter to draw into (used by
        plot_hill_summary_figure_wide).  When given, the suptitle,
        tight_layout, save and show are skipped and the legend goes inside the
        last panel instead of beside it.

    Returns (fig, stats_df).
    """
    from matplotlib.patches import Patch
    sns.set_theme(style='whitegrid')

    if isinstance(paramsUpDown, dict):
        if genotype not in paramsUpDown:
            raise KeyError(f"{genotype!r} not in paramsUpDown; "
                           f"available: {list(paramsUpDown)}")
        paramsUpDown = paramsUpDown[genotype]

    # 'Any' = every motif-bearing element by default (any_motifs=None -> count>=1),
    # or a capped set if any_motifs is given, e.g. (1,2,3,4).
    if any_motifs is None:
        ANY = 'Any (motifs)'
        _any_mask = lambda mc: mc >= 1
    else:
        any_motifs = tuple(sorted(set(int(m) for m in any_motifs)))
        ANY = f'Any ({min(any_motifs)}-{max(any_motifs)})'
        _any_mask = lambda mc: mc.isin(any_motifs)
    NONE = 'None (0)'
    ALL  = 'All elements' if collapse_motifs else 'All (bulk)'
    if collapse_motifs:
        include_bulk = True
        group_order  = [ALL]
    else:
        group_order = ([ALL] if include_bulk else []) + [NONE, ANY]

    hue_order   = ['up', 'down']
    hue_off     = {'up': -0.2, 'down': 0.2}      # seaborn 2-hue dodge offsets
    hue_palette = {d: _DIR_COLORS[d] for d in hue_order}

    # ── Long frame: one row per (element, motif-group) ───────────────────────
    subset = _resolve_subset(subset)
    df = _apply_subset(paramsUpDown, subset, genotype).copy()
    if e_delta_min is not None:
        df = df[df['e_delta'] >= e_delta_min]

    buckets = []
    if include_bulk:
        b = df.copy();                             b['mgroup'] = ALL;  buckets.append(b)
    if not collapse_motifs:
        b = df[df['motif_count'] == 0].copy();       b['mgroup'] = NONE; buckets.append(b)
        b = df[_any_mask(df['motif_count'])].copy(); b['mgroup'] = ANY;  buckets.append(b)
    long = pd.concat(buckets, ignore_index=True)

    present = [grp for grp in group_order if (long['mgroup'] == grp).any()]
    dropped_groups = [grp for grp in group_order if grp not in present]
    if dropped_groups:
        print(f"  omitted empty group(s): {dropped_groups}")
    if not present:
        print("  nothing to plot")
        return None, pd.DataFrame()

    # With both groups present the drawn test is None vs Any within a direction;
    # if a subset collapses to one group (e.g. 'unperturbed'), fall back to
    # drawing the activator-vs-repressor test instead.
    draw_none_vs_any = NONE in present and ANY in present

    own_fig = axes is None
    if own_fig:
        fig, axes = plt.subplots(1, len(params), figsize=(5.0 * len(params), 6.0))
        axes = np.atleast_1d(axes)
    else:
        axes = list(np.ravel(axes))
        if len(axes) != len(params):
            raise ValueError(f"axes has {len(axes)} entries; need one per "
                             f"parameter ({len(params)})")
        fig = axes[0].figure

    stats_rows    = []
    bracket_specs = []   # (ax_index, stat_idx, x1, x2, level)
    ax_geom       = {}   # ax_index -> (data_hi, head)

    for ai, (ax, param) in enumerate(zip(axes, params)):
        meta    = _COLLAPSED_META[param]
        use_log = meta['log']
        ycol    = f'_plot_{param}'

        d = long.dropna(subset=[param]).copy()
        if use_log:
            d = d[d[param] > 0]
            d[ycol] = np.log10(d[param])
        else:
            d[ycol] = d[param]

        sns.boxplot(data=d, x='mgroup', y=ycol, order=present,
                    hue='direction', hue_order=hue_order, palette=hue_palette,
                    saturation=1.0, showfliers=False, ax=ax)
        ax.legend_.remove() if ax.legend_ else None

        def _v(grp, direction):
            m = (d['mgroup'] == grp) & (d['direction'] == direction)
            return d.loc[m, ycol].to_numpy()

        def _rv(grp, direction):
            m = (d['mgroup'] == grp) & (d['direction'] == direction)
            return d.loc[m, param].to_numpy()

        # None vs Any, within each direction -- the drawn comparison
        if draw_none_vs_any:
            gi_none, gi_any = present.index(NONE), present.index(ANY)
            for level, direction in enumerate(hue_order):
                a = _v(NONE, direction)
                b = _v(ANY,  direction)
                p, dlt = _mwu_test(a, b)
                stats_rows.append(dict(
                    parameter=param, comparison='within-direction',
                    group=f'{NONE} vs {ANY}', direction=_DIR_LABEL[direction],
                    g1=genotype, g2=genotype, n1=len(a), n2=len(b),
                    median1=_median_raw(_rv(NONE, direction)),
                    median2=_median_raw(_rv(ANY, direction)),
                    p_raw=p, cliffs_delta=dlt, log10_scale=use_log))
                if np.isfinite(p):
                    bracket_specs.append((
                        ai, len(stats_rows) - 1,
                        gi_none + hue_off[direction],
                        gi_any + hue_off[direction], level))

        # activator vs repressor, within each group -- table only, unless it is
        # the only comparison available (single surviving motif group)
        for gi, grp in enumerate(present):
            a = _v(grp, 'up')
            b = _v(grp, 'down')
            p, dlt = _mwu_test(a, b)
            stats_rows.append(dict(
                parameter=param, comparison='within-group',
                group=grp, direction=f"{_DIR_LABEL['up']} vs {_DIR_LABEL['down']}",
                g1=genotype, g2=genotype, n1=len(a), n2=len(b),
                median1=_median_raw(_rv(grp, 'up')),
                median2=_median_raw(_rv(grp, 'down')),
                p_raw=p, cliffs_delta=dlt, log10_scale=use_log))
            if not draw_none_vs_any and np.isfinite(p):
                bracket_specs.append((
                    ai, len(stats_rows) - 1,
                    gi + hue_off['up'], gi + hue_off['down'], 0))

        # robust y-limits + headroom for the brackets
        v = d[ycol].to_numpy(); v = v[np.isfinite(v)]
        lo, hi = (np.quantile(v, 0.005), np.quantile(v, 0.995)) if v.size else (0, 1)
        if hi <= lo:
            hi = lo + 1.0
        rng     = hi - lo
        data_lo = lo - 0.08 * rng
        data_hi = hi + 0.08 * rng
        head    = 0.40 * rng
        ax.set_ylim(data_lo, data_hi + head)
        ax_geom[ai] = (data_hi, head)

        # n under each box
        for gi, grp in enumerate(present):
            for direction in hue_order:
                n = len(_v(grp, direction))
                if n == 0:
                    continue
                ax.text(gi + hue_off[direction], data_lo + 0.01 * rng, str(n),
                        ha='center', va='bottom', fontsize=8,
                        color=_DIR_COLORS[direction], weight='semibold')

        ylab = meta['label']
        ax.set_ylabel(rf'$\log_{{10}}$({ylab})' if use_log else ylab, fontsize=12)
        ax.set_xlabel('')
        ax.set_title(ylab, fontsize=13, fontweight='bold')

    # ── Multiple-comparison adjust across every test in the figure ───────────
    adj_fn  = _PADJUST.get(p_adjust)          # None -> raw (no adjustment)
    use_adj = adj_fn is not None
    p_adj   = adj_fn([r['p_raw'] for r in stats_rows]) if use_adj \
        else [np.nan] * len(stats_rows)
    for r, pa in zip(stats_rows, p_adj):
        r['p_adj'] = pa

    # the two None-vs-Any brackets span the same x range, so stack them by level
    for ai, sidx, x1, x2, level in bracket_specs:
        ax = axes[ai]
        data_hi, head = ax_geom[ai]
        p = stats_rows[sidx]['p_adj'] if use_adj else stats_rows[sidx]['p_raw']
        _draw_bracket(ax, x1, x2, data_hi + (0.25 + 0.35 * level) * head,
                      0.05 * head, _pstars(p), fontsize=9)

    legend_handles = [Patch(facecolor=_DIR_COLORS[d], edgecolor='0.3',
                            label=_DIR_LABEL[d]) for d in hue_order]
    if own_fig:
        # outside the last panel: inside, it would sit on the n-labels or a bracket
        axes[-1].legend(handles=legend_handles, title='', fontsize=9,
                        loc='upper left', bbox_to_anchor=(1.02, 1.0),
                        framealpha=0.9)
    else:
        # in a composite the space beside the panel belongs to the next one;
        # the top-right corner clears both the centred bracket and the n-labels
        axes[-1].legend(handles=legend_handles, title='', fontsize=8,
                        loc='upper right', framealpha=0.9)

    ptag = f'{_PADJUST_LABEL[p_adjust]}-adjusted' if use_adj else 'raw'
    bracket_note = ('brackets = None vs Any within direction' if draw_none_vs_any
                    else 'brackets = activator vs repressor')
    if own_fig:
        plt.suptitle(
            f'Hill parameters: {genotype}  '
            f'(colour = activator/repressor; {_subset_note(subset)}; '
            f'{bracket_note}, p {ptag})',
            fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    stats_df = pd.DataFrame(stats_rows)
    print(f"\nAny-vs-None comparison for {genotype}, split by direction "
          f"(Mann-Whitney U, Cliff's delta; p_adjust={p_adjust}):")
    print(stats_df.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    return fig, stats_df
#%%
# Simplified boxplots for a SINGLE genotype: (Any motifs vs None 0), activators
# and repressors side by side.  None-vs-Any is tested within each direction and
# drawn as a bracket; Benjamini-Hochberg FDR-adjusted across the figure.
_geno_single = _genos_for_comparison[0]
fig_anyNone, anyNone_stats = plot_params_anyVsNone_single(
    # paramsUpDown_by_geno, genotype=_geno_single,)
    paramsUpDown_by_geno, genotype=_geno_single, subset='unperturbed',)
    # save_path=f'hill_params_anyVsNone_{_geno_single}.png')
#%%
# Simplified boxplots for a SINGLE genotype: (Any motifs vs None 0), activators
# and repressors side by side.  None-vs-Any is tested within each direction and
# drawn as a bracket; Benjamini-Hochberg FDR-adjusted across the figure.
_geno_single = _genos_for_comparison[1]
fig_anyNone, anyNone_stats = plot_params_anyVsNone_single(
    # paramsUpDown_by_geno, genotype=_geno_single,)
    paramsUpDown_by_geno, genotype=_geno_single, subset='unperturbed',)
    # save_path=f'hill_params_anyVsNone_{_geno_single}.png')
#%%
# ==============================================================================
# COMPOSITE HILL-FITTING FIGURE, WIDE VERSION  (panels A-P, 3 rows)
# ==============================================================================
#
#   Row 1  A-C  plot_params_anyVsNone_single     WT only: Hill n | EC50 | E_delta,
#                                                activator vs repressor
#          D-F  plot_fit_quality                 R2 violin | R2 ECDF | pass rate
#   Row 2  G-I  plot_params_by_genotype          Hill n | EC50 | E_delta (WT vs mut)
#          J-L  plot_params_anyVsNone_by_genotype  same 3 params, split by direction
#   Row 3  M-N  plotUpVsDownParams_multi         log10 EC50 by motif count (WT | mut)
#          O-P  plotUpVsDownParams_multi         log10 Hill by motif count (WT | mut)
#
# D-L are the panels of plot_hill_summary_figure (its A-I) shifted three
# letters; its J-K / L-M pairs are swapped here so EC50 comes before Hill.

def plot_hill_summary_figure_wide(fitted_params,
                                  paramsUpDown_dict,
                                  genotype_wt='WT',
                                  genotype_mut='G527R',
                                  r_squared_threshold=0.3,
                                  violin_kind='violin',
                                  motif_kind='box',
                                  subset=None,
                                  figsize=(36, 21),
                                  height_ratios=(1.0, 1.05, 1.15),
                                  label_fontsize=22,
                                  save_path='hill_fitting_summary_figure_wide.png'):
    """16-panel version of plot_hill_summary_figure with WT-only A-C in front.

    Parameters and returns as plot_hill_summary_figure; `stats` additionally
    holds 'wt_direction' (the A-C activator-vs-repressor tests, BH-adjusted
    across those three tests only).
    """
    genos = [genotype_wt, genotype_mut]
    missing = [g for g in genos if g not in paramsUpDown_dict]
    if missing:
        raise KeyError(f"paramsUpDown_dict lacks genotype(s) {missing}")
    pud = {g: paramsUpDown_dict[g] for g in genos}

    sns.set_theme(style='whitegrid')
    fig = plt.figure(figsize=figsize, layout='constrained')
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.35, hspace=0.04, wspace=0.04)
    outer = fig.add_gridspec(3, 1, height_ratios=list(height_ratios))

    row1 = outer[0].subgridspec(1, 6)
    row2 = outer[1].subgridspec(1, 6)
    row3 = outer[2].subgridspec(1, 4)

    ax_abc = [fig.add_subplot(row1[0, i]) for i in range(0, 3)]
    ax_def = [fig.add_subplot(row1[0, i]) for i in range(3, 6)]
    ax_ghi = [fig.add_subplot(row2[0, i]) for i in range(0, 3)]
    ax_jkl = [fig.add_subplot(row2[0, i]) for i in range(3, 6)]
    ax_mn  = [fig.add_subplot(row3[0, i]) for i in range(0, 2)]
    ax_op  = [fig.add_subplot(row3[0, i]) for i in range(2, 4)]

    stats = {}

    # A-C  WT only, activator vs repressor
    _, stats['wt_direction'] = plot_params_anyVsNone_single(
        pud, genotype=genotype_wt, collapse_motifs=True, subset=subset,
        save_path=None, axes=ax_abc)
    for ax in ax_abc:
        ax.set_xticks([0])
        ax.set_xticklabels([f'All elements ({genotype_wt})'])

    # D-F
    _, stats['fit_quality'] = plot_fit_quality(
        fitted_params, genotype_wt=genotype_wt, genotype_mut=genotype_mut,
        r_squared_threshold=r_squared_threshold, subset=subset,
        save_path=None, axes=ax_def)

    # G-I
    _, stats['by_genotype'] = plot_params_by_genotype(
        pud, genotype_wt=genotype_wt, genotype_mut=genotype_mut,
        kind=violin_kind, paired=False, subset=subset,
        save_path=None, axes=ax_ghi)

    # J-L
    _, stats['direction_by_genotype'] = plot_params_anyVsNone_by_genotype(
        pud, genotype_wt=genotype_wt, genotype_mut=genotype_mut,
        collapse_motifs=True, subset=subset, direction_tests=True,
        save_path=None, axes=ax_jkl)

    # M-N EC50, O-P Hill (per-bin activator vs repressor brackets on M and O)
    plotUpVsDownParams_multi('log10_ec50', pud, kind=motif_kind,
                             subset=subset, axes=ax_mn,
                             bin_tests=[genotype_wt])
    plotUpVsDownParams_multi('log10_hill_coef', pud, kind=motif_kind,
                             subset=subset, axes=ax_op,
                             bin_tests=[genotype_wt])

    all_axes = ax_abc + ax_def + ax_ghi + ax_jkl + ax_mn + ax_op
    for letter, ax in zip('ABCDEFGHIJKLMNOP', all_axes):
        _panel_label(ax, letter, fontsize=label_fontsize)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  saved {save_path}")
    plt.show()
    return fig, stats


#%%
# Build the wide composite (reloads the noRFP fits if run in a fresh session).
if 'fitted_params' not in globals():
    fitted_params = load_fitted_params_from_export('dose_response_results_noRFP')
if 'paramsUpDown_by_geno' not in globals():
    paramsUpDown_by_geno = {
        geno: _build_paramsUpDown(fitted_params[geno], r_squared_threshold=0.3,
                                  excluded_prefixes=exclusionList)
        for geno in ('WT', 'G527R')}

fig_summary_wide, summary_wide_stats = plot_hill_summary_figure_wide(
    fitted_params, paramsUpDown_by_geno,
    genotype_wt='WT', genotype_mut='G527R',
    r_squared_threshold=0.3,
    save_path='hill_fitting_summary_figure_wide.png',
)
fig_summary_wide.savefig('hill_fitting_summary_figure_wide.pdf', bbox_inches='tight')
#%%
# ==============================================================================
# ACTIVATOR LOSS FIGURE: Signed ΔE scatter (left) + Proportion bars (right)
# ==============================================================================
#
# plot_activator_loss_comparison()
#   Left panel  – Signed ΔE scatter (element-level, INTERSECTION of both
#                 genotypes): x = WT signed ΔE, y = mut signed ΔE.
#                 Colour = motif count.  The four quadrants identify:
#                   Q1 upper-right  : Conserved Activators  (WT+ → mut+)
#                   Q4 lower-right  : Lost Activators        (WT+ → mut−) ← key
#                   Q3 lower-left   : Conserved Repressors   (WT− → mut−)
#                   Q2 upper-left   : Gained Activators       (WT− → mut+)
#
#   Right panel – Stacked proportion bars (ALL fitted elements per genotype,
#                 not restricted to the intersection).
#                 For each motif count: two adjacent bars (WT left, mut right),
#                 each split into % activators (warm red) and % repressors (blue).
# ==============================================================================

from matplotlib.patches import Patch as _Patch
import matplotlib.ticker as _mticker


def plot_activator_loss_comparison(
    fitted_params,
    genotype_wt='WT',
    genotype_mut='G527R',
    r_squared_threshold=0.3,
    # excluded_prefixes=('CFH', 'LRIG3', 'POU1F1', 'RARB'),
    scatter_alpha=0.55,
    scatter_size=28,
    save_path=None
):
    """
    Two-panel figure comparing the activator/repressor balance between two
    genotypes, stratified by motif count.

    Left panel  – Signed ΔE scatter  (common elements in both genotypes)
        x-axis : WT  signed ΔE = e_max − e_basal
        y-axis : mut signed ΔE = e_max − e_basal
        Colour : intact motif count (viridis)
        Dashed zero lines separate the four fate quadrants; dotted diagonal
        marks equal response in both genotypes.  Quadrant count annotations
        are placed in the corner of each quadrant.

    Right panel – Stacked proportion bars  (all fitted elements per genotype)
        For each motif count, the WT and mutant bars sit side-by-side, each
        split into % activators (warm-red top) and % repressors (blue bottom).
        Uses every element that passes R² threshold in that genotype — not
        restricted to the intersection — to show the full population picture.
        Note: elements whose dose-response relationship is too weak to fit
        in the mutant will be absent from the mutant bars, so a reduction in
        total N (annotated above each bar) is itself informative.

    Parameters
    ----------
    fitted_params : dict  { genotype : { element_id : DoseResponseParams } }
    genotype_wt / genotype_mut : str
        Keys in fitted_params for the wild-type and mutant conditions.
    r_squared_threshold : float
        Minimum R² for inclusion in both panels.
    excluded_prefixes : tuple[str]
        Element IDs starting with any of these strings are skipped
        (synthetic constructs, e.g. 'CFH', 'LRIG3').
    scatter_alpha / scatter_size : float
        Point transparency and area for the scatter panel.
    save_path : str or None
        If given, the figure is written to this path at 300 dpi.

    Returns
    -------
    fig       : matplotlib.figure.Figure
    common_df : pd.DataFrame
        One row per element in the intersection.  Columns: element_id,
        motif_count, delta_wt, delta_mut, quadrant.
    prop_df   : pd.DataFrame
        One row per (genotype, motif_count).  Columns: genotype, motif_count,
        n_total, n_act, n_rep, pct_act, pct_rep.
    """

    COLOR_ACT = '#D6302A'   # activator: red (fig_style.ACT)
    COLOR_REP = '#2166AC'   # repressor: blue

    # ── Internal helpers ──────────────────────────────────────────────────

    def _parse_mc(eid):
        """Return n_intact motifs from a Library 2 element ID, or -1 to skip."""
        parts = eid.split(';', 1)
        if len(parts) == 1:
            return -1           # no semicolon → open-chrom control
        suffix = parts[1]
        return 0 if suffix == '0' else len(suffix.split('_'))

    def _filter(geno_dict):
        """Return {eid: (DoseResponseParams, motif_count)} passing all filters."""
        out = {}
        for eid, p in geno_dict.items():
            if excluded_prefixes and any(eid.startswith(x)
                                         for x in excluded_prefixes):
                continue
            if p.r_squared < r_squared_threshold:
                continue
            mc = _parse_mc(eid)
            if mc < 0:
                continue
            out[eid] = (p, mc)
        return out

    params_wt  = _filter(fitted_params.get(genotype_wt,  {}))
    params_mut = _filter(fitted_params.get(genotype_mut, {}))

    # ── Scatter DataFrame: elements fit in BOTH genotypes ─────────────────
    common_eids = sorted(set(params_wt) & set(params_mut))
    if not common_eids:
        raise ValueError(
            f"No elements with R² ≥ {r_squared_threshold} found in both "
            f"'{genotype_wt}' and '{genotype_mut}'.")

    rows = []
    for eid in common_eids:
        p_w, mc = params_wt[eid]
        p_m, _  = params_mut[eid]
        dw = p_w.e_max - p_w.e_basal
        dm = p_m.e_max - p_m.e_basal

        if   dw > 0 and dm > 0: q = 'Conserved Activator'
        elif dw > 0 and dm < 0: q = 'Lost Activator'
        elif dw < 0 and dm > 0: q = 'Gained Activator'
        else:                    q = 'Conserved Repressor'

        rows.append(dict(element_id=eid, motif_count=mc,
                         delta_wt=dw, delta_mut=dm, quadrant=q))
    common_df = pd.DataFrame(rows)

    # ── Proportion DataFrame: ALL elements per genotype ───────────────────
    all_mc = sorted({mc for _, mc in
                     list(params_wt.values()) + list(params_mut.values())})

    prop_rows = []
    for geno, pdict in [(genotype_wt, params_wt), (genotype_mut, params_mut)]:
        for mc in all_mc:
            elems = [(p, m) for p, m in pdict.values() if m == mc]
            if not elems:
                continue
            n_tot = len(elems)
            n_act = sum(1 for p, _ in elems if p.e_max > p.e_basal)
            prop_rows.append(dict(
                genotype=geno, motif_count=mc, n_total=n_tot,
                n_act=n_act, n_rep=n_tot - n_act,
                pct_act=100 * n_act / n_tot,
                pct_rep=100 * (n_tot - n_act) / n_tot
            ))
    prop_df = pd.DataFrame(prop_rows)

    # ── Figure ────────────────────────────────────────────────────────────
    fig, (ax_sc, ax_bar) = plt.subplots(1, 2, figsize=(17, 7))

    # ══════════════════════════════════════════════════════════════════════
    # LEFT PANEL – Signed ΔE scatter
    # ══════════════════════════════════════════════════════════════════════

    mc_vals   = sorted(common_df['motif_count'].unique())
    mc_colors = dict(zip(mc_vals, sns.color_palette('viridis', len(mc_vals))))

    for mc in mc_vals:
        sub = common_df[common_df['motif_count'] == mc]
        ax_sc.scatter(
            sub['delta_wt'], sub['delta_mut'],
            c=[mc_colors[mc]] * len(sub),
            alpha=scatter_alpha, s=scatter_size, zorder=3,
            label=f'{mc} motif{"s" if mc != 1 else ""}'
        )

    # Axis extent: equal on both sides so zero lines bisect the axes exactly
    lim = max(abs(common_df[['delta_wt', 'delta_mut']].values).max() * 1.1,
              0.5)
    ax_sc.axhline(0, color='gray', lw=0.9, ls='--', zorder=2)
    ax_sc.axvline(0, color='gray', lw=0.9, ls='--', zorder=2)
    ax_sc.plot([-lim, lim], [-lim, lim],
               color='black', lw=0.8, ls=':', alpha=0.5, zorder=1,
               label='Identity (WT = mut)')
    ax_sc.set_xlim(-lim, lim)
    ax_sc.set_ylim(-lim, lim)
    ax_sc.set_aspect('equal', adjustable='box')

    # Quadrant count annotations – each placed in its own corner.
    # Positions are in axes coordinates so they stay in the correct quadrant
    # regardless of the data scale.
    #   (0.97, 0.97) = upper-right  → Conserved Activator  (WT+ mut+)
    #   (0.03, 0.97) = upper-left   → Gained Activator      (WT- mut+)
    #   (0.97, 0.03) = lower-right  → Lost Activator        (WT+ mut-)  ← KEY
    #   (0.03, 0.03) = lower-left   → Conserved Repressor   (WT- mut-)
    q_spec = {
        'Conserved Activator': dict(x=0.97, y=0.97, ha='right', va='top',
                                    bg='#FFF5F0'),
        'Gained Activator':    dict(x=0.03, y=0.97, ha='left',  va='top',
                                    bg='#F0FFF0'),
        'Lost Activator':      dict(x=0.97, y=0.03, ha='right', va='bottom',
                                    bg='#FFE0D8'),   # highlighted – key class
        'Conserved Repressor': dict(x=0.03, y=0.03, ha='left',  va='bottom',
                                    bg='#F0F4FF'),
    }
    q_counts = common_df['quadrant'].value_counts()
    for q_name, sp in q_spec.items():
        n   = q_counts.get(q_name, 0)
        pct = 100 * n / len(common_df)
        ax_sc.text(
            sp['x'], sp['y'],
            f'{q_name}\nn = {n}  ({pct:.1f}%)',
            transform=ax_sc.transAxes,
            ha=sp['ha'], va=sp['va'], fontsize=8.5,
            bbox=dict(boxstyle='round,pad=0.3',
                      facecolor=sp['bg'], alpha=0.88,
                      edgecolor='#AAAAAA')
        )

    ax_sc.set_xlabel(
        f'{genotype_wt}  Signed \u0394E  (e_max \u2212 e_basal)', fontsize=12)
    ax_sc.set_ylabel(
        f'{genotype_mut}  Signed \u0394E  (e_max \u2212 e_basal)', fontsize=12)
    ax_sc.set_title(
        f'Element-Level Response Direction\n'
        f'{genotype_wt} vs {genotype_mut}  '
        f'(n\u2009=\u2009{len(common_df)} shared elements,  '
        f'R\u00b2\u2009\u2265\u2009{r_squared_threshold})',
        fontsize=12, fontweight='bold'
    )
    ax_sc.legend(title='Intact Motifs', fontsize=9, markerscale=1.4,
                 loc='lower right')
    ax_sc.grid(True, alpha=0.2)

    # ══════════════════════════════════════════════════════════════════════
    # RIGHT PANEL – Stacked proportion bars
    # ══════════════════════════════════════════════════════════════════════

    geno_list = [genotype_wt, genotype_mut]
    bw        = 0.35                        # width of each individual bar
    x_ctrs    = np.arange(len(all_mc))     # one tick position per motif count
    offsets   = [-bw / 2, +bw / 2]        # WT left, mut right within each group

    for gi, geno in enumerate(geno_list):
        for xi, mc in enumerate(all_mc):
            row = prop_df[(prop_df['genotype']    == geno) &
                          (prop_df['motif_count'] == mc)]
            if row.empty:
                continue
            pct_act = float(row['pct_act'])
            pct_rep = float(row['pct_rep'])
            n_tot   = int(row['n_total'])
            xp      = x_ctrs[xi] + offsets[gi]

            # Repressor (bottom segment)
            ax_bar.bar(xp, pct_rep, bw,
                       color=COLOR_REP, alpha=0.75,
                       edgecolor='white', linewidth=0.6)
            # Activator (top segment, stacked)
            ax_bar.bar(xp, pct_act, bw, bottom=pct_rep,
                       color=COLOR_ACT, alpha=0.75,
                       edgecolor='white', linewidth=0.6)
            # N label above bar
            ax_bar.text(xp, 101.5, f'n={n_tot}',
                        ha='center', va='bottom',
                        fontsize=7, color='dimgray', weight='semibold')

    ax_bar.set_xticks(x_ctrs)
    ax_bar.set_xticklabels([str(mc) for mc in all_mc], fontsize=11)
    ax_bar.set_xlabel(
        f'Number of Intact Motifs\n'
        f'(Left bar = {genotype_wt},  Right bar = {genotype_mut})',
        fontsize=11
    )
    ax_bar.set_ylabel('Proportion of Elements (%)', fontsize=12)
    ax_bar.set_ylim(0, 115)
    ax_bar.set_xlim(x_ctrs[0] - 0.6, x_ctrs[-1] + 0.6)
    ax_bar.yaxis.set_major_formatter(
        _mticker.FuncFormatter(lambda v, _: f'{int(v)}%'))
    ax_bar.axhline(50, color='gray', lw=0.8, ls='--', alpha=0.5)
    ax_bar.set_title(
        'Population Direction by Motif Count\n'
        '(all fitted elements per genotype)',
        fontsize=12, fontweight='bold'
    )
    ax_bar.grid(True, axis='y', alpha=0.25)
    ax_bar.legend(
        handles=[
            _Patch(facecolor=COLOR_ACT, alpha=0.75, label='Activator'),
            _Patch(facecolor=COLOR_REP, alpha=0.75, label='Repressor'),
        ],
        loc='upper right', fontsize=10
    )

    # ── Shared figure title ───────────────────────────────────────────────
    plt.suptitle(
        f'Loss of Activating Elements: {genotype_wt} vs {genotype_mut}',
        fontsize=15, fontweight='bold', y=1.02
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()
    return fig, common_df, prop_df


#%%
# Run the figure
fig_loss, common_df, prop_df = plot_activator_loss_comparison(
    fitted_params,
    genotype_wt='WT',
    genotype_mut='G527R',
    r_squared_threshold=0.3
)

#%%
# Inspect the 'Lost Activator' quadrant
lost = common_df[common_df['quadrant'] == 'Lost Activator']
print(f"Lost activators: {len(lost)} elements")
print(f"\nMotif count breakdown:")
print(lost['motif_count'].value_counts().sort_index().to_string())
print(f"\nMean WT  signed \u0394E : {lost['delta_wt'].mean():.3f}")
print(f"Mean mut signed \u0394E : {lost['delta_mut'].mean():.3f}")

#%%
# Proportion table for inspection or export
print(prop_df.to_string(index=False))


#%%
# ==============================================================================
# UNPERTURBED SHARED-ELEMENT HILL CURVES  (summary points ± error bars)
# ==============================================================================
#
# Same content as `analyzer.plot_dose_response_comparison` (WT vs mutant fits
# for one element), but the measured data are collapsed to ONE point per sorted
# bin -- the replicate mean with an error bar -- instead of scattering every
# individual replicate value.  Concentrations come from `intensity_map` keyed by
# (genotype, condition), so all replicates of a bin share an identical x value
# and the group-by is exact.
#
# Element set: the native (fully-intact-motif) members that survived the
# responsiveness filter in BOTH genotypes -- 11 elements for WT vs G527R.
#
# Motivating trend (WT -> G527R): lower EC50, higher Hill coefficient, smaller
# magnitude, i.e. fast, early saturation with a reduced response magnitude.
# The per-panel annotation prints exactly those three quantities, and the grid
# function prints how many of the 11 elements move in each direction.

_DELTA = 'Δ'


def unperturbed_shared_elements(genotype_wt='WT', genotype_mut='G527R',
                                params_by_geno=None, r_squared_threshold=None,
                                verbose=True):
    """Native/unperturbed elements with a fit in both genotypes.

    Parameters
    ----------
    genotype_wt, genotype_mut : str
    params_by_geno : dict, optional
        Nested {genotype: {element_id: DoseResponseParams}}.  Defaults to the
        module-level `fitted_params`.
    r_squared_threshold : float, optional
        If given, additionally require R^2 >= threshold in both genotypes.
    verbose : bool

    Returns
    -------
    list of str  (sorted element IDs)
    """
    params_by_geno = params_by_geno if params_by_geno is not None else fitted_params

    native = unperturbed_element_ids()
    shared = native & set(params_by_geno[genotype_wt]) & set(params_by_geno[genotype_mut])

    if r_squared_threshold is not None:
        shared = {e for e in shared
                  if params_by_geno[genotype_wt][e].r_squared >= r_squared_threshold
                  and params_by_geno[genotype_mut][e].r_squared >= r_squared_threshold}

    shared = sorted(shared)
    if verbose:
        print(f"  unperturbed elements fitted in both {genotype_wt} and "
              f"{genotype_mut}: {len(shared)}")
    return shared


def _summarise_replicates(elem_df, error='sem'):
    """Collapse one element's long-format rows to a single row per condition.

    Returns a DataFrame with columns
    ['myt1l_concentration', 'mean', 'err', 'n'] sorted by concentration.
    `error` is 'sem' (default), 'sd', or 'ci95' (1.96 x SEM).
    """
    g = (elem_df
         .groupby('myt1l_concentration')['expression']
         .agg(['mean', 'std', 'count'])
         .reset_index()
         .sort_values('myt1l_concentration'))

    # std is NaN when a bin has a single replicate -> that point gets no bar
    sem = g['std'] / np.sqrt(g['count'])
    if error == 'sem':
        g['err'] = sem
    elif error == 'sd':
        g['err'] = g['std']
    elif error == 'ci95':
        g['err'] = 1.96 * sem
    else:
        raise ValueError(f"unknown error={error!r}; use 'sem', 'sd' or 'ci95'")

    g['err'] = g['err'].fillna(0.0)
    return g.rename(columns={'count': 'n'})[
        ['myt1l_concentration', 'mean', 'err', 'n']]


def _model_curve(params, conc, linear_transform='log10_offset'):
    """Evaluate a fitted DoseResponseParams over `conc` (any fit_type)."""
    if params.fit_type == 'hill':
        return analyzer.hill_equation(conc, params.ec50, params.e_max,
                                      params.e_basal, params.hill_coef)
    if params.fit_type == 'logistic':
        return analyzer.logistic_three_param(conc, params.ec50, params.e_max,
                                             params.e_basal)
    # linear: the slope is stored in the hill_coef slot
    if linear_transform == 'log10_offset':
        log_c = np.log10(conc + 1)
    else:
        log_c = np.log10(np.maximum(conc, 1e-12))
    return params.hill_coef * log_c + params.e_basal


def _render_metrics_panel(ax, p_wt, p_mut, genotype_wt, genotype_mut,
                          color_wt='tab:blue', color_mut='tab:red',
                          fontsize=9):
    """Draw the WT / mutant parameter table on its own frameless axis.

    Rows: EC50, Hill n, amplitude (signed, E_max - E_basal), R^2.
    The signed amplitude is negative for repressing elements.
    """
    ax.axis('off')

    amp_wt = p_wt.e_max - p_wt.e_basal
    amp_mut = p_mut.e_max - p_mut.e_basal

    # (label, WT value, mutant value, show a delta?)
    rows = [
        ('EC50',        p_wt.ec50,       p_mut.ec50,       True),
        ('Hill n',      p_wt.hill_coef,  p_mut.hill_coef,  True),
        ('Amplitude',   amp_wt,          amp_mut,          True),
        ('R²',     p_wt.r_squared,  p_mut.r_squared,  False),
    ]

    cell_text = [[f'{w:.2f}', f'{m:.2f}', (f'{m - w:+.2f}' if d else '')]
                 for _, w, m, d in rows]

    # colWidths are relative and rescaled into `bbox`; the genotype columns need
    # more room than the delta column so a label like 'G527R' is not clipped.
    tbl = ax.table(cellText=cell_text,
                   rowLabels=[r[0] for r in rows],
                   colLabels=[genotype_wt, genotype_mut, _DELTA],
                   colWidths=[1.0, 1.0, 1.1],
                   cellLoc='right', rowLoc='right',
                   bbox=[0.31, 0.13, 0.67, 0.74])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor('0.82')
        cell.set_linewidth(0.6)
        txt = cell.get_text()
        if r == 0:                       # column header
            cell.set_facecolor('0.94')
            txt.set_fontweight('bold')
            if c == 0:
                txt.set_color(color_wt)
            elif c == 1:
                txt.set_color(color_mut)
        if c == -1:                      # row label
            txt.set_fontweight('bold')
            cell.set_facecolor('0.98')
        if r > 0 and c == 2:             # delta column
            txt.set_color('0.25')

    return ax


def plot_hill_errorbar_comparison(element_id,
                                  genotype_wt='WT',
                                  genotype_mut='G527R',
                                  params_by_geno=None,
                                  error='sem',
                                  ax=None,
                                  metrics_ax=None,
                                  show_ec50=True,
                                  annotate_params=True,
                                  color_wt='tab:blue',
                                  color_mut='tab:red',
                                  title=None,
                                  legend=True,
                                  log_x=None,
                                  save_path=None):
    """WT vs mutant dose-response for one element; data as mean +/- error per bin.

    Parameters
    ----------
    element_id : str
    genotype_wt, genotype_mut : str
    params_by_geno : dict, optional  (defaults to module-level `fitted_params`)
    error : {'sem', 'sd', 'ci95'}, default 'sem'
        Error-bar half-width on the per-bin replicate mean.
    ax : matplotlib Axes, optional
        Curve axis.  Draw into an existing axis (used by the grid function); a
        new two-column figure is created when omitted.
    metrics_ax : matplotlib Axes, optional
        Axis for the parameter table.  Only meaningful together with `ax`; the
        grid function supplies the right-hand column here.
    show_ec50 : bool
        Dashed vertical line at each EC50 that falls inside the plotted range.
    annotate_params : bool
        Render the parameter table (EC50 / Hill n / amplitude / R^2 per
        genotype plus the mutant-minus-WT delta) beside the curve.
    log_x : bool or None
        True draws the concentration axis on a log10 scale (curve sampled
        log-evenly; concentration-0 bins cannot be placed and are dropped from
        the plot only).  None follows analyzer.use_log_xscale.
    save_path : str, optional

    Returns
    -------
    (curve Axes, metrics Axes or None), or None when the element lacks a fit in
    either genotype.
    """
    params_by_geno = params_by_geno if params_by_geno is not None else fitted_params

    p_wt = params_by_geno[genotype_wt].get(element_id)
    p_mut = params_by_geno[genotype_mut].get(element_id)
    if p_wt is None or p_mut is None:
        missing = genotype_wt if p_wt is None else genotype_mut
        print(f"  skipping {element_id}: no fit in {missing}")
        return None

    own_fig = ax is None
    if own_fig:
        if annotate_params:
            fig, (ax, metrics_ax) = plt.subplots(
                1, 2, figsize=(9.5, 4.4),
                gridspec_kw={'width_ratios': [3, 1.45]})
        else:
            fig, ax = plt.subplots(figsize=(8, 5))

    lin_tf = getattr(analyzer, 'linear_transform', 'log10_offset')
    if log_x is None:
        log_x = analyzer.use_log_xscale

    summaries = {}
    for geno in (genotype_wt, genotype_mut):
        df = analyzer.dose_response_data[geno]
        summaries[geno] = _summarise_replicates(
            df[df['element_id'] == element_id], error=error)

    all_conc = np.concatenate([s['myt1l_concentration'].values
                               for s in summaries.values()])
    pos_conc = all_conc[all_conc > 0]
    conc_lo = pos_conc.min() if len(pos_conc) else 1e-3
    conc_hi = all_conc.max()

    if log_x:
        conc_range = np.logspace(np.log10(conc_lo), np.log10(conc_hi), 200)
    else:
        pad = (conc_hi - conc_lo) * 0.05
        conc_range = np.linspace(max(0.0, conc_lo - pad), conc_hi + pad, 200)

    err_label = error.upper() if error != 'ci95' else '95% CI'

    for geno, params, color in ((genotype_wt, p_wt, color_wt),
                                (genotype_mut, p_mut, color_mut)):
        s = summaries[geno]
        mask = (s['myt1l_concentration'] > 0).values if log_x \
            else np.ones(len(s), dtype=bool)

        ax.errorbar(s.loc[mask, 'myt1l_concentration'], s.loc[mask, 'mean'],
                    yerr=s.loc[mask, 'err'],
                    fmt='o', ms=6, mfc='white', mec=color, color=color,
                    ecolor=color, elinewidth=1.4, capsize=3.5, capthick=1.4,
                    lw=0, zorder=3,
                    label=f'{geno} data (mean +/- {err_label})')

        ax.plot(conc_range, _model_curve(params, conc_range, lin_tf),
                '-', lw=2, color=color, zorder=2,
                label=f'{geno} fit (R2={params.r_squared:.2f})')

    if show_ec50:
        for params, color in ((p_wt, color_wt), (p_mut, color_mut)):
            if params.fit_type in ('hill', 'logistic') and \
                    conc_lo <= params.ec50 <= conc_hi:
                ax.axvline(params.ec50, ls='--', lw=1.2, alpha=0.55,
                           color=color, zorder=1)

    # Parameters go on their own axis to the right so nothing covers the curve
    if annotate_params and metrics_ax is not None:
        _render_metrics_panel(metrics_ax, p_wt, p_mut, genotype_wt, genotype_mut,
                              color_wt=color_wt, color_mut=color_mut)

    if log_x:
        ax.set_xscale('log', base=10)
        # The bins span ~1 decade, so the default log ticks would label only
        # 10^1; tick at 1-2-5 per decade and print plain numbers instead.
        ax.xaxis.set_major_locator(_mticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(_mticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.xaxis.set_minor_formatter(_mticker.NullFormatter())

    xlabel = analyzer.conc_label + ('  [log10 scale]' if log_x else '')
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel('Expression (log2(RNA/DNA))', fontsize=10)
    ax.set_title(title if title is not None else element_id, fontsize=10)
    ax.grid(True, alpha=0.3)
    if legend:
        ax.legend(fontsize=8, loc='best')

    if own_fig:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    return ax, metrics_ax


def plot_unperturbed_shared_grid(genotype_wt='WT',
                                 genotype_mut='G527R',
                                 params_by_geno=None,
                                 element_ids=None,
                                 error='sem',
                                 elements_per_row=4,
                                 block_size=(7.6, 3.4),
                                 width_ratios=(3, 1.45),
                                 r_squared_threshold=None,
                                 log_x=True,
                                 save_path=None):
    """Grid of dose-response blocks: each block is a curve plus its metrics table.

    Four elements per row by default, so the 16 native/unperturbed elements
    fitted in both genotypes fill a 4 x 4 grid.  The curve axis and its
    parameter table sit side by side, so no annotation overlays the data.

    Defaults to the native/unperturbed elements fitted in both genotypes.
    Pass `element_ids` to override.

    Parameters
    ----------
    elements_per_row : int, default 4
        Number of (curve, metrics) blocks per row.  4 gives the 4 x 4 grid for
        16 elements; 1 gives the old one-element-per-row layout.
    block_size : (float, float), default (7.6, 3.4)
        Width and height in inches of ONE (curve + metrics) block.
    width_ratios : (float, float), default (3, 1.45)
        Curve-to-metrics width split within a block.
    log_x : bool, default True
        Plot MYT1L concentration on a log10 axis (see
        plot_hill_errorbar_comparison).

    Returns
    -------
    (fig, element_ids, summary_df)
        `summary_df` holds EC50 / Hill / amplitude / R^2 per genotype plus the
        mutant-minus-WT deltas for every plotted element.
    """
    params_by_geno = params_by_geno if params_by_geno is not None else fitted_params

    if element_ids is None:
        element_ids = unperturbed_shared_elements(
            genotype_wt, genotype_mut, params_by_geno,
            r_squared_threshold=r_squared_threshold)
    element_ids = list(element_ids)
    if not element_ids:
        print("  nothing to plot")
        return None, [], pd.DataFrame()

    n_blocks = max(1, int(elements_per_row))
    n_blocks = min(n_blocks, len(element_ids))
    nrows = int(np.ceil(len(element_ids) / n_blocks))

    # Each block contributes two columns: curve, then its metrics table
    fig, axes = plt.subplots(
        nrows, 2 * n_blocks,
        figsize=(block_size[0] * n_blocks, block_size[1] * nrows),
        gridspec_kw={'width_ratios': list(width_ratios) * n_blocks},
        squeeze=False)

    rows = []
    for i, eid in enumerate(element_ids):
        r, b = divmod(i, n_blocks)
        ax, ax_tbl = axes[r][2 * b], axes[r][2 * b + 1]

        locus, _, motifs = eid.partition(';')
        plot_hill_errorbar_comparison(
            eid, genotype_wt=genotype_wt, genotype_mut=genotype_mut,
            params_by_geno=params_by_geno, error=error,
            ax=ax, metrics_ax=ax_tbl,
            title=f'{locus}  {motifs}', legend=False, log_x=log_x)
        # The analyzer's full concentration label is wider than one curve
        # axis at 4 blocks per row and runs into the neighbouring table.
        ax.set_xlabel('[MYT1L] (MYT1L/β-actin, RFP-subtracted)'
                      + (', log10' if log_x else ''), fontsize=9)

        p_wt = params_by_geno[genotype_wt][eid]
        p_mut = params_by_geno[genotype_mut][eid]
        rows.append({
            'element_id':    eid,
            'motif_count':   len(_motif_positions(eid)),
            'wt_ec50':       p_wt.ec50,
            'mut_ec50':      p_mut.ec50,
            'wt_hill':       p_wt.hill_coef,
            'mut_hill':      p_mut.hill_coef,
            'wt_amplitude':  p_wt.e_max - p_wt.e_basal,
            'mut_amplitude': p_mut.e_max - p_mut.e_basal,
            'wt_r2':         p_wt.r_squared,
            'mut_r2':        p_mut.r_squared,
        })

    for j in range(len(element_ids), nrows * n_blocks):
        r, b = divmod(j, n_blocks)
        axes[r][2 * b].set_visible(False)
        axes[r][2 * b + 1].set_visible(False)

    summary_df = pd.DataFrame(rows)
    summary_df['d_ec50']      = summary_df['mut_ec50'] - summary_df['wt_ec50']
    summary_df['d_hill']      = summary_df['mut_hill'] - summary_df['wt_hill']
    summary_df['d_amplitude'] = summary_df['mut_amplitude'] - summary_df['wt_amplitude']

    err_label = error.upper() if error != 'ci95' else '95% CI'

    # One shared legend built from proxies -- the per-panel handles carry that
    # element's R2, which would be wrong as a figure-level label.
    from matplotlib.lines import Line2D
    handles = []
    for geno, color in ((genotype_wt, 'tab:blue'), (genotype_mut, 'tab:red')):
        handles.append(Line2D([], [], color=color, marker='o', mfc='white',
                              mec=color, ls='none', ms=6,
                              label=f'{geno} data (mean +/- {err_label})'))
        handles.append(Line2D([], [], color=color, lw=2, label=f'{geno} fit'))
    handles.append(Line2D([], [], color='0.4', ls='--', lw=1.2,
                          label='EC50 (dashed, per genotype)'))
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, 0.002))

    fig.suptitle(
        f'Unperturbed elements responsive in both genotypes '
        f'({genotype_wt} vs {genotype_mut}, n = {len(element_ids)})\n'
        f'points = per-bin replicate mean +/- {err_label};  '
        f'lines = fitted dose-response',
        fontsize=13, fontweight='bold')

    # Reserve a fixed number of INCHES for the title and legend, otherwise a tall
    # one-element-per-row figure gives them an absurd share of the height.
    fig_h = fig.get_figheight()
    fig.tight_layout(rect=(0, 0.5 / fig_h, 1, 1 - 0.75 / fig_h))

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Direction tally for the "lower EC50 / higher Hill / smaller magnitude" trend
    n = len(summary_df)
    n_amp_smaller = (summary_df['mut_amplitude'].abs()
                     < summary_df['wt_amplitude'].abs()).sum()
    med_amp = (summary_df['mut_amplitude'].abs()
               - summary_df['wt_amplitude'].abs()).median()
    print(f"\n  {genotype_mut} vs {genotype_wt} across {n} unperturbed shared elements:")
    print(f"    EC50 lower in {genotype_mut}          : "
          f"{(summary_df['d_ec50'] < 0).sum()}/{n}  "
          f"(median delta = {summary_df['d_ec50'].median():+.3f})")
    print(f"    Hill higher in {genotype_mut}         : "
          f"{(summary_df['d_hill'] > 0).sum()}/{n}  "
          f"(median delta = {summary_df['d_hill'].median():+.3f})")
    print(f"    |amplitude| smaller in {genotype_mut} : "
          f"{n_amp_smaller}/{n}  (median delta|amp| = {med_amp:+.3f})")

    return fig, element_ids, summary_df


#%%
# Run it: the 16 unperturbed elements responsive in both WT and G527R, as a
# 4 x 4 grid of (curve, parameter table) blocks, log10 concentration axis.
fig_unp, unp_shared_ids, unp_shared_df = plot_unperturbed_shared_grid(
    genotype_wt='WT',
    genotype_mut='G527R',
    error='sem',
    save_path='unperturbed_grid.png'
)
fig_unp.savefig('unperturbed_grid.pdf', bbox_inches='tight')
print(unp_shared_df.round(3).to_string(index=False))

#%%
# Shorter figure: two elements per row (four columns)
# fig_unp2, _, _ = plot_unperturbed_shared_grid(
#     elements_per_row=2,
#     save_path='unperturbed_shared_hill_curves_meanErr_2perRow.png')

#%%
# Single element at full size, same two-column style
# plot_hill_errorbar_comparison(unp_shared_ids[0], error='sem',
#                               save_path='unperturbed_example_meanErr.png')
