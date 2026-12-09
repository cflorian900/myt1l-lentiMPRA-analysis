# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# cython: nonecheck=False, initializedcheck=False
"""
dose_response_cy_v3.pyx
=======================
Cython-accelerated dose-response fitting with a **native Levenberg-Marquardt
optimizer** replacing scipy.curve_fit in the bootstrap inner loop.

Architecture
------------
Main fit (once per element)
  → scipy curve_fit  (Python overhead irrelevant; only 1 call per element)

Bootstrap (200× per element)
  → _lm_hill_nogil / _lm_logistic_nogil  (pure C, no Python entry, no numpy alloc)
  → Convergence typically in 5-15 LM iterations from a near-optimal start
  → Expected speedup over scipy curve_fit bootstrap: 20-50×

Key improvements over v1 coordinate-descent bootstrap
  1. Levenberg-Marquardt with analytical Jacobian: quadratic convergence near
     optimum vs. linear convergence of coordinate descent.
  2. Proper damping (λ scaling) handles flat/steep RSS landscapes automatically.
  3. Bound enforcement after every accepted step (clip to [lb, ub]).
  4. 50 max iterations with relative-gradient convergence test → no fixed
     evaluation budget; stops when actually converged.

Compile
-------
    python setup_dose_response_cy.py build_ext --inplace

Public API (unchanged from v1 where present)
--------------------------------------------
  hill_equation(concentration, ec50, e_max, e_basal, n)  → ndarray
  logistic_three_param(concentration, ec50, e_max, e_basal)  → ndarray
  hill_rss(...)  → float
  logistic_rss(...)  → float
  r_squared(observed, predicted)  → float
  bootstrap_hill_cy(...)  → (n_boot, 4) ndarray          ← NEW implementation
  bootstrap_logistic_cy(...)  → (n_boot, 3) ndarray      ← NEW implementation
  bootstrap_se(param_boots)  → (n_params,) ndarray

New (v3 only)
  lm_hill_fit(concentrations, expressions, initial_params, lb, ub)
      → (4,) fitted params  (Python-accessible wrapper for testing)
  lm_logistic_fit(concentrations, expressions, initial_params, lb, ub)
      → (3,) fitted params

Author: Doc Lab Analysis Pipeline
Version: v3 (2026-02-17)
"""

import numpy as np
cimport numpy as np
from libc.math cimport pow as c_pow, log as c_log, sqrt as c_sqrt, fabs
from libc.stdlib cimport rand, RAND_MAX
cimport cython

# ---------------------------------------------------------------------------
# Typed array dtype
# ---------------------------------------------------------------------------
DTYPE = np.float64
ctypedef np.float64_t DTYPE_t

# ============================================================================
# 1. Hill equation kernel
# ============================================================================

def hill_equation(np.ndarray[DTYPE_t, ndim=1] concentration,
                  double ec50,
                  double e_max,
                  double e_basal,
                  double n):
    """
    Vectorised four-parameter Hill equation.
    E = e_basal + (e_max - e_basal) * [C]^n / (EC50^n + [C]^n)
    """
    cdef int N = concentration.shape[0]
    cdef np.ndarray[DTYPE_t, ndim=1] out = np.empty(N, dtype=DTYPE)
    cdef double ec50_n = c_pow(ec50, n)
    cdef double conc_n, denom
    cdef int i

    for i in range(N):
        conc_n = c_pow(concentration[i], n)
        denom  = ec50_n + conc_n
        out[i] = e_basal + (e_max - e_basal) * conc_n / denom

    return out


cdef inline double _hill_scalar(double c, double ec50, double e_max,
                                 double e_basal, double n) nogil:
    cdef double conc_n = c_pow(c, n)
    cdef double ec50_n = c_pow(ec50, n)
    return e_basal + (e_max - e_basal) * conc_n / (ec50_n + conc_n)


# ============================================================================
# 2. Logistic (3-param, Hill=1) kernel
# ============================================================================

def logistic_three_param(np.ndarray[DTYPE_t, ndim=1] concentration,
                         double ec50,
                         double e_max,
                         double e_basal):
    """
    Vectorised three-parameter logistic (Hill coefficient fixed at 1).
    E = e_basal + (e_max - e_basal) * [C] / (EC50 + [C])
    """
    cdef int N = concentration.shape[0]
    cdef np.ndarray[DTYPE_t, ndim=1] out = np.empty(N, dtype=DTYPE)
    cdef int i
    cdef double c

    for i in range(N):
        c = concentration[i]
        out[i] = e_basal + (e_max - e_basal) * c / (ec50 + c)

    return out


cdef inline double _logistic_scalar(double c, double ec50,
                                     double e_max, double e_basal) nogil:
    return e_basal + (e_max - e_basal) * c / (ec50 + c)


# ============================================================================
# 3. RSS helpers (used by Python-side differential_evolution wrapper)
# ============================================================================

def hill_rss(np.ndarray[DTYPE_t, ndim=1] concentrations,
             np.ndarray[DTYPE_t, ndim=1] expressions,
             double ec50, double e_max, double e_basal, double n):
    """Residual sum of squares for Hill model – fast scalar loop."""
    cdef int N = concentrations.shape[0]
    cdef double rss = 0.0
    cdef double pred, resid
    cdef int i
    for i in range(N):
        pred  = _hill_scalar(concentrations[i], ec50, e_max, e_basal, n)
        resid = expressions[i] - pred
        rss  += resid * resid
    return rss


def logistic_rss(np.ndarray[DTYPE_t, ndim=1] concentrations,
                 np.ndarray[DTYPE_t, ndim=1] expressions,
                 double ec50, double e_max, double e_basal):
    """Residual sum of squares for logistic model – fast scalar loop."""
    cdef int N = concentrations.shape[0]
    cdef double rss = 0.0
    cdef double pred, resid
    cdef int i
    for i in range(N):
        pred  = _logistic_scalar(concentrations[i], ec50, e_max, e_basal)
        resid = expressions[i] - pred
        rss  += resid * resid
    return rss


# ============================================================================
# 4. R² helper
# ============================================================================

def r_squared(np.ndarray[DTYPE_t, ndim=1] observed,
              np.ndarray[DTYPE_t, ndim=1] predicted):
    """Coefficient of determination."""
    cdef int N = observed.shape[0]
    cdef double mean_obs = 0.0
    cdef double ss_res = 0.0
    cdef double ss_tot = 0.0
    cdef double diff
    cdef int i

    for i in range(N):
        mean_obs += observed[i]
    mean_obs /= N

    for i in range(N):
        diff    = observed[i] - predicted[i]
        ss_res += diff * diff
        diff    = observed[i] - mean_obs
        ss_tot += diff * diff

    if ss_tot == 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


# ============================================================================
# 5. Linear algebra helpers (no external BLAS – tiny fixed-size systems)
# ============================================================================

cdef int _solve_4x4(double A[4][4], double rhs[4], double sol[4]) nogil:
    """
    Solve 4×4 linear system Ax = rhs via Gaussian elimination
    with partial pivoting.  Modifies A and rhs in place.
    Returns 0 on success, -1 if the matrix is (near-)singular.
    """
    cdef int i, j, k, pivot_row
    cdef double max_val, temp, factor

    for k in range(4):
        # Find pivot row
        max_val   = fabs(A[k][k])
        pivot_row = k
        for i in range(k + 1, 4):
            if fabs(A[i][k]) > max_val:
                max_val   = fabs(A[i][k])
                pivot_row = i

        if max_val < 1e-14:
            return -1  # singular

        # Swap rows k <-> pivot_row
        if pivot_row != k:
            for j in range(4):
                temp         = A[k][j]
                A[k][j]      = A[pivot_row][j]
                A[pivot_row][j] = temp
            temp         = rhs[k]
            rhs[k]       = rhs[pivot_row]
            rhs[pivot_row] = temp

        # Eliminate column k below diagonal
        for i in range(k + 1, 4):
            factor = A[i][k] / A[k][k]
            for j in range(k, 4):
                A[i][j] -= factor * A[k][j]
            rhs[i] -= factor * rhs[k]

    # Back substitution
    for i in range(3, -1, -1):
        sol[i] = rhs[i]
        for j in range(i + 1, 4):
            sol[i] -= A[i][j] * sol[j]
        sol[i] /= A[i][i]

    return 0


cdef int _solve_3x3(double A[3][3], double rhs[3], double sol[3]) nogil:
    """
    Solve 3×3 linear system via Gaussian elimination with partial pivoting.
    Returns 0 on success, -1 if singular.
    """
    cdef int i, j, k, pivot_row
    cdef double max_val, temp, factor

    for k in range(3):
        max_val   = fabs(A[k][k])
        pivot_row = k
        for i in range(k + 1, 3):
            if fabs(A[i][k]) > max_val:
                max_val   = fabs(A[i][k])
                pivot_row = i

        if max_val < 1e-14:
            return -1

        if pivot_row != k:
            for j in range(3):
                temp            = A[k][j]
                A[k][j]         = A[pivot_row][j]
                A[pivot_row][j] = temp
            temp            = rhs[k]
            rhs[k]          = rhs[pivot_row]
            rhs[pivot_row]  = temp

        for i in range(k + 1, 3):
            factor = A[i][k] / A[k][k]
            for j in range(k, 3):
                A[i][j] -= factor * A[k][j]
            rhs[i] -= factor * rhs[k]

    for i in range(2, -1, -1):
        sol[i] = rhs[i]
        for j in range(i + 1, 3):
            sol[i] -= A[i][j] * sol[j]
        sol[i] /= A[i][i]

    return 0


# ============================================================================
# 6. Analytical Jacobian helpers
# ============================================================================

cdef inline void _hill_jacobian_row(
        double c, double ec50, double e_max, double e_basal, double n,
        double *J) nogil:
    """
    Fills J[0..3] with partial derivatives of the Hill equation at point c
    with respect to [ec50, e_max, e_basal, n].

    Hill: E = e_basal + (e_max - e_basal) * C^n / (EC50^n + C^n)

    Let cn  = C^n
        en  = EC50^n
        D   = en + cn   (denominator)
        frac = cn / D   (saturation fraction)

    ∂E/∂ec50   = -(e_max - e_basal) * n * ec50^(n-1) * cn / D²
    ∂E/∂e_max  = frac
    ∂E/∂e_basal = 1 - frac
    ∂E/∂n      = (e_max - e_basal) * cn * en * ln(c / ec50) / D²
                 (= 0 when c == ec50 or c == 0)

    NOTE: We compute the Jacobian of (prediction - observation), so for the
    Gauss-Newton normal equations J^T J δ = J^T r where r = expr - pred,
    we need -J (of pred w.r.t. params) to form J^T r.  We store the
    Jacobian of pred here; the caller negates appropriately.
    """
    cdef double cn, en, D, D2, frac
    cdef double ln_ratio

    if c <= 0.0 or ec50 <= 0.0 or n <= 0.0:
        J[0] = 0.0; J[1] = 0.0; J[2] = 1.0; J[3] = 0.0
        return

    cn   = c_pow(c,    n)
    en   = c_pow(ec50, n)
    D    = en + cn
    D2   = D * D
    frac = cn / D

    # ∂E/∂ec50
    J[0] = -(e_max - e_basal) * n * c_pow(ec50, n - 1.0) * cn / D2

    # ∂E/∂e_max
    J[1] = frac

    # ∂E/∂e_basal
    J[2] = 1.0 - frac

    # ∂E/∂n
    ln_ratio = c_log(c) - c_log(ec50)   # = ln(c/ec50)
    J[3] = (e_max - e_basal) * cn * en * ln_ratio / D2


cdef inline void _logistic_jacobian_row(
        double c, double ec50, double e_max, double e_basal,
        double *J) nogil:
    """
    Fills J[0..2] with partial derivatives of logistic_three_param at c.

    L: E = e_basal + (e_max - e_basal) * C / (EC50 + C)

    ∂E/∂ec50   = -(e_max - e_basal) * C / (EC50 + C)²
    ∂E/∂e_max  = C / (EC50 + C)
    ∂E/∂e_basal = 1 - C / (EC50 + C)
    """
    cdef double D, frac

    if ec50 <= 0.0:
        J[0] = 0.0; J[1] = 0.0; J[2] = 1.0
        return

    D    = ec50 + c
    frac = c / D

    J[0] = -(e_max - e_basal) * c / (D * D)
    J[1] = frac
    J[2] = 1.0 - frac


# ============================================================================
# 7. Levenberg-Marquardt optimizer (nogil – runs entirely in C)
# ============================================================================

cdef int _lm_hill_nogil(
        double *conc, double *expr, int N,
        double *params,          # [ec50, e_max, e_basal, n] – modified in place
        double *lb,              # lower bounds [4]
        double *ub,              # upper bounds [4]
        int    max_iter,
        double lam_init,
        double lam_factor,
        double grad_tol) nogil:
    """
    Levenberg-Marquardt for the 4-parameter Hill model.

    Algorithm per Marquardt (1963):
      1. Compute residuals r = expr - pred  and Jacobian J  (N×4)
      2. Form JtJ (4×4) and Jtr (4,)
      3. Solve (JtJ + λ·diag(JtJ)) δ = Jtr   [LM with relative damping]
      4. Trial params = clip(params + δ, lb, ub)
      5. If RSS_trial < RSS_current: accept, λ /= lam_factor
         Else: reject, λ *= lam_factor
      6. Convergence: max|Jtr| / N < grad_tol

    Returns  0 = converged / max_iter reached (check params)
            -1 = numerical failure (singular JtJ even with damping)
    """
    cdef double J[4]            # Jacobian row for one observation
    cdef double JtJ[4][4]       # normal-equation matrix
    cdef double Jtr[4]          # right-hand side: J^T r
    cdef double JtJ_lm[4][4]    # LM-modified JtJ
    cdef double delta[4]        # parameter update
    cdef double p_trial[4]      # trial parameters

    cdef double lam = lam_init
    cdef double rss_cur, rss_trial, pred, resid, max_grad
    cdef int i, j, k, iter_, status

    # ---- Compute initial RSS -----------------------------------------------
    rss_cur = 0.0
    for i in range(N):
        pred    = _hill_scalar(conc[i], params[0], params[1], params[2], params[3])
        resid   = expr[i] - pred
        rss_cur += resid * resid

    for iter_ in range(max_iter):

        # ---- Build J^T J and J^T r ----------------------------------------
        for j in range(4):
            Jtr[j] = 0.0
            for k in range(4):
                JtJ[j][k] = 0.0

        for i in range(N):
            pred  = _hill_scalar(conc[i], params[0], params[1], params[2], params[3])
            resid = expr[i] - pred
            _hill_jacobian_row(conc[i], params[0], params[1], params[2], params[3], J)
            for j in range(4):
                Jtr[j] += J[j] * resid    # J^T r  (r = expr - pred)
                for k in range(4):
                    JtJ[j][k] += J[j] * J[k]

        # ---- Check convergence (gradient test) ----------------------------
        max_grad = 0.0
        for j in range(4):
            if fabs(Jtr[j]) > max_grad:
                max_grad = fabs(Jtr[j])
        if max_grad / (N + 1.0) < grad_tol:
            break

        # ---- Try to solve LM system; increase λ if singular ---------------
        # We try at most 10 λ-increases before declaring failure
        for _ in range(10):
            # Build JtJ + λ·diag(JtJ)  [relative LM damping]
            for j in range(4):
                for k in range(4):
                    JtJ_lm[j][k] = JtJ[j][k]
                diag_j = JtJ[j][j]
                if diag_j < 1e-10:
                    diag_j = 1e-10        # protect against zero diagonal
                JtJ_lm[j][j] = JtJ[j][j] + lam * diag_j

            status = _solve_4x4(JtJ_lm, Jtr, delta)
            if status == 0:
                break
            lam *= lam_factor
        else:
            return -1   # could not solve even with large damping

        # ---- Evaluate trial params -----------------------------------------
        for j in range(4):
            p_trial[j] = params[j] + delta[j]
            if p_trial[j] < lb[j]:
                p_trial[j] = lb[j]
            elif p_trial[j] > ub[j]:
                p_trial[j] = ub[j]

        rss_trial = 0.0
        for i in range(N):
            pred      = _hill_scalar(conc[i], p_trial[0], p_trial[1],
                                     p_trial[2], p_trial[3])
            resid     = expr[i] - pred
            rss_trial += resid * resid

        # ---- Accept / reject -----------------------------------------------
        if rss_trial < rss_cur:
            for j in range(4):
                params[j] = p_trial[j]
            rss_cur = rss_trial
            lam /= lam_factor
            if lam < 1e-12:
                lam = 1e-12
        else:
            lam *= lam_factor
            if lam > 1e10:
                break   # diverged – keep current best

    return 0


cdef int _lm_logistic_nogil(
        double *conc, double *expr, int N,
        double *params,          # [ec50, e_max, e_basal] – modified in place
        double *lb,
        double *ub,
        int    max_iter,
        double lam_init,
        double lam_factor,
        double grad_tol) nogil:
    """
    Levenberg-Marquardt for the 3-parameter logistic model.
    Mirrors _lm_hill_nogil but for 3 parameters.
    """
    cdef double J[3]
    cdef double JtJ[3][3]
    cdef double Jtr[3]
    cdef double JtJ_lm[3][3]
    cdef double delta[3]
    cdef double p_trial[3]

    cdef double lam = lam_init
    cdef double rss_cur, rss_trial, pred, resid, max_grad, diag_j
    cdef int i, j, k, iter_, status, _

    rss_cur = 0.0
    for i in range(N):
        pred    = _logistic_scalar(conc[i], params[0], params[1], params[2])
        resid   = expr[i] - pred
        rss_cur += resid * resid

    for iter_ in range(max_iter):
        for j in range(3):
            Jtr[j] = 0.0
            for k in range(3):
                JtJ[j][k] = 0.0

        for i in range(N):
            pred  = _logistic_scalar(conc[i], params[0], params[1], params[2])
            resid = expr[i] - pred
            _logistic_jacobian_row(conc[i], params[0], params[1], params[2], J)
            for j in range(3):
                Jtr[j] += J[j] * resid
                for k in range(3):
                    JtJ[j][k] += J[j] * J[k]

        max_grad = 0.0
        for j in range(3):
            if fabs(Jtr[j]) > max_grad:
                max_grad = fabs(Jtr[j])
        if max_grad / (N + 1.0) < grad_tol:
            break

        for _ in range(10):
            for j in range(3):
                for k in range(3):
                    JtJ_lm[j][k] = JtJ[j][k]
                diag_j = JtJ[j][j]
                if diag_j < 1e-10:
                    diag_j = 1e-10
                JtJ_lm[j][j] = JtJ[j][j] + lam * diag_j

            status = _solve_3x3(JtJ_lm, Jtr, delta)
            if status == 0:
                break
            lam *= lam_factor
        else:
            return -1

        for j in range(3):
            p_trial[j] = params[j] + delta[j]
            if p_trial[j] < lb[j]:
                p_trial[j] = lb[j]
            elif p_trial[j] > ub[j]:
                p_trial[j] = ub[j]

        rss_trial = 0.0
        for i in range(N):
            pred      = _logistic_scalar(conc[i], p_trial[0], p_trial[1], p_trial[2])
            resid     = expr[i] - pred
            rss_trial += resid * resid

        if rss_trial < rss_cur:
            for j in range(3):
                params[j] = p_trial[j]
            rss_cur = rss_trial
            lam /= lam_factor
            if lam < 1e-12:
                lam = 1e-12
        else:
            lam *= lam_factor
            if lam > 1e10:
                break

    return 0


# ============================================================================
# 8. Python-accessible wrappers for the LM optimizers (testing / main fit)
# ============================================================================

def lm_hill_fit(np.ndarray[DTYPE_t, ndim=1] concentrations,
                np.ndarray[DTYPE_t, ndim=1] expressions,
                np.ndarray[DTYPE_t, ndim=1] initial_params,  # [ec50, e_max, e_basal, n]
                np.ndarray[DTYPE_t, ndim=1] lower_bounds,    # [4]
                np.ndarray[DTYPE_t, ndim=1] upper_bounds,    # [4]
                int max_iter = 200,
                double lam_init = 1e-3,
                double lam_factor = 10.0,
                double grad_tol = 1e-8):
    """
    Python wrapper: Levenberg-Marquardt fit for Hill model.
    Returns fitted (4,) parameter array.
    Raises RuntimeError on numerical failure.
    """
    cdef int N = concentrations.shape[0]
    cdef np.ndarray[DTYPE_t, ndim=1] params = initial_params.copy()
    cdef double[4] lb, ub

    for i in range(4):
        lb[i] = lower_bounds[i]
        ub[i] = upper_bounds[i]
        # Clip initial params to bounds
        if params[i] < lb[i]:
            params[i] = lb[i]
        elif params[i] > ub[i]:
            params[i] = ub[i]

    cdef int status = _lm_hill_nogil(
        <double*>concentrations.data,
        <double*>expressions.data,
        N,
        <double*>params.data,
        lb, ub,
        max_iter, lam_init, lam_factor, grad_tol)

    if status != 0:
        raise RuntimeError("LM Hill fit: singular normal equations")

    return params


def lm_logistic_fit(np.ndarray[DTYPE_t, ndim=1] concentrations,
                    np.ndarray[DTYPE_t, ndim=1] expressions,
                    np.ndarray[DTYPE_t, ndim=1] initial_params,  # [ec50, e_max, e_basal]
                    np.ndarray[DTYPE_t, ndim=1] lower_bounds,    # [3]
                    np.ndarray[DTYPE_t, ndim=1] upper_bounds,    # [3]
                    int max_iter = 200,
                    double lam_init = 1e-3,
                    double lam_factor = 10.0,
                    double grad_tol = 1e-8):
    """
    Python wrapper: Levenberg-Marquardt fit for logistic model.
    Returns fitted (3,) parameter array.
    """
    cdef int N = concentrations.shape[0]
    cdef np.ndarray[DTYPE_t, ndim=1] params = initial_params.copy()
    cdef double[3] lb, ub

    for i in range(3):
        lb[i] = lower_bounds[i]
        ub[i] = upper_bounds[i]
        if params[i] < lb[i]:
            params[i] = lb[i]
        elif params[i] > ub[i]:
            params[i] = ub[i]

    cdef int status = _lm_logistic_nogil(
        <double*>concentrations.data,
        <double*>expressions.data,
        N,
        <double*>params.data,
        lb, ub,
        max_iter, lam_init, lam_factor, grad_tol)

    if status != 0:
        raise RuntimeError("LM Logistic fit: singular normal equations")

    return params


# ============================================================================
# 9. Bootstrap loops using the native LM optimizer
# ============================================================================

def bootstrap_hill_cy(
        np.ndarray[DTYPE_t, ndim=1] concentrations,
        np.ndarray[DTYPE_t, ndim=1] expressions,
        np.ndarray[DTYPE_t, ndim=1] initial_params,   # best-fit [ec50, e_max, e_basal, n]
        np.ndarray[DTYPE_t, ndim=1] lower_bounds,     # [4]
        np.ndarray[DTYPE_t, ndim=1] upper_bounds,     # [4]
        int n_boot  = 200,
        int lm_iter = 50,
        unsigned int seed = 42):
    """
    Full bootstrap loop for the Hill model using the native Cython LM optimizer.

    Each resample:
      1. Draw N indices with replacement (xorshift32 RNG, no GIL)
      2. Run _lm_hill_nogil from the main-fit starting point
         (resamples near the original solution → converges in ~5-15 iter)
      3. Store fitted parameters in output array

    Parameters
    ----------
    concentrations : (N,) float64
    expressions    : (N,) float64
    initial_params : (4,) float64 – best-fit params (starting point per resample)
    lower_bounds   : (4,) float64
    upper_bounds   : (4,) float64
    n_boot         : int – number of bootstrap resamples (default 200)
    lm_iter        : int – max LM iterations per resample (50 is ample)
    seed           : unsigned int – RNG seed for reproducibility

    Returns
    -------
    param_boots : (n_boot, 4) float64
                  Rows for failed resamples contain NaN.
    """
    cdef int N = concentrations.shape[0]
    cdef np.ndarray[DTYPE_t, ndim=2] param_boots = np.full(
        (n_boot, 4), np.nan, dtype=DTYPE)

    cdef double[4] lb, ub, params_boot
    cdef int b, i, idx, status

    for i in range(4):
        lb[i] = lower_bounds[i]
        ub[i] = upper_bounds[i]

    # Per-resample working arrays (allocated once outside the loop)
    cdef np.ndarray[DTYPE_t, ndim=1] c_boot = np.empty(N, dtype=DTYPE)
    cdef np.ndarray[DTYPE_t, ndim=1] e_boot = np.empty(N, dtype=DTYPE)

    # xorshift32 RNG – fast, no GIL requirement
    cdef unsigned int x = seed if seed != 0 else 12345

    for b in range(n_boot):
        # --- Draw bootstrap sample ------------------------------------------
        for i in range(N):
            x ^= x << 13
            x ^= x >> 17
            x ^= x << 5
            idx        = x % N
            c_boot[i]  = concentrations[idx]
            e_boot[i]  = expressions[idx]

        # --- Initialize from best-fit params --------------------------------
        for i in range(4):
            params_boot[i] = initial_params[i]
            # Clip to bounds (best-fit should already be in bounds, but be safe)
            if params_boot[i] < lb[i]:
                params_boot[i] = lb[i]
            elif params_boot[i] > ub[i]:
                params_boot[i] = ub[i]

        # --- Run LM ---------------------------------------------------------
        status = _lm_hill_nogil(
            <double*>c_boot.data,
            <double*>e_boot.data,
            N,
            params_boot,
            lb, ub,
            lm_iter,
            1e-3,    # lam_init
            10.0,    # lam_factor
            1e-8)    # grad_tol

        if status == 0:
            for i in range(4):
                param_boots[b, i] = params_boot[i]
        # else: row remains NaN

    return param_boots


def bootstrap_logistic_cy(
        np.ndarray[DTYPE_t, ndim=1] concentrations,
        np.ndarray[DTYPE_t, ndim=1] expressions,
        np.ndarray[DTYPE_t, ndim=1] initial_params,   # [ec50, e_max, e_basal]
        np.ndarray[DTYPE_t, ndim=1] lower_bounds,     # [3]
        np.ndarray[DTYPE_t, ndim=1] upper_bounds,     # [3]
        int n_boot  = 200,
        int lm_iter = 50,
        unsigned int seed = 42):
    """
    Full bootstrap loop for the 3-parameter logistic model.
    Mirrors bootstrap_hill_cy.

    Returns
    -------
    param_boots : (n_boot, 3) float64
    """
    cdef int N = concentrations.shape[0]
    cdef np.ndarray[DTYPE_t, ndim=2] param_boots = np.full(
        (n_boot, 3), np.nan, dtype=DTYPE)

    cdef double[3] lb, ub, params_boot
    cdef int b, i, idx, status

    for i in range(3):
        lb[i] = lower_bounds[i]
        ub[i] = upper_bounds[i]

    cdef np.ndarray[DTYPE_t, ndim=1] c_boot = np.empty(N, dtype=DTYPE)
    cdef np.ndarray[DTYPE_t, ndim=1] e_boot = np.empty(N, dtype=DTYPE)

    cdef unsigned int x = seed if seed != 0 else 12345

    for b in range(n_boot):
        for i in range(N):
            x ^= x << 13
            x ^= x >> 17
            x ^= x << 5
            idx       = x % N
            c_boot[i] = concentrations[idx]
            e_boot[i] = expressions[idx]

        for i in range(3):
            params_boot[i] = initial_params[i]
            if params_boot[i] < lb[i]:
                params_boot[i] = lb[i]
            elif params_boot[i] > ub[i]:
                params_boot[i] = ub[i]

        status = _lm_logistic_nogil(
            <double*>c_boot.data,
            <double*>e_boot.data,
            N,
            params_boot,
            lb, ub,
            lm_iter,
            1e-3, 10.0, 1e-8)

        if status == 0:
            for i in range(3):
                param_boots[b, i] = params_boot[i]

    return param_boots


# ============================================================================
# 10. Bootstrap SE from param_boots array (unchanged from v1)
# ============================================================================

def bootstrap_se(np.ndarray[DTYPE_t, ndim=2] param_boots):
    """
    Compute per-parameter standard deviations from bootstrap samples,
    ignoring NaN rows.

    Parameters
    ----------
    param_boots : (n_boot, n_params) float64

    Returns
    -------
    se : (n_params,) float64
    """
    return np.nanstd(param_boots, axis=0)
