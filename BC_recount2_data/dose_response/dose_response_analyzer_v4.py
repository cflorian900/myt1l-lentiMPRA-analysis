#!/usr/bin/env python3
"""
Dose-Response Modeling for MPRA Data: Continuous MYT1L Concentration Analysis

This module implements dose-response modeling to analyze MPRA element expression
as a function of continuous MYT1L concentration, enabling proper comparison
between genotypes (WT, H542R, G527R) across non-matched fluorescence bins.

Key Features:
-------------
1. Multiple dose-response models (Hill, linear, logistic)
2. Statistical comparison of dose-response parameters between genotypes
3. Replicate-aware fitting with confidence intervals
4. Integration with thermodynamic modeling framework
5. Comprehensive visualization utilities
6. Support for both FACS fluorescence and protein quantification concentration inputs

Concentration Source Modes:
----------------------------
concentration_source='facs'  (default, original behavior)
    - Input: FACS mean fluorescence intensities (range ~1,000–1,000,000 AFU)
    - Linear model: log10(conc + 1) transform (effectively log10 at these scales)
    - Visualization: log x-axis, logspace curve generation
    - EC50 bounds: hard floor at 0.1 (appropriate for large fluorescence values)

concentration_source='egfp_proxy'
    - Input: EGFP/β-actin ratios from capillary immunoassay (range ~0.003–3.0 AFU)
    - Linear model: log10(conc) without offset (preserves full dynamic range)
    - Visualization: linear x-axis, linspace curve generation (bins are near-linearly
      spaced in protein quant space; log axis misrepresents the uniform increments)
    - EC50 bounds: data-adaptive floor (conc_min * 0.01), no hard minimum

concentration_source='myt1l_isotonic'
    - Input: Isotonic-corrected MYT1L/β-actin ratios (range ~0.4–27 AFU)
    - Same fitting/visualization logic as 'egfp_proxy'
    - EC50 interpretation: directly in MYT1L/β-actin units

Mathematical Foundation:
-----------------------
Hill Equation: E = E_basal + (E_max - E_basal) * [MYT1L]^n / (EC50^n + [MYT1L]^n)
- EC50: Concentration at half-maximal response (affinity)
- E_max: Maximum expression (activity)
- n: Hill coefficient (cooperativity)
- E_basal: Baseline expression (low [MYT1L])

Author: Doc Lab Analysis Pipeline
Date: 2026-02-14
Version: 2.0  (added protein quantification concentration source support)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
from scipy.optimize import curve_fit, differential_evolution
from scipy import stats
from scipy.stats import false_discovery_control
import warnings
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import concurrent.futures
from pathlib import Path
import platform
import sys

# Suppress convergence warnings for cleaner output
warnings.filterwarnings('ignore', category=RuntimeWarning)

# Platform detection for Windows multiprocessing issues
IS_WINDOWS = platform.system() == 'Windows'


@dataclass
class DoseResponseParams:
    """Container for dose-response fitting parameters."""
    ec50: float
    ec50_se: float  # Standard error
    e_max: float
    e_max_se: float
    e_basal: float
    e_basal_se: float
    hill_coef: float
    hill_coef_se: float
    r_squared: float
    aic: float
    bic: float
    converged: bool
    fit_type: str  # 'hill', 'linear', 'logistic'
    fit_in_log: bool = False


@dataclass
class ComparativeResults:
    """Container for genotype comparison results."""
    element_id: str
    wt_params: DoseResponseParams
    mutant_params: DoseResponseParams
    wt_is_activator: bool  # True if WT shows activation, False if repression
    mutant_is_activator: bool  # True if mutant shows activation, False if repression
    ec50_fold_change: float
    ec50_pvalue: float
    emax_fold_change: float  # Now: fold-change of effect SIZE (always positive)
    emax_pvalue: float
    hill_diff: float
    hill_pvalue: float
    classification: str  # 'affinity_shift', 'activity_shift', 'combined', 'no_change'


class DoseResponseAnalyzer:
    """
    Analyze MPRA expression data as continuous dose-response curves.
    
    This class handles:
    1. Loading expression and fluorescence intensity data
    2. Fitting dose-response curves for each element × genotype
    3. Statistical comparison of parameters between genotypes
    4. Visualization and result export
    """
    
    def __init__(self, 
                 fluorescence_data_path: str,
                 expression_data_paths: Dict[str, str],
                 min_replicates: int = 2,
                 fit_method: str = 'hill',
                 use_robust_fitting: bool = True,
                 concentration_source: str = 'myt1l_raw',
                 fit_in_log: bool = False):
        """
        Initialize dose-response analyzer.
        
        Parameters
        ----------
        fluorescence_data_path : str
            Path to concentration data CSV.
            For 'facs': FACSdata.csv with FACS mean fluorescence intensities.
            For 'egfp_proxy' or 'myt1l_isotonic': protein_concentrations_for_dose_response.csv
            generated by jess_analysis_multiGenotype.py.
            All sources share the same column format:
              MYT1L (genotype), analysis_pipeline_condition, mean (concentration value).
        expression_data_paths : dict
            Dictionary mapping genotype names to expression CSV paths
            Example: {'WT': 'WT_elementExpDF_zscore.csv',
                     'H542R': 'H542R_elementExpDF_zscore.csv'}
        min_replicates : int, default=2
            Minimum number of replicates required for fitting
        fit_method : str, default='hill'
            Default dose-response model ('hill', 'linear', 'logistic')
        use_robust_fitting : bool, default=True
            Use global optimization for robust parameter estimation
        concentration_source : str, default='myt1l_raw'
            Source of concentration data. Controls fitting transforms and
            visualization scale. Options:
              'facs'           - FACS mean fluorescence (range ~1,000–1,000,000)
              'egfp_proxy'     - EGFP/β-actin ratio from capillary immunoassay (~0.003–3)
              'myt1l_isotonic' - Isotonic MYT1L/β-actin ratio (~0.4–27)
        """
        print("="*80)
        print("DOSE-RESPONSE ANALYZER: Continuous MYT1L Concentration Analysis")
        print("="*80)
        
        self.fluorescence_data_path = fluorescence_data_path
        self.expression_data_paths = expression_data_paths
        self.min_replicates = min_replicates
        self.fit_method = fit_method
        self.use_robust_fitting = use_robust_fitting
        self.fit_in_log = fit_in_log
        
        # Validate and configure concentration source mode
        _valid_sources = ('facs', 'egfp_proxy', 'myt1l_isotonic', 'myt1l_raw')
        if concentration_source not in _valid_sources:
            raise ValueError(
                f"concentration_source must be one of {_valid_sources}, "
                f"got '{concentration_source}'"
            )
        self.concentration_source = concentration_source
        self._configure_concentration_mode()
        
        # Load data
        self._load_fluorescence_data()
        self._load_expression_data()
        self._prepare_dose_response_data()
        
        # Results storage
        self.fitted_params = {}  # genotype -> element_id -> DoseResponseParams
        self.comparative_results = []  # List of ComparativeResults

    def _configure_concentration_mode(self):
        """
        Set mode-specific attributes that govern fitting transforms and
        visualization choices based on concentration_source.
        
        Attributes set
        --------------
        self.conc_label : str
            X-axis label for plots
        self.conc_units : str
            Short units string (used in parameter export / reporting)
        self.use_log_xscale : bool
            True  → log x-axis + logspace curve generation (FACS)
            False → linear x-axis + linspace curve generation (protein quant)
        self.linear_transform : str
            'log10_offset' → log10(conc + 1)   used for FACS (large values,
                             +1 has negligible effect but guards against 0)
            'log10'        → log10(conc)        used for protein quant (small
                             values; +1 offset destroys dynamic range)
        self.ec50_hard_floor : float or None
            Minimum EC50 lower bound.  None means use data-adaptive floor only.
        """
        if self.concentration_source == 'facs':
            self.conc_label  = 'MYT1L Concentration (mean FACS fluorescence, AFU)'
            self.conc_units  = 'AFU (FACS)'
            self.use_log_xscale    = True
            self.linear_transform  = 'log10_offset'
            self.ec50_hard_floor   = 0.1  # Safe floor for large FACS values

        elif self.concentration_source == 'egfp_proxy':
            self.conc_label  = 'MYT1L Concentration (EGFP/β-actin, AFU ratio)'
            self.conc_units  = 'EGFP/Bactin ratio'
            self.use_log_xscale    = False  # Bins near-linearly spaced; log misrepresents
            self.linear_transform  = 'log10'
            self.ec50_hard_floor   = None  # Data-adaptive floor; no hard minimum

        elif self.concentration_source == 'myt1l_isotonic':
            self.conc_label  = 'MYT1L Concentration (MYT1L/β-actin isotonic, AFU ratio)'
            self.conc_units  = 'MYT1L/Bactin ratio (isotonic)'
            self.use_log_xscale    = False
            self.linear_transform  = 'log10'
            self.ec50_hard_floor   = None

        elif self.concentration_source == 'myt1l_raw':
            self.conc_label  = 'MYT1L Concentration (MYT1L/β-actin, AFU ratio)'
            self.conc_units  = 'MYT1L/Bactin ratio'
            self.use_log_xscale    = False  # Bins near-linearly spaced; log misrepresents
            self.linear_transform  = 'log10'
            self.ec50_hard_floor   = None  # Data-adaptive floor; no hard minimum

        print(f"\n  Concentration source : {self.concentration_source}")
        print(f"  X-axis scale         : {'log' if self.use_log_xscale else 'linear'}")
        print(f"  Linear model transform: {self.linear_transform}")
        print(f"  Fit in log-concentration : {self.fit_in_log}"
          + (" (zeros excluded; EC50 reported as log10-EC50)" if self.fit_in_log else ""))
        
    def _load_fluorescence_data(self):
        """Load and parse concentration data (FACS fluorescence or protein quant ratios)."""
        source_display = {
            'facs':           'FACS fluorescence intensity',
            'egfp_proxy':     'EGFP/β-actin protein quantification',
            'myt1l_isotonic': 'MYT1L/β-actin isotonic protein quantification',
            'myt1l_raw':      'MYT1L/β-actin raw protein quantification',
        }
        print(f"\nLoading {source_display[self.concentration_source]} data...")
        
        self.facs_df = pd.read_csv(self.fluorescence_data_path)
        print(f"  Loaded {len(self.facs_df)} condition × genotype entries")
        
        # Create lookup dictionary: (genotype, condition) -> mean_intensity
        self.intensity_map = {}
        for _, row in self.facs_df.iterrows():
            key = (row['MYT1L'], row['analysis_pipeline_condition'])
            self.intensity_map[key] = row['mean']
        
        # Print concentration ranges for each genotype
        print(f"\n  MYT1L concentration ranges ({self.conc_units}):")
        for genotype in self.facs_df['MYT1L'].unique():
            geno_data = self.facs_df[self.facs_df['MYT1L'] == genotype]
            min_int = geno_data['mean'].min()
            max_int = geno_data['mean'].max()
            print(f"    {genotype}: {min_int:.4g} - {max_int:.4g}")
            
    def _load_expression_data(self):
        """Load expression data for all genotypes."""
        print("\nLoading expression data...")
        
        self.expression_data = {}
        for genotype, path in self.expression_data_paths.items():
            df = pd.read_csv(path, index_col=0)
            self.expression_data[genotype] = df
            print(f"  {genotype}: {df.shape[0]} elements × {df.shape[1]} samples")
            
    def _prepare_dose_response_data(self):
        """
        Prepare data for dose-response fitting.
        
        Creates long-format dataframes with (element, [MYT1L], expression, replicate)
        for each genotype.
        """
        print("\nPreparing dose-response datasets...")
        
        self.dose_response_data = {}
        
        for genotype, expr_df in self.expression_data.items():
            print(f"\n  Processing {genotype}...")
            
            # Parse column names to extract conditions and replicates
            # Expected formats: 'bin1-1_rep1', 'bin2-3_Rep4', 'RFP_rep2'
            condition_map = {}  # column_name -> (condition, replicate)
            
            for col in expr_df.columns:
                if '_' in col:
                    parts = col.split('_')
                    condition = parts[0]
                    replicate = parts[1]
                    condition_map[col] = (condition, replicate)
            
            # Build long-format dataframe
            records = []
            
            for element_id in expr_df.index:
                # Skip shuffled controls
                # if '_shuffled' in element_id:
                #     continue
                    
                for col, (condition, replicate) in condition_map.items():
                    # Get MYT1L concentration for this condition
                    intensity_key = (genotype, condition)
                    
                    if intensity_key not in self.intensity_map:
                        continue
                    
                    myt1l_conc = self.intensity_map[intensity_key]
                    expression = expr_df.loc[element_id, col]
                    
                    records.append({
                        'element_id': element_id,
                        'myt1l_concentration': myt1l_conc,
                        'expression': expression,
                        'condition': condition,
                        'replicate': replicate,
                        'genotype': genotype
                    })
            
            df_long = pd.DataFrame(records)
            self.dose_response_data[genotype] = df_long
            
            # Print summary statistics
            n_elements = df_long['element_id'].nunique()
            n_conditions = df_long['condition'].nunique()
            n_replicates = df_long['replicate'].nunique()
            n_datapoints = len(df_long)
            
            print(f"    Elements: {n_elements}")
            print(f"    Conditions: {n_conditions}")
            print(f"    Replicates: {n_replicates}")
            print(f"    Total datapoints: {n_datapoints}")
    
    # ==================== DOSE-RESPONSE MODEL DEFINITIONS ====================
    
    @staticmethod
    def hill_equation(concentration, ec50, e_max, e_basal, n):
        """
        Four-parameter Hill equation (sigmoidal dose-response).
        
        Parameters
        ----------
        concentration : array-like
            MYT1L concentration ([MYT1L])
        ec50 : float
            Concentration at half-maximal response
        e_max : float
            Maximum expression level
        e_basal : float
            Basal expression at low concentration
        n : float
            Hill coefficient (cooperativity)
            
        Returns
        -------
        expression : array-like
            Predicted expression values
            
        Notes
        -----
        This is the standard four-parameter logistic (4PL) model.
        - n > 1: Positive cooperativity (steep response)
        - n = 1: Non-cooperative binding
        - n < 1: Negative cooperativity (shallow response)
        """
        conc_n = np.power(concentration, n)
        ec50_n = np.power(ec50, n)
        return e_basal + (e_max - e_basal) * conc_n / (ec50_n + conc_n)
    
    @staticmethod
    def linear_log_dose(log_concentration, slope, intercept):
        """
        Linear relationship with log-transformed concentration.
        
        E = slope * log([MYT1L]) + intercept
        
        Parameters
        ----------
        log_concentration : array-like
            Log10-transformed MYT1L concentration
        slope : float
            Sensitivity to MYT1L (dose-response slope)
        intercept : float
            Baseline expression (extrapolated to [MYT1L] = 1)
            
        Returns
        -------
        expression : array-like
            Predicted expression values
            
        Notes
        -----
        Appropriate when:
        - Working in subsaturating concentration range
        - Saturation not observed in data
        - Simpler model preferred for interpretability
        """
        return slope * log_concentration + intercept
    
    @staticmethod
    def logistic_three_param(concentration, ec50, e_max, e_basal):
        """
        Three-parameter logistic (constrains Hill coefficient to 1).
        
        Parameters
        ----------
        concentration : array-like
            MYT1L concentration
        ec50 : float
            Concentration at half-maximal response
        e_max : float
            Maximum expression
        e_basal : float
            Basal expression
            
        Returns
        -------
        expression : array-like
            Predicted expression values
            
        Notes
        -----
        Assumes non-cooperative binding (n = 1).
        Use when cooperativity is not expected or data insufficient
        to estimate Hill coefficient reliably.
        """
        return e_basal + (e_max - e_basal) * concentration / (ec50 + concentration)
    
    # ==================== FITTING ROUTINES ====================
    
    def fit_element_dose_response(self,
                                   element_id: str,
                                   genotype: str,
                                   model: str = 'hill',
                                   bootstrap_n: int = 100) -> Optional[DoseResponseParams]:
        """
        Fit dose-response curve for a single element in one genotype.
        
        Parameters
        ----------
        element_id : str
            Element identifier
        genotype : str
            Genotype name (e.g., 'WT', 'H542R')
        model : str, default='hill'
            Model type: 'hill', 'linear', 'logistic'
        bootstrap_n : int, default=100
            Number of bootstrap iterations for confidence intervals
            
        Returns
        -------
        DoseResponseParams or None
            Fitted parameters with standard errors, or None if fitting failed
            
        Notes
        -----
        Uses robust global optimization (differential_evolution) if
        use_robust_fitting=True, otherwise uses curve_fit with good initial guesses.
        
        Bootstrap resampling estimates parameter uncertainty by:
        1. Resampling (concentration, expression) pairs with replacement
        2. Refitting model to each bootstrap sample
        3. Computing standard deviation of parameter estimates
        """
        # Extract data for this element
        df = self.dose_response_data[genotype]
        element_data = df[df['element_id'] == element_id].copy()
        
        if len(element_data) < self.min_replicates:
            return None
        
        # Extract concentration and expression arrays
        concentrations = element_data['myt1l_concentration'].values
        expressions = element_data['expression'].values
        
        # Remove any NaN values
        valid_mask = ~(np.isnan(concentrations) | np.isnan(expressions))
        concentrations = concentrations[valid_mask]
        expressions = expressions[valid_mask]
        
        if len(concentrations) < self.min_replicates:
            return None
        
        # ── Optional log-concentration transform ──────────────────────────────
        # When fit_in_log=True, zeros (RFP / c=0 condition) are dropped and
        # concentrations are log10-transformed before the Hill/logistic fit.
        # EC50 in the returned DoseResponseParams is then log10-EC50.
        # The linear model handles its own log transform internally; skip here.
        if self.fit_in_log and model in ('hill', 'logistic'):
            pos_mask = concentrations > 0
            if pos_mask.sum() < self.min_replicates:
                return None
            concentrations = np.log10(concentrations[pos_mask])
            expressions    = expressions[pos_mask]
        # ─────────────────────────────────────────────────────────────────────

        # Fit based on model type
        try:
            if model == 'hill':
                params, cov, r2, aic, bic = self._fit_hill_model(
                    concentrations, expressions
                )
                
                # Bootstrap for confidence intervals
                param_boots = []
                for _ in range(bootstrap_n):
                    idx = np.random.choice(len(concentrations), 
                                          size=len(concentrations), 
                                          replace=True)
                    c_boot = concentrations[idx]
                    e_boot = expressions[idx]
                    
                    try:
                        p_boot, _, _, _, _ = self._fit_hill_model(c_boot, e_boot)
                        param_boots.append(p_boot)
                    except:
                        continue
                
                if len(param_boots) > 10:
                    param_boots = np.array(param_boots)
                    param_se = np.std(param_boots, axis=0)
                else:
                    # Fallback to covariance-based SE
                    if cov is not None:
                        param_se = np.sqrt(np.diag(cov))
                    else:
                        param_se = np.array([np.nan] * 4)
                
                return DoseResponseParams(
                    ec50=params[0],
                    ec50_se=param_se[0],
                    e_max=params[1],
                    e_max_se=param_se[1],
                    e_basal=params[2],
                    e_basal_se=param_se[2],
                    hill_coef=params[3],
                    hill_coef_se=param_se[3],
                    r_squared=r2,
                    aic=aic,
                    bic=bic,
                    converged=True,
                    fit_type='hill',
                    fit_in_log=self.fit_in_log
                )
                
            elif model == 'linear':
                params, cov, r2, aic, bic = self._fit_linear_model(
                    concentrations, expressions
                )
                
                # Bootstrap
                param_boots = []
                for _ in range(bootstrap_n):
                    idx = np.random.choice(len(concentrations), 
                                          size=len(concentrations), 
                                          replace=True)
                    c_boot = concentrations[idx]
                    e_boot = expressions[idx]
                    
                    try:
                        p_boot, _, _, _, _ = self._fit_linear_model(c_boot, e_boot)
                        param_boots.append(p_boot)
                    except:
                        continue
                
                if len(param_boots) > 10:
                    param_boots = np.array(param_boots)
                    param_se = np.std(param_boots, axis=0)
                else:
                    if cov is not None:
                        param_se = np.sqrt(np.diag(cov))
                    else:
                        param_se = np.array([np.nan] * 2)
                
                return DoseResponseParams(
                    ec50=np.nan,  # Not defined for linear model
                    ec50_se=np.nan,
                    e_max=np.nan,  # Estimated from extrapolation if needed
                    e_max_se=np.nan,
                    e_basal=params[1],  # Intercept
                    e_basal_se=param_se[1],
                    hill_coef=params[0],  # Store slope here
                    hill_coef_se=param_se[0],
                    r_squared=r2,
                    aic=aic,
                    bic=bic,
                    converged=True,
                    fit_type='linear',
                    fit_in_log=self.fit_in_log
                )
                
            elif model == 'logistic':
                params, cov, r2, aic, bic = self._fit_logistic_model(
                    concentrations, expressions
                )
                
                # Bootstrap
                param_boots = []
                for _ in range(bootstrap_n):
                    idx = np.random.choice(len(concentrations), 
                                          size=len(concentrations), 
                                          replace=True)
                    c_boot = concentrations[idx]
                    e_boot = expressions[idx]
                    
                    try:
                        p_boot, _, _, _, _ = self._fit_logistic_model(c_boot, e_boot)
                        param_boots.append(p_boot)
                    except:
                        continue
                
                if len(param_boots) > 10:
                    param_boots = np.array(param_boots)
                    param_se = np.std(param_boots, axis=0)
                else:
                    if cov is not None:
                        param_se = np.sqrt(np.diag(cov))
                    else:
                        param_se = np.array([np.nan] * 3)
                
                return DoseResponseParams(
                    ec50=params[0],
                    ec50_se=param_se[0],
                    e_max=params[1],
                    e_max_se=param_se[1],
                    e_basal=params[2],
                    e_basal_se=param_se[2],
                    hill_coef=1.0,  # Fixed
                    hill_coef_se=0.0,
                    r_squared=r2,
                    aic=aic,
                    bic=bic,
                    converged=True,
                    fit_type='logistic',
                    fit_in_log=self.fit_in_log
                )
                
        except Exception as e:
            print(f"Warning: Fitting failed for {element_id} ({genotype}): {e}")
            return None
    
    def _fit_hill_model(self, 
                        concentrations: np.ndarray, 
                        expressions: np.ndarray) -> Tuple:
        """
        Fit four-parameter Hill equation.
        
        Returns
        -------
        params : array
            [ec50, e_max, e_basal, hill_coef]
        cov : array or None
            Covariance matrix
        r_squared : float
            R² goodness of fit
        aic : float
            Akaike Information Criterion
        bic : float
            Bayesian Information Criterion
        """
        # Calculate robust initial guesses and bounds
        e_min = np.min(expressions)
        e_max = np.max(expressions)
        e_mean = np.mean(expressions)
        e_range = e_max - e_min
        
        # Detect if response is flat (no dose-dependence)
        if e_range < 0.1:  # Very flat response
            # Expand range artificially for fitting
            e_min_bound = e_mean - 1.0
            e_max_bound = e_mean + 1.0
        else:
            # Use data range with padding
            e_min_bound = e_min - 0.5 * abs(e_range)
            e_max_bound = e_max + 0.5 * abs(e_range)
        
        # Initial guesses
        ec50_guess = np.median(concentrations)
        n_guess = 1.0
        
        # For E_max and E_basal, use values that make sense for both activation and repression
        if e_max > e_min + 0.1:  # Likely activation or dose-dependent
            e_max_guess = e_max
            e_basal_guess = e_min
        else:  # Flat or unclear
            e_max_guess = e_mean + 0.5 * abs(e_range)
            e_basal_guess = e_mean - 0.5 * abs(e_range)
        
        initial_guess = [ec50_guess, e_max_guess, e_basal_guess, n_guess]
        
        # ROBUST bounds calculation that works for activation AND repression
        conc_min = np.min(concentrations)
        conc_max = np.max(concentrations)
        
        # EC50 bounds: must be positive.
        # For FACS (large values), a hard floor of 0.1 is safe.
        # For protein quant (small ratios, e.g. 0.003–2.73), a hard floor of 0.1
        # would clip above multiple actual concentration values, preventing correct
        # fitting.  Use a data-adaptive floor instead: 1% of the minimum observed
        # non-zero concentration, with a tiny absolute guard against numerical zero.
        # conc_min_pos = conc_min if conc_min > 0 else np.min(concentrations[concentrations > 0])
        # ec50_adaptive_lower = max(conc_min_pos * 0.01, 1e-9)
        # if self.ec50_hard_floor is not None:
        #     ec50_lower = max(self.ec50_hard_floor, ec50_adaptive_lower)
        # else:
        #     ec50_lower = ec50_adaptive_lower
        # # ec50_upper = conc_max * 100  # Up to 100× max concentration
        # ec50_upper = conc_max * 20 # 20x seems more reasonable

        # EC50 bounds
        # When fit_in_log=True the concentrations are already log10-transformed,
        # so EC50 is log10-EC50.  Use additive (log-unit) slack instead of
        # multiplicative slack; hard floors based on raw values are meaningless here.
        if self.fit_in_log:
            log_slack = 1.5   # allow EC50 up to 1.5 log-units outside observed range
            ec50_lower = conc_min - log_slack
            ec50_upper = conc_max + log_slack
        else:
            conc_min_pos = conc_min if conc_min > 0 else np.min(concentrations[concentrations > 0])
            ec50_adaptive_lower = max(conc_min_pos * 0.01, 1e-9)
            if self.ec50_hard_floor is not None:
                ec50_lower = max(self.ec50_hard_floor, ec50_adaptive_lower)
            else:
                ec50_lower = ec50_adaptive_lower
            ec50_upper = conc_max * 20

        # E_max and E_basal bounds: allow full range in either direction
        # Key: Ensure lower < upper regardless of sign
        emax_lower = min(e_min_bound, e_max_bound) - abs(e_range)
        emax_upper = max(e_min_bound, e_max_bound) + abs(e_range)
        
        ebasal_lower = min(e_min_bound, e_max_bound) - abs(e_range)
        ebasal_upper = max(e_min_bound, e_max_bound) + abs(e_range)
        
        # Hill coefficient bounds
        n_lower = 0.01
        n_upper = 15.0
        
        lower_bounds = [ec50_lower, emax_lower, ebasal_lower, n_lower]
        upper_bounds = [ec50_upper, emax_upper, ebasal_upper, n_upper]
        
        # CRITICAL: Ensure initial guess is within bounds
        initial_guess[0] = np.clip(initial_guess[0], ec50_lower, ec50_upper)
        initial_guess[1] = np.clip(initial_guess[1], emax_lower, emax_upper)
        initial_guess[2] = np.clip(initial_guess[2], ebasal_lower, ebasal_upper)
        initial_guess[3] = np.clip(initial_guess[3], n_lower, n_upper)
        
        # VALIDATION: Ensure all lower bounds < upper bounds
        for i, (lower, upper) in enumerate(zip(lower_bounds, upper_bounds)):
            if lower >= upper:
                # Fix by adding small separation
                upper_bounds[i] = lower_bounds[i] + 0.1
                if i == 0:  # EC50
                    upper_bounds[i] = lower_bounds[i] * 10
        
        if self.use_robust_fitting:
            # Global optimization
            bounds = list(zip(lower_bounds, upper_bounds))
            
            def objective(params):
                predicted = self.hill_equation(concentrations, *params)
                return np.sum((expressions - predicted) ** 2)
            
            result = differential_evolution(objective, bounds, seed=42, maxiter=300)
            params = result.x
            
            # Estimate covariance through finite differences
            cov = None  # Not easily available from differential_evolution
            
        else:
            # Local optimization with curve_fit
            params, cov = curve_fit(
                self.hill_equation,
                concentrations,
                expressions,
                p0=initial_guess,
                bounds=(lower_bounds, upper_bounds),
                maxfev=5000
            )
        
        # Calculate goodness of fit
        predicted = self.hill_equation(concentrations, *params)
        r_squared = 1 - np.sum((expressions - predicted) ** 2) / \
                        np.sum((expressions - np.mean(expressions)) ** 2)
        
        # AIC and BIC
        n = len(expressions)
        k = 4  # number of parameters
        rss = np.sum((expressions - predicted) ** 2)
        aic = n * np.log(rss / n) + 2 * k
        bic = n * np.log(rss / n) + k * np.log(n)
        
        return params, cov, r_squared, aic, bic
    
    def _fit_linear_model(self,
                          concentrations: np.ndarray,
                          expressions: np.ndarray) -> Tuple:
        """
        Fit linear model with log-transformed concentration.
        
        Transform used depends on concentration_source:
          'facs'           → log10(conc + 1)
              The +1 offset guards against log(0) for FACS values where it has
              negligible effect (values >> 1).  Preserves backward compatibility.
          'egfp_proxy' /   → log10(conc)
          'myt1l_isotonic'   No offset: for small ratio values (0.003–27), adding 1
              would compress the dynamic range 2–5× and distort the linear fit.
              Any zero concentrations (e.g. RFP background == 0) are excluded.
        
        Returns
        -------
        params : array
            [slope, intercept]
        cov : array
            Covariance matrix
        r_squared : float
        aic : float
        bic : float
        """
        # Apply source-appropriate log transform
        if self.linear_transform == 'log10_offset':
            # FACS: log10(conc + 1) — +1 has negligible effect at large values
            log_conc = np.log10(concentrations + 1)
        else:
            # Protein quant: log10(conc) — preserve full dynamic range
            # Guard against exact zeros (e.g., RFP EGFP_proxy ≈ 0 for some reps)
            valid = concentrations > 0
            if not np.all(valid):
                concentrations = concentrations[valid]
                expressions   = expressions[valid]
            if len(concentrations) < 2:
                raise ValueError(
                    "Too few positive concentration values for log10 linear model "
                    "after filtering zeros. Consider using 'hill' or 'logistic' model."
                )
            log_conc = np.log10(concentrations)
        
        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            log_conc, expressions
        )
        
        params = np.array([slope, intercept])
        
        # Covariance matrix (approximate)
        n = len(expressions)
        predicted = slope * log_conc + intercept
        mse = np.sum((expressions - predicted) ** 2) / (n - 2)
        
        var_x = np.var(log_conc, ddof=1)
        se_slope = np.sqrt(mse / (n * var_x))
        se_intercept = np.sqrt(mse * (1/n + np.mean(log_conc)**2 / (n * var_x)))
        
        cov = np.diag([se_slope**2, se_intercept**2])
        
        r_squared = r_value ** 2
        
        # AIC and BIC
        k = 2
        rss = np.sum((expressions - predicted) ** 2)
        aic = n * np.log(rss / n) + 2 * k
        bic = n * np.log(rss / n) + k * np.log(n)
        
        return params, cov, r_squared, aic, bic
    
    def _fit_logistic_model(self,
                           concentrations: np.ndarray,
                           expressions: np.ndarray) -> Tuple:
        """
        Fit three-parameter logistic model (Hill coefficient = 1).
        
        Returns
        -------
        params : array
            [ec50, e_max, e_basal]
        cov : array or None
        r_squared : float
        aic : float
        bic : float
        """
        # Calculate robust initial guesses and bounds
        e_min = np.min(expressions)
        e_max = np.max(expressions)
        e_mean = np.mean(expressions)
        e_range = e_max - e_min
        
        # Detect if response is flat
        if e_range < 0.1:
            e_min_bound = e_mean - 1.0
            e_max_bound = e_mean + 1.0
        else:
            e_min_bound = e_min - 0.5 * abs(e_range)
            e_max_bound = e_max + 0.5 * abs(e_range)
        
        # Initial guesses
        ec50_guess = np.median(concentrations)
        
        if e_max > e_min + 0.1:
            e_max_guess = e_max
            e_basal_guess = e_min
        else:
            e_max_guess = e_mean + 0.5 * abs(e_range)
            e_basal_guess = e_mean - 0.5 * abs(e_range)
        
        initial_guess = [ec50_guess, e_max_guess, e_basal_guess]
        
        # ROBUST bounds
        conc_min = np.min(concentrations)
        conc_max = np.max(concentrations)
        
        # Data-adaptive EC50 lower bound (see _fit_hill_model for rationale)
        # conc_min_pos = conc_min if conc_min > 0 else np.min(concentrations[concentrations > 0])
        # ec50_adaptive_lower = max(conc_min_pos * 0.01, 1e-9)
        # if self.ec50_hard_floor is not None:
        #     ec50_lower = max(self.ec50_hard_floor, ec50_adaptive_lower)
        # else:
        #     ec50_lower = ec50_adaptive_lower
        # ec50_upper = conc_max * 100

        # EC50 bounds (mirrors _fit_hill_model; see that method for rationale)
        if self.fit_in_log:
            log_slack = 1.5
            ec50_lower = conc_min - log_slack
            ec50_upper = conc_max + log_slack
        else:
            conc_min_pos = conc_min if conc_min > 0 else np.min(concentrations[concentrations > 0])
            ec50_adaptive_lower = max(conc_min_pos * 0.01, 1e-9)
            if self.ec50_hard_floor is not None:
                ec50_lower = max(self.ec50_hard_floor, ec50_adaptive_lower)
            else:
                ec50_lower = ec50_adaptive_lower
            ec50_upper = conc_max * 100
        
        emax_lower = min(e_min_bound, e_max_bound) - abs(e_range)
        emax_upper = max(e_min_bound, e_max_bound) + abs(e_range)
        
        ebasal_lower = min(e_min_bound, e_max_bound) - abs(e_range)
        ebasal_upper = max(e_min_bound, e_max_bound) + abs(e_range)
        
        lower_bounds = [ec50_lower, emax_lower, ebasal_lower]
        upper_bounds = [ec50_upper, emax_upper, ebasal_upper]
        
        # Ensure initial guess within bounds
        initial_guess[0] = np.clip(initial_guess[0], ec50_lower, ec50_upper)
        initial_guess[1] = np.clip(initial_guess[1], emax_lower, emax_upper)
        initial_guess[2] = np.clip(initial_guess[2], ebasal_lower, ebasal_upper)
        
        # Validate bounds
        for i, (lower, upper) in enumerate(zip(lower_bounds, upper_bounds)):
            if lower >= upper:
                upper_bounds[i] = lower_bounds[i] + 0.1
                if i == 0:
                    upper_bounds[i] = lower_bounds[i] * 10
        
        if self.use_robust_fitting:
            bounds = list(zip(lower_bounds, upper_bounds))
            
            def objective(params):
                predicted = self.logistic_three_param(concentrations, *params)
                return np.sum((expressions - predicted) ** 2)
            
            result = differential_evolution(objective, bounds, seed=42, maxiter=300)
            params = result.x
            cov = None
            
        else:
            params, cov = curve_fit(
                self.logistic_three_param,
                concentrations,
                expressions,
                p0=initial_guess,
                bounds=(lower_bounds, upper_bounds),
                maxfev=5000
            )
        
        # Goodness of fit
        predicted = self.logistic_three_param(concentrations, *params)
        r_squared = 1 - np.sum((expressions - predicted) ** 2) / \
                        np.sum((expressions - np.mean(expressions)) ** 2)
        
        # AIC and BIC
        n = len(expressions)
        k = 3
        rss = np.sum((expressions - predicted) ** 2)
        aic = n * np.log(rss / n) + 2 * k
        bic = n * np.log(rss / n) + k * np.log(n)
        
        return params, cov, r_squared, aic, bic
    
    def _get_executor(self, n_workers: int):
        """
        Get appropriate executor for platform.
        
        On Windows, use ThreadPoolExecutor to avoid spawn issues.
        On Unix, use ProcessPoolExecutor for true parallelization.
        """
        if n_workers == 1:
            return None  # Sequential processing
        
        if IS_WINDOWS:
            # Use threading on Windows (avoids spawn import issues)
            return concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
        else:
            # Use multiprocessing on Unix
            return concurrent.futures.ProcessPoolExecutor(max_workers=n_workers)
    
    # ==================== BATCH FITTING ====================
    
    def fit_all_elements(self,
                        genotypes: Optional[List[str]] = None,
                        model: str = 'hill',
                        n_workers: int = 1) -> Dict:
        """
        Fit dose-response curves for all elements across specified genotypes.
        
        Parameters
        ----------
        genotypes : list of str, optional
            Genotypes to fit. If None, fits all available genotypes.
        model : str, default='hill'
            Model type
        n_workers : int, default=4
            Number of parallel workers
            
        Returns
        -------
        fitted_params : dict
            {genotype: {element_id: DoseResponseParams}}
        """
        if genotypes is None:
            genotypes = list(self.expression_data.keys())
        
        print(f"\nFitting {model} dose-response curves...")
        print(f"  Genotypes: {genotypes}")
        print(f"  Parallel workers: {n_workers}")
        
        if IS_WINDOWS and n_workers > 1:
            print(f"  NOTE: Windows detected - using threading instead of multiprocessing")
        
        for genotype in genotypes:
            print(f"\n  Processing {genotype}...")
            
            # Get unique element IDs
            df = self.dose_response_data[genotype]
            element_ids = df['element_id'].unique()
            print(f"    Total elements: {len(element_ids)}")
            
            # Fit elements
            results = {}
            
            if n_workers == 1:
                # Sequential processing (no parallelization)
                print(f"    Using sequential processing...")
                for idx, element_id in enumerate(element_ids):
                    try:
                        result = self.fit_element_dose_response(
                            element_id, genotype, model
                        )
                        if result is not None:
                            results[element_id] = result
                        
                        if (idx + 1) % 100 == 0:
                            print(f"      Completed: {idx + 1}/{len(element_ids)}")
                            
                    except Exception as e:
                        print(f"      Error fitting {element_id}: {e}")
            else:
                # Parallel processing
                executor = self._get_executor(n_workers)
                
                with executor:
                    future_to_element = {
                        executor.submit(
                            self.fit_element_dose_response,
                            element_id,
                            genotype,
                            model
                        ): element_id
                        for element_id in element_ids
                    }
                    
                    completed = 0
                    for future in concurrent.futures.as_completed(future_to_element):
                        element_id = future_to_element[future]
                        try:
                            result = future.result()
                            if result is not None:
                                results[element_id] = result
                            completed += 1
                            
                            if completed % 100 == 0:
                                print(f"      Completed: {completed}/{len(element_ids)}")
                                
                        except Exception as e:
                            print(f"      Error fitting {element_id}: {e}")
            
            self.fitted_params[genotype] = results
            print(f"    Successfully fit: {len(results)}/{len(element_ids)} elements")
            
            # Report quality metrics
            if len(results) > 0:
                r2_values = [p.r_squared for p in results.values()]
                print(f"    R² median: {np.median(r2_values):.3f}")
                print(f"    R² > 0.5: {np.sum(np.array(r2_values) > 0.5)}/{len(r2_values)}")
            else:
                print(f"    WARNING: No elements successfully fit!")
        
        return self.fitted_params
    
    # ==================== COMPARATIVE ANALYSIS ====================
    
    def compare_genotypes(self,
                         wt_genotype: str,
                         mutant_genotype: str,
                         min_r_squared: float = 0.3,
                         fold_change_threshold: float = 1.5,
                         pvalue_threshold: float = 0.05) -> List[ComparativeResults]:
        """
        Compare dose-response parameters between two genotypes.
        
        Parameters
        ----------
        wt_genotype : str
            Reference genotype (e.g., 'WT')
        mutant_genotype : str
            Comparison genotype (e.g., 'H542R')
        min_r_squared : float, default=0.3
            Minimum R² threshold for including element
        fold_change_threshold : float, default=1.5
            Fold-change threshold for classification
        pvalue_threshold : float, default=0.05
            P-value threshold for significance
            
        Returns
        -------
        comparative_results : list of ComparativeResults
            Statistical comparisons for each element
            
        Notes
        -----
        Classification scheme:
        - 'affinity_shift': EC50 changes significantly, E_max unchanged
        - 'activity_shift': E_max changes significantly, EC50 unchanged
        - 'combined': Both EC50 and E_max change
        - 'no_change': No significant parameter changes
        
        P-values computed using Wald test: z = (param1 - param2) / sqrt(SE1² + SE2²)
        """
        print(f"\nComparing {wt_genotype} vs {mutant_genotype}...")
        
        wt_params = self.fitted_params.get(wt_genotype, {})
        mut_params = self.fitted_params.get(mutant_genotype, {})
        
        # Find common elements with sufficient fit quality
        common_elements = set(wt_params.keys()) & set(mut_params.keys())
        
        common_elements = [
            e for e in common_elements
            if (wt_params[e].r_squared >= min_r_squared and
                mut_params[e].r_squared >= min_r_squared)
        ]
        
        print(f"  Common elements with R² ≥ {min_r_squared}: {len(common_elements)}")
        
        results = []
        
        for element_id in common_elements:
            wt_p = wt_params[element_id]
            mut_p = mut_params[element_id]
            
            # EC50 comparison
            if wt_p.fit_type in ['hill', 'logistic']:
                ec50_fc = mut_p.ec50 / wt_p.ec50
                ec50_se = np.sqrt(wt_p.ec50_se**2 + mut_p.ec50_se**2)
                ec50_z = (mut_p.ec50 - wt_p.ec50) / ec50_se if ec50_se > 0 else 0
                ec50_pval = 2 * (1 - stats.norm.cdf(abs(ec50_z)))
            else:
                ec50_fc = np.nan
                ec50_pval = np.nan
            
            # E_max comparison (direction-aware for activation vs repression)
            if wt_p.fit_type in ['hill', 'logistic']:
                # Detect if element is activator or repressor
                wt_is_activator = wt_p.e_max > wt_p.e_basal
                mut_is_activator = mut_p.e_max > mut_p.e_basal
                
                # Calculate effect size (repression depth or activation magnitude)
                wt_effect_size = abs(wt_p.e_max - wt_p.e_basal)
                mut_effect_size = abs(mut_p.e_max - mut_p.e_basal)
                
                # Fold-change of effect size (always positive, interpretable)
                emax_fc = mut_effect_size / wt_effect_size if wt_effect_size > 0 else np.nan
                
                # Statistical test on raw E_max difference
                emax_se = np.sqrt(wt_p.e_max_se**2 + mut_p.e_max_se**2)
                emax_z = (mut_p.e_max - wt_p.e_max) / emax_se if emax_se > 0 else 0
                emax_pval = 2 * (1 - stats.norm.cdf(abs(emax_z)))
            else:
                emax_fc = np.nan
                emax_pval = np.nan
                wt_is_activator = True  # Default for linear model
                mut_is_activator = True
            
            # Hill coefficient comparison
            if wt_p.fit_type == 'hill':
                hill_diff = mut_p.hill_coef - wt_p.hill_coef
                hill_se = np.sqrt(wt_p.hill_coef_se**2 + mut_p.hill_coef_se**2)
                hill_z = hill_diff / hill_se if hill_se > 0 else 0
                hill_pval = 2 * (1 - stats.norm.cdf(abs(hill_z)))
            else:
                hill_diff = np.nan
                hill_pval = np.nan
            
            # Classification (direction-aware)
            # EC50 interpretation is same for both activation and repression
            ec50_sig = ec50_pval < pvalue_threshold and abs(np.log2(ec50_fc)) > np.log2(fold_change_threshold)
            
            # E_max significance based on effect size fold-change
            # FC < 1 means reduced effect (less activation OR less repression)
            # FC > 1 means increased effect (more activation OR more repression)
            emax_sig = emax_pval < pvalue_threshold and abs(np.log2(emax_fc)) > np.log2(fold_change_threshold)
            
            if ec50_sig and emax_sig:
                classification = 'combined'
            elif ec50_sig:
                classification = 'affinity_shift'
            elif emax_sig:
                classification = 'activity_shift'
            else:
                classification = 'no_change'
            
            results.append(ComparativeResults(
                element_id=element_id,
                wt_params=wt_p,
                mutant_params=mut_p,
                wt_is_activator=wt_is_activator,
                mutant_is_activator=mut_is_activator,
                ec50_fold_change=ec50_fc,
                ec50_pvalue=ec50_pval,
                emax_fold_change=emax_fc,
                emax_pvalue=emax_pval,
                hill_diff=hill_diff,
                hill_pvalue=hill_pval,
                classification=classification
            ))
        
        # FDR correction
        ec50_pvals = [r.ec50_pvalue for r in results if not np.isnan(r.ec50_pvalue)]
        emax_pvals = [r.emax_pvalue for r in results if not np.isnan(r.emax_pvalue)]
        
        if len(ec50_pvals) > 0:
            ec50_qvals = false_discovery_control(ec50_pvals)
            print(f"  EC50 significant (FDR < 0.05): {np.sum(np.array(ec50_qvals) < 0.05)}")
        
        if len(emax_pvals) > 0:
            emax_qvals = false_discovery_control(emax_pvals)
            print(f"  E_max significant (FDR < 0.05): {np.sum(np.array(emax_qvals) < 0.05)}")
        
        # Classification summary
        classifications = [r.classification for r in results]
        print(f"\n  Classification summary:")
        for cls in ['affinity_shift', 'activity_shift', 'combined', 'no_change']:
            count = classifications.count(cls)
            print(f"    {cls}: {count} ({100*count/len(results):.1f}%)")
        
        self.comparative_results = results
        return results
    
    # ==================== VISUALIZATION ====================
    
    def plot_dose_response_comparison(self,
                                      element_id: str,
                                      wt_genotype: str,
                                      mutant_genotype: str,
                                      show_data_points: bool = True,
                                      show_confidence: bool = True,
                                      save_path: Optional[str] = None):
        """
        Plot dose-response curves for WT vs mutant for a single element.
        
        Parameters
        ----------
        element_id : str
            Element to plot
        wt_genotype : str
            Reference genotype
        mutant_genotype : str
            Comparison genotype
        show_data_points : bool, default=True
            Show individual replicate measurements
        show_confidence : bool, default=True
            Show confidence bands (from parameter SE)
        save_path : str, optional
            Path to save figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Extract data and fitted params
        wt_data = self.dose_response_data[wt_genotype]
        mut_data = self.dose_response_data[mutant_genotype]
        
        wt_elem = wt_data[wt_data['element_id'] == element_id]
        mut_elem = mut_data[mut_data['element_id'] == element_id]
        
        wt_params = self.fitted_params[wt_genotype].get(element_id)
        mut_params = self.fitted_params[mutant_genotype].get(element_id)
        
        if wt_params is None or mut_params is None:
            print(f"No fitted parameters for {element_id}")
            return
        
        # Gather the concentration values actually used for this element
        wt_concs  = wt_elem['myt1l_concentration'].values
        mut_concs = mut_elem['myt1l_concentration'].values
        all_concs = np.concatenate([wt_concs, mut_concs])
        all_concs_pos = all_concs[all_concs > 0]
        
        conc_lo = all_concs_pos.min() if len(all_concs_pos) else 0.001
        conc_hi = all_concs.max()
        
        # Generate smooth curve over the data range.
        # For FACS (log scale): logspace gives even visual spacing on log x-axis.
        # For protein quant (linear scale): linspace gives even visual spacing
        # that matches the quasi-linear bin increments of the sorted fractions.
        if self.use_log_xscale:
            conc_range = np.logspace(np.log10(conc_lo), np.log10(conc_hi), 200)
        else:
            # Extend slightly below the minimum to show the basal plateau
            padding = (conc_hi - conc_lo) * 0.05
            conc_range = np.linspace(max(0.0, conc_lo - padding),
                                     conc_hi + padding, 200)
        
        # Plot data points
        if show_data_points:
            # Filter zeros on x-axis for log display (shouldn't affect protein quant with linear)
            wt_plot_mask  = wt_concs  > 0 if self.use_log_xscale else np.ones(len(wt_concs),  dtype=bool)
            mut_plot_mask = mut_concs > 0 if self.use_log_xscale else np.ones(len(mut_concs), dtype=bool)
            ax.scatter(wt_elem.loc[wt_elem['myt1l_concentration'] > 0 if self.use_log_xscale else wt_elem.index,
                                   'myt1l_concentration'],
                       wt_elem.loc[wt_elem['myt1l_concentration'] > 0 if self.use_log_xscale else wt_elem.index,
                                   'expression'],
                       alpha=0.5, s=50, label=f'{wt_genotype} data', color='blue')
            ax.scatter(mut_elem.loc[mut_elem['myt1l_concentration'] > 0 if self.use_log_xscale else mut_elem.index,
                                    'myt1l_concentration'],
                       mut_elem.loc[mut_elem['myt1l_concentration'] > 0 if self.use_log_xscale else mut_elem.index,
                                    'expression'],
                       alpha=0.5, s=50, label=f'{mutant_genotype} data', color='red')
        
        # WT fitted curve
        if wt_params.fit_type == 'hill':
            wt_curve = self.hill_equation(
                conc_range, wt_params.ec50, wt_params.e_max,
                wt_params.e_basal, wt_params.hill_coef
            )
        elif wt_params.fit_type == 'logistic':
            wt_curve = self.logistic_three_param(
                conc_range, wt_params.ec50, wt_params.e_max, wt_params.e_basal
            )
        else:  # linear
            if self.linear_transform == 'log10_offset':
                log_cr = np.log10(conc_range + 1)
            else:
                log_cr = np.log10(np.maximum(conc_range, 1e-12))
            wt_curve = wt_params.hill_coef * log_cr + wt_params.e_basal  # slope in hill_coef slot
        
        # Mutant fitted curve
        if mut_params.fit_type == 'hill':
            mut_curve = self.hill_equation(
                conc_range, mut_params.ec50, mut_params.e_max,
                mut_params.e_basal, mut_params.hill_coef
            )
        elif mut_params.fit_type == 'logistic':
            mut_curve = self.logistic_three_param(
                conc_range, mut_params.ec50, mut_params.e_max, mut_params.e_basal
            )
        else:  # linear
            if self.linear_transform == 'log10_offset':
                log_cr = np.log10(conc_range + 1)
            else:
                log_cr = np.log10(np.maximum(conc_range, 1e-12))
            mut_curve = mut_params.hill_coef * log_cr + mut_params.e_basal
        
        ax.plot(conc_range, wt_curve, '-', linewidth=2, 
                label=f'{wt_genotype} fit (R²={wt_params.r_squared:.3f})',
                color='blue')
        ax.plot(conc_range, mut_curve, '-', linewidth=2,
                label=f'{mutant_genotype} fit (R²={mut_params.r_squared:.3f})',
                color='red')
        
        def _annotate_offscreen_ec50(ax, ec50_val, y_position, color, label_prefix,
                              conc_hi, arrow_frac=0.08):
            """
            Draw a right-pointing arrow at the plot's right edge to indicate an
            EC50 that lies beyond the displayed concentration range.

            Parameters
            ----------
            ax : matplotlib Axes
            ec50_val : float
                The out-of-range EC50 value
            y_position : float
                Y-coordinate for the arrow (typically the expression value at conc_hi)
            color : str
                Arrow/text color (match the curve color)
            label_prefix : str
                Genotype name used in the annotation text
            conc_hi : float
                Maximum concentration on the x-axis
            arrow_frac : float
                Arrow length as a fraction of the x-axis data range (default 8%)
            """
            xlim = ax.get_xlim()
            x_range = xlim[1] - xlim[0]
            arrow_len = x_range * arrow_frac

            # Tail of arrow sits just inside the right axis boundary
            x_tail = xlim[1] - arrow_len * 1.1

            ax.annotate(
                '',
                xy=(xlim[1] - 0.01 * x_range, y_position),   # arrowhead
                xytext=(x_tail, y_position),                   # tail
                arrowprops=dict(arrowstyle='->', color=color, lw=1.8)
            )
            ax.text(
                x_tail - 0.005 * x_range, y_position,
                f'{label_prefix}\nEC50={ec50_val:.3g}\n(off-screen →)',
                color=color, fontsize=7.5, ha='right', va='center',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                          edgecolor=color, alpha=0.7)
            )

        # Mark EC50 values
        EC50_PLOT_THRESHOLD = 2.0   # draw vline only if ec50 ≤ this multiple of x_max

        # Mark EC50 values (conditional on being within visible range)
        if wt_params.fit_type in ['hill', 'logistic']:
            for params, color, label_prefix in [
                (wt_params,  'blue', wt_genotype),
                (mut_params, 'red',  mutant_genotype),
            ]:
                if params.ec50 > EC50_PLOT_THRESHOLD * conc_hi:
                    # y_at_max = wt_curve[-1]   # expression at rightmost curve point
                    if params.e_max > params.e_basal:
                        y_at_max = params.e_max
                    else:
                        y_at_max = params.e_basal
                    _annotate_offscreen_ec50(ax, params.ec50, y_at_max, color, label_prefix, conc_hi)
                
                ec50_val = params.ec50
                ec50_in_range = ec50_val <= EC50_PLOT_THRESHOLD * conc_hi

                if ec50_in_range:
                    # Normal case: draw the dashed vertical line
                    ax.axvline(ec50_val, linestyle='--', alpha=0.5, color=color,
                               label=f'{label_prefix} EC50 = {ec50_val:.3g}')
                else:
                    # EC50 is far off-screen: inject a proxy legend entry only.
                    # Line2D with no data creates a legend handle without drawing anything.
                    proxy = Line2D([], [], linestyle='--', color=color, alpha=0.5,
                                   label=f'{label_prefix} EC50 = {ec50_val:.3g} (→ out of range)')
                    ax.add_line(proxy)
        
        # X-axis scale: log for FACS (spans orders of magnitude);
        # linear for protein quant (bins are quasi-linearly spaced).
        if self.use_log_xscale:
            ax.set_xscale('log')
        
        ax.set_xlabel(self.conc_label, fontsize=12)
        ax.set_ylabel('Expression (log2(RNA/DNA))', fontsize=12)
        ax.set_title(f'{element_id}\nDose-Response Comparison', fontsize=14)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_parameter_comparison_scatter(self,
                                         wt_genotype: str,
                                         mutant_genotype: str,
                                         parameter: str = 'ec50',
                                         log_scale: Optional[bool] = False,
                                         highlight_significant: bool = True,
                                         split_axis_threshold: Optional[float] = None,
                                         dense_ratio: float = 0.7,
                                         save_path: Optional[str] = None):
        """
        Scatter plot comparing parameter values between genotypes.

        Supports a broken-axis mode (``split_axis_threshold``) that splits both
        the x- and y-axes at a chosen value so that a dense cluster of points
        at low values and a sparse set of high outliers are both legible.

        Parameters
        ----------
        wt_genotype : str
        mutant_genotype : str
        parameter : str, default='ec50'
            Parameter to compare: 'ec50', 'e_max', 'hill_coef'
        log_scale : bool or None, default=None
            If None (default), automatically chosen based on concentration_source
            and parameter:
              EC50 + FACS            → True  (EC50 spans orders of magnitude)
              EC50 + protein quant   → False (EC50 in narrow 0.01–30 range)
              e_max / hill_coef      → False (expression or unitless; linear natural)
            Set explicitly to override.
        highlight_significant : bool, default=True
            Color-code significantly different elements (red = p < 0.05).
        split_axis_threshold : float or None, default=None
            When provided, both axes are split at this value using a broken-axis
            layout.  Points ≤ threshold are shown in the main (bottom-left)
            panel; points > threshold appear in the outlier (top / right) panels.
            Recommended: set to the natural boundary between the dense cluster
            and the sparse outliers (e.g. 100 for the EC50 example).
        dense_ratio : float, default=0.7
            Fraction of figure height (and width) allocated to the dense
            (below-threshold) panel.  The remainder goes to the outlier panel.
            Only used when ``split_axis_threshold`` is not None.
        save_path : str, optional
        """
        if not self.comparative_results:
            print("No comparative results. Run compare_genotypes() first.")
            return

        # ── Determine log scale ────────────────────────────────────────────────
        if log_scale is None:
            log_scale = parameter == 'ec50' and self.use_log_xscale

        # ── Collect values ─────────────────────────────────────────────────────
        wt_vals, mut_vals, colors = [], [], []
        for result in self.comparative_results:
            if parameter == 'ec50':
                wt_val  = result.wt_params.ec50
                mut_val = result.mutant_params.ec50
                pval    = result.ec50_pvalue
            elif parameter == 'e_max':
                wt_val  = result.wt_params.e_max
                mut_val = result.mutant_params.e_max
                pval    = result.emax_pvalue
            elif parameter == 'hill_coef':
                wt_val  = result.wt_params.hill_coef
                mut_val = result.mutant_params.hill_coef
                pval    = result.hill_pvalue
            else:
                raise ValueError(f"Unknown parameter: {parameter}")

            if np.isnan(wt_val) or np.isnan(mut_val):
                continue
            wt_vals.append(wt_val)
            mut_vals.append(mut_val)
            colors.append('red' if (highlight_significant and pval < 0.05) else 'gray')

        wt_vals  = np.array(wt_vals)
        mut_vals = np.array(mut_vals)

        # ── Axis label ─────────────────────────────────────────────────────────
        if parameter == 'ec50':
            param_label = f'EC50 ({self.conc_units})'
        elif parameter == 'e_max':
            param_label = 'E_max (log2 RNA/DNA)'
        elif parameter == 'hill_coef':
            param_label = 'Hill coefficient'
        else:
            param_label = parameter

        title = (f'{parameter} Comparison: {wt_genotype} vs {mutant_genotype}\n'
                 '(Red = p < 0.05)' if log_scale == False else '(Red = p < 0.05; log scale)')

        # ══════════════════════════════════════════════════════════════════════
        # CASE 1 – BROKEN AXIS (Currently specific to plotting ec50)
        # ══════════════════════════════════════════════════════════════════════
        if split_axis_threshold is not None and parameter == 'ec50':
            thr = split_axis_threshold

            # ── Determine which axes actually need splitting ───────────────
            split_x = bool(np.any(wt_vals  > thr))
            split_y = bool(np.any(mut_vals > thr))

            # ── Compute data extents with buffering ───────────────────────
            # Upper limits: 5% headroom above the max value
            x_hi = wt_vals.max()  * 1.05
            y_hi = mut_vals.max() * 1.05

            # Lower limits: buffer is computed from the DENSE-panel data only
            # (values ≤ threshold) so that outliers don't inflate the range and
            # collapse the buffer to zero after the max(0, …) floor.
            x_dense = wt_vals[wt_vals  <= thr]
            y_dense = mut_vals[mut_vals <= thr]

            x_dense_range = (x_dense.max() - x_dense.min()) if len(x_dense) > 1 else x_dense.max()
            y_dense_range = (y_dense.max() - y_dense.min()) if len(y_dense) > 1 else y_dense.max()

            # 8% of the dense range; floor at zero (EC50 is non-negative)
            # However, flooring at zero hides data points
            x_lo = max(-2.5, x_dense.min() - x_dense_range * 0.08)
            y_lo = max(-2.5, y_dense.min() - y_dense_range * 0.08)

            # Round the x ceiling to a round number for a clean axis limit
            # when x is not split (avoids awkward limits like 78.3).
            if not split_x:
                import math
                magnitude = 10 ** math.floor(math.log10(x_hi)) if x_hi > 0 else 1
                x_hi = math.ceil(x_hi / magnitude) * magnitude

            # Gap size around the break point (visual separation)
            pad = thr * 0.04

            # ── Helper: scatter + optional identity line on one panel ─────
            def _scatter_and_identity(axes_list, x, y, c, draw_identity_flags):
                """
                axes_list       : list of Axes
                draw_identity_flags : list of bool, one per axis — True draws
                                  the identity line on that panel, False skips it.
                The identity line is clipped to each panel's own data limits.
                """
                for ax_s, draw_id in zip(axes_list, draw_identity_flags):
                    if draw_id:
                        xl = ax_s.get_xlim()
                        yl = ax_s.get_ylim()
                        lo = max(xl[0], yl[0])
                        hi = min(xl[1], yl[1])
                        if lo < hi:
                            ax_s.plot([lo, hi], [lo, hi], 'k--', alpha=0.5,
                                      linewidth=1)
                    ax_s.scatter(x, y, c=c, alpha=0.5, s=30)
                    ax_s.grid(True, alpha=0.3)

            # ── Helper: diagonal break marks ──────────────────────────────
            d = 0.01  # size of diagonal tick in axes-fraction units

            def _break_marks(ax_a, ax_b, edge_a, edge_b, direction):
                """
                Draw paired diagonal slash marks at the cut edge of two adjacent
                panels.  direction: 'vertical' (y-axis break) or 'horizontal'
                (x-axis break).
                """
                kw = dict(color='k', clip_on=False, lw=1.2)
                for ax_, edge in [(ax_a, edge_a), (ax_b, edge_b)]:
                    kw['transform'] = ax_.transAxes
                    if direction == 'vertical':
                        y0 = 0.0 if edge == 'bottom' else 1.0
                        ax_.plot((-d, +d), (y0 - d, y0 + d), **kw)
                        ax_.plot((1 - d, 1 + d), (y0 - d, y0 + d), **kw)
                    else:
                        x0 = 0.0 if edge == 'left' else 1.0
                        ax_.plot((x0 - d, x0 + d), (-d, +d), **kw)
                        ax_.plot((x0 - d, x0 + d), (1 - d, 1 + d), **kw)

            sparse_ratio = 1.0 - dense_ratio
            from matplotlib.lines import Line2D as _L2D
            legend_elements = [
                # _L2D([0], [0], marker='o', color='w', markerfacecolor='red',
                #      alpha=0.6, markersize=7, label='p < 0.05'),
                # _L2D([0], [0], marker='o', color='w', markerfacecolor='gray',
                #      alpha=0.6, markersize=7, label='n.s.'),
                _L2D([0], [0], ls='--', color='k', alpha=0.5, label='Identical'),
            ]

            # ══════════════════════════════════════════════════════════════
            # LAYOUT A – Y-split only  (outliers on mutant axis only)
            # ══════════════════════════════════════════════════════════════
            if split_y and not split_x:
                fig = plt.figure(figsize=(8, 10))
                gs  = fig.add_gridspec(
                    2, 1,
                    height_ratios=[sparse_ratio, dense_ratio],
                    hspace=0.08
                )
                ax_bot = fig.add_subplot(gs[1, 0])  # dense y
                ax_top = fig.add_subplot(gs[0, 0])  # outlier y

                ax_bot.set_xlim(x_lo, x_hi);        ax_bot.set_ylim(y_lo, thr + pad)
                ax_top.set_xlim(x_lo, x_hi);        ax_top.set_ylim(thr - pad, y_hi)

                _scatter_and_identity([ax_bot, ax_top], wt_vals, mut_vals, colors,
                                      draw_identity_flags=[True, False])

                # Spines
                ax_bot.spines['top'].set_visible(False)
                ax_top.spines['bottom'].set_visible(False)

                # Ticks
                ax_top.xaxis.set_tick_params(labelbottom=False)
                ax_top.xaxis.tick_top()

                # Break marks
                _break_marks(ax_bot, ax_top, 'top', 'bottom', 'vertical')

                # Labels
                ax_bot.set_xlabel(f'{wt_genotype} {param_label}', fontsize=12)
                fig.text(0.04, 0.5, f'{mutant_genotype} {param_label}',
                         ha='center', va='center', rotation='vertical', fontsize=12)
                ax_bot.legend(handles=legend_elements, fontsize=9, loc='upper right')
                fig.suptitle(title, fontsize=13, y=0.98)
                plt.subplots_adjust(left=0.14, right=0.95, bottom=0.08, top=0.93)

            # ══════════════════════════════════════════════════════════════
            # LAYOUT B – X-split only  (outliers on WT axis only)
            # ══════════════════════════════════════════════════════════════
            elif split_x and not split_y:
                fig = plt.figure(figsize=(10, 8))
                gs  = fig.add_gridspec(
                    1, 2,
                    width_ratios=[dense_ratio, sparse_ratio],
                    wspace=0.08
                )
                ax_left  = fig.add_subplot(gs[0, 0])  # dense x
                ax_right = fig.add_subplot(gs[0, 1])  # outlier x

                ax_left.set_xlim(x_lo, thr + pad);   ax_left.set_ylim(y_lo, y_hi)
                ax_right.set_xlim(thr - pad, x_hi);  ax_right.set_ylim(y_lo, y_hi)

                _scatter_and_identity([ax_left, ax_right], wt_vals, mut_vals, colors,
                                      draw_identity_flags=[True, False])

                # Spines
                ax_left.spines['right'].set_visible(False)
                ax_right.spines['left'].set_visible(False)

                # Ticks
                ax_right.yaxis.set_tick_params(labelleft=False)
                ax_right.yaxis.tick_right()

                # Break marks
                _break_marks(ax_left, ax_right, 'right', 'left', 'horizontal')

                # Labels
                fig.text(0.5, 0.04, f'{wt_genotype} {param_label}',
                         ha='center', va='center', fontsize=12)
                ax_left.set_ylabel(f'{mutant_genotype} {param_label}', fontsize=12)
                ax_left.legend(handles=legend_elements, fontsize=9, loc='upper right')
                fig.suptitle(title, fontsize=13, y=0.98)
                plt.subplots_adjust(left=0.12, right=0.95, bottom=0.10, top=0.93)

            # ══════════════════════════════════════════════════════════════
            # LAYOUT C – Both axes split
            # ══════════════════════════════════════════════════════════════
            elif split_x and split_y:
                fig = plt.figure(figsize=(10, 10))
                gs  = fig.add_gridspec(
                    2, 2,
                    height_ratios=[sparse_ratio, dense_ratio],
                    width_ratios =[dense_ratio, sparse_ratio],
                    hspace=0.08, wspace=0.08
                )
                ax_bl = fig.add_subplot(gs[1, 0])  # bottom-left  : both dense
                ax_tl = fig.add_subplot(gs[0, 0])  # top-left     : y-outlier
                ax_br = fig.add_subplot(gs[1, 1])  # bottom-right : x-outlier
                ax_tr = fig.add_subplot(gs[0, 1])  # top-right    : both outlier

                ax_bl.set_xlim(x_lo,       thr + pad); ax_bl.set_ylim(y_lo,       thr + pad)
                ax_tl.set_xlim(x_lo,       thr + pad); ax_tl.set_ylim(thr - pad,  y_hi)
                # ax_br.set_xlim(thr - pad,  x_hi);      ax_br.set_ylim(y_lo,       thr + pad)
                # ax_tr.set_xlim(thr - pad,  x_hi);      ax_tr.set_ylim(thr - pad,  y_hi)
                ax_br.set_xlim(thr + pad,  x_hi);      ax_br.set_ylim(y_lo,       thr + pad)
                ax_tr.set_xlim(thr + pad,  x_hi);      ax_tr.set_ylim(thr - pad,  y_hi)

                _scatter_and_identity([ax_bl, ax_tl, ax_br, ax_tr],
                                      wt_vals, mut_vals, colors,
                                      draw_identity_flags=[True, False, False, False])

                # Spines
                for sp in ('top', 'right'):   ax_bl.spines[sp].set_visible(False)
                for sp in ('bottom', 'right'): ax_tl.spines[sp].set_visible(False)
                for sp in ('top', 'left'):     ax_br.spines[sp].set_visible(False)
                for sp in ('bottom', 'left'):  ax_tr.spines[sp].set_visible(False)

                # Ticks
                ax_tl.xaxis.set_tick_params(labelbottom=False); ax_tl.xaxis.tick_top()
                ax_tr.xaxis.set_tick_params(labelbottom=False); ax_tr.xaxis.tick_top()
                ax_br.yaxis.set_tick_params(labelleft=False);   ax_br.yaxis.tick_right()
                ax_tr.yaxis.set_tick_params(labelleft=False);   ax_tr.yaxis.tick_right()

                # Break marks
                _break_marks(ax_bl, ax_tl, 'top', 'bottom', 'vertical')
                _break_marks(ax_br, ax_tr, 'top', 'bottom', 'vertical')
                _break_marks(ax_bl, ax_br, 'right', 'left', 'horizontal')
                _break_marks(ax_tl, ax_tr, 'right', 'left', 'horizontal')

                # Labels
                fig.text(0.5,  0.04, f'{wt_genotype} {param_label}',
                         ha='center', va='center', fontsize=12)
                fig.text(0.04, 0.5,  f'{mutant_genotype} {param_label}',
                         ha='center', va='center', rotation='vertical', fontsize=12)
                ax_bl.legend(handles=legend_elements, fontsize=9, loc='upper right')
                fig.suptitle(title, fontsize=13, y=0.98)
                plt.subplots_adjust(left=0.12, right=0.95, bottom=0.10, top=0.93)

            # ══════════════════════════════════════════════════════════════
            # LAYOUT D – No outliers beyond threshold; fall through to
            #            standard single-axis with clean rounded limits
            # ══════════════════════════════════════════════════════════════
            else:
                fig, ax = plt.subplots(figsize=(8, 8))
                ax.scatter(wt_vals, mut_vals, c=colors, alpha=0.5, s=30)
                ax.plot([x_lo, x_hi], [x_lo, x_hi], 'k--', alpha=0.5,
                        linewidth=1, label='Identical')
                ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
                ax.set_xlabel(f'{wt_genotype} {param_label}', fontsize=12)
                ax.set_ylabel(f'{mutant_genotype} {param_label}', fontsize=12)
                ax.set_title(title, fontsize=14)
                ax.legend(); ax.grid(True, alpha=0.3)
                plt.tight_layout()

        # ══════════════════════════════════════════════════════════════════════
        # CASE 2 – STANDARD SINGLE AXIS (original behaviour)
        # ══════════════════════════════════════════════════════════════════════
        else:
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.scatter(wt_vals, mut_vals, c=colors, alpha=0.5, s=30)
            lims = [
                min(wt_vals.min(), mut_vals.min()),
                max(wt_vals.max(), mut_vals.max())
            ]
            ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1, label='Identical')
            if log_scale:
                ax.set_xscale('log')
                ax.set_yscale('log')
            ax.set_xlabel(f'{wt_genotype} {param_label}', fontsize=12)
            ax.set_ylabel(f'{mutant_genotype} {param_label}', fontsize=12)
            ax.set_title(title, fontsize=14)
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
    
    # ==================== EXPORT ====================
    
    def export_results(self, output_dir: str = '.'):
        """
        Export fitted parameters and comparative results to CSV files.
        
        Parameters
        ----------
        output_dir : str, default='.'
            Directory for output files
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print(f"\nExporting results to {output_dir}...")
        
        # Export fitted parameters for each genotype
        for genotype, params_dict in self.fitted_params.items():
            records = []
            
            for element_id, params in params_dict.items():
                # Determine if activator or repressor
                is_activator = params.e_max > params.e_basal
                effect_size = abs(params.e_max - params.e_basal)
                
                records.append({
                    'element_id': element_id,
                    'genotype': genotype,
                    'is_activator': is_activator,
                    'effect_size': effect_size,
                    'ec50': params.ec50,
                    'ec50_se': params.ec50_se,
                    'e_max': params.e_max,
                    'e_max_se': params.e_max_se,
                    'e_basal': params.e_basal,
                    'e_basal_se': params.e_basal_se,
                    'hill_coef': params.hill_coef,
                    'hill_coef_se': params.hill_coef_se,
                    'r_squared': params.r_squared,
                    'aic': params.aic,
                    'bic': params.bic,
                    'fit_type': params.fit_type
                })
            
            df = pd.DataFrame(records)
            output_file = output_path / f'{genotype}_dose_response_params.csv'
            df.to_csv(output_file, index=False)
            print(f"  Saved {genotype} parameters: {output_file}")
        
        # Export comparative results
        if self.comparative_results:
            records = []
            
            for result in self.comparative_results:
                # Calculate effect sizes for interpretability
                wt_effect_size = abs(result.wt_params.e_max - result.wt_params.e_basal)
                mut_effect_size = abs(result.mutant_params.e_max - result.mutant_params.e_basal)
                
                records.append({
                    'element_id': result.element_id,
                    'wt_is_activator': result.wt_is_activator,
                    'mutant_is_activator': result.mutant_is_activator,
                    'wt_ec50': result.wt_params.ec50,
                    'mutant_ec50': result.mutant_params.ec50,
                    'ec50_fold_change': result.ec50_fold_change,
                    'ec50_pvalue': result.ec50_pvalue,
                    'wt_emax': result.wt_params.e_max,
                    'mutant_emax': result.mutant_params.e_max,
                    'wt_ebasal': result.wt_params.e_basal,
                    'mutant_ebasal': result.mutant_params.e_basal,
                    'wt_effect_size': wt_effect_size,
                    'mutant_effect_size': mut_effect_size,
                    'emax_fold_change': result.emax_fold_change,  # FC of effect size
                    'emax_pvalue': result.emax_pvalue,
                    'wt_hill': result.wt_params.hill_coef,
                    'mutant_hill': result.mutant_params.hill_coef,
                    'hill_diff': result.hill_diff,
                    'hill_pvalue': result.hill_pvalue,
                    'classification': result.classification,
                    'wt_r_squared': result.wt_params.r_squared,
                    'mutant_r_squared': result.mutant_params.r_squared
                })
            
            df = pd.DataFrame(records)
            output_file = output_path / 'comparative_dose_response_results.csv'
            df.to_csv(output_file, index=False)
            print(f"  Saved comparative results: {output_file}")


    def plot_dose_response_normalized(self,
                                   element_id: str,
                                   wt_genotype: str,
                                   mutant_genotype: str,
                                   ec50_threshold_multiplier: float = 2.0,
                                   save_path=None):
        """
        Two-panel dose-response comparison:
          Left  – raw expression (log2 RNA/DNA) with conditional EC50 vlines
          Right – normalized fractional response [0, 1], always interpretable
                  regardless of whether the EC50 is within the data range.

        The fractional response is:
            F(c) = (E(c) - E_basal) / (E_max - E_basal)

        For a repressor:  E_basal > E_max, so (E_max - E_basal) < 0.
        F(c) runs from 0 (no repression) to 1 (full repression) regardless of sign.

        Parameters
        ----------
        element_id : str
        wt_genotype : str
        mutant_genotype : str
        ec50_threshold_multiplier : float
            EC50 vline drawn only if ec50 ≤ threshold_multiplier × conc_hi
        save_path : str, optional
        """
        # import matplotlib.pyplot as plt
        # import numpy as np
        # from matplotlib.lines import Line2D

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax_raw, ax_norm = axes

        wt_data  = self.dose_response_data[wt_genotype]
        mut_data = self.dose_response_data[mutant_genotype]
        wt_elem  = wt_data[wt_data['element_id'] == element_id]
        mut_elem = mut_data[mut_data['element_id'] == element_id]

        wt_p  = self.fitted_params[wt_genotype].get(element_id)
        mut_p = self.fitted_params[mutant_genotype].get(element_id)

        if wt_p is None or mut_p is None:
            print(f"No fitted parameters for {element_id}")
            return

        all_concs_pos = np.concatenate([
            wt_elem['myt1l_concentration'].values,
            mut_elem['myt1l_concentration'].values
        ])
        all_concs_pos = all_concs_pos[all_concs_pos > 0]
        conc_lo = all_concs_pos.min()
        conc_hi = all_concs_pos.max()

        # if self.use_log_xscale:
        #     conc_range = np.logspace(np.log10(conc_lo), np.log10(conc_hi), 200)
        # else:
        #     pad = (conc_hi - conc_lo) * 0.05
        #     conc_range = np.linspace(max(0.0, conc_lo - pad), conc_hi + pad, 200)
        if self.fit_in_log:
            # Concentrations are already log10 in the fitted model;
            # build conc_range in log10 space and use it directly.
            log_lo = np.log10(conc_lo)
            log_hi = np.log10(conc_hi)
            conc_range = np.linspace(log_lo - 0.05, log_hi + 0.05, 200)
        elif self.use_log_xscale:
            conc_range = np.logspace(np.log10(conc_lo), np.log10(conc_hi), 200)
        else:
            pad = (conc_hi - conc_lo) * 0.05
            conc_range = np.linspace(max(0.0, conc_lo - pad), conc_hi + pad, 200)

        palette = {wt_genotype: 'blue', mutant_genotype: 'red'}

        for params, elem_df, geno in [
            (wt_p,  wt_elem,  wt_genotype),
            (mut_p, mut_elem, mutant_genotype),
        ]:
            color = palette[geno]

            # Compute fitted curve
            if params.fit_type == 'hill':
                curve = self.hill_equation(
                    conc_range, params.ec50, params.e_max, params.e_basal, params.hill_coef)
            elif params.fit_type == 'logistic':
                curve = self.logistic_three_param(
                    conc_range, params.ec50, params.e_max, params.e_basal)
            else:  # linear
                if self.linear_transform == 'log10_offset':
                    lc = np.log10(conc_range + 1)
                else:
                    lc = np.log10(np.maximum(conc_range, 1e-12))
                curve = params.hill_coef * lc + params.e_basal

            # ── Left panel: raw ──────────────────────────────────────────────────
            # plot_mask = elem_df['myt1l_concentration'] > 0 if self.use_log_xscale \
            #             else elem_df.index
            # ax_raw.scatter(elem_df.loc[plot_mask, 'myt1l_concentration'],
            #                elem_df.loc[plot_mask, 'expression'],
            #                alpha=0.45, s=45, color=color)
            # ax_raw.plot(conc_range, curve, '-', lw=2, color=color,
            #             label=f'{geno} fit (R²={params.r_squared:.3f})')

            # Mask zeros; when fit_in_log convert x to log10 for display
            pos_mask_df = elem_df['myt1l_concentration'] > 0
            if self.fit_in_log:
                scatter_x = np.log10(elem_df.loc[pos_mask_df, 'myt1l_concentration'])
            else:
                scatter_x = elem_df.loc[pos_mask_df, 'myt1l_concentration']
            scatter_y = elem_df.loc[pos_mask_df, 'expression'].values

            ax_raw.scatter(scatter_x, scatter_y, alpha=0.45, s=45, color=color)

            # Conditional EC50 vline
            if params.fit_type in ['hill', 'logistic']:
                if params.ec50 <= ec50_threshold_multiplier * conc_hi:
                    ax_raw.axvline(params.ec50, ls='--', alpha=0.5, color=color,
                                   label=f'{geno} EC50={params.ec50:.3g}')
                else:
                    proxy = Line2D([], [], ls='--', color=color, alpha=0.5,
                                   label=f'{geno} EC50={params.ec50:.3g} (→ out of range)')
                    ax_raw.add_line(proxy)

            # ── Right panel: normalized [0, 1] ───────────────────────────────────
            effect = params.e_max - params.e_basal   # signed; negative for repressor
            if abs(effect) < 1e-9:
                frac_curve = np.zeros_like(curve)
                frac_data  = np.zeros(len(elem_df))
            else:
                frac_curve = (curve - params.e_basal) / effect
                frac_data  = (elem_df['expression'].values - params.e_basal) / effect

            # ax_norm.scatter(elem_df.loc[plot_mask, 'myt1l_concentration'],
            #                 frac_data[elem_df.index.isin(plot_mask) if not isinstance(plot_mask, type(elem_df.index)) else np.ones(len(elem_df), dtype=bool)],
            #                 alpha=0.45, s=45, color=color)
            frac_data_pos = (elem_df.loc[pos_mask_df, 'expression'].values - params.e_basal) / effect \
                            if abs(effect) >= 1e-9 else np.zeros(pos_mask_df.sum())
            ax_norm.scatter(scatter_x, frac_data_pos, alpha=0.45, s=45, color=color)
            ax_norm.plot(conc_range, frac_curve, '-', lw=2, color=color,
                         label=f'{geno} (EC50={params.ec50:.3g})')

            # Always mark EC50 on the normalized panel with a dotted line at F=0.5
            if params.fit_type in ['hill', 'logistic']:
                xlim_norm = ax_norm.get_xlim() if ax_norm.get_xlim() != (0.0, 1.0) \
                            else (conc_lo, conc_hi)
                ec50_in_range_norm = params.ec50 <= conc_hi
                if ec50_in_range_norm:
                    ax_norm.axvline(params.ec50, ls=':', alpha=0.4, color=color)
                ax_norm.axhline(0.5, ls=':', alpha=0.2, color='black')  # half-max reference

        # if self.use_log_xscale:
        #     ax_raw.set_xscale('log')
        #     ax_norm.set_xscale('log')
        # Apply log x-scale only for FACS/original log-axis mode, NOT when
        # fit_in_log=True (data are already in log10 space on a linear axis).
        if self.use_log_xscale and not self.fit_in_log:
            ax_raw.set_xscale('log')
            ax_norm.set_xscale('log')

        x_label = (f"log\u2081\u2080({self.conc_label})" if self.fit_in_log
                   else self.conc_label)
        ax_raw.set_xlabel(x_label, fontsize=11)
        ax_norm.set_xlabel(x_label, fontsize=11)

        ax_raw.set_xlabel(self.conc_label, fontsize=11)
        ax_raw.set_ylabel('Expression (log2 RNA/DNA)', fontsize=11)
        ax_raw.set_title(f'{element_id} — Raw expression', fontsize=12)
        ax_raw.legend(fontsize=8)
        ax_raw.grid(True, alpha=0.3)

        ax_norm.set_xlabel(self.conc_label, fontsize=11)
        ax_norm.set_ylabel('Fractional response  (0 = basal, 1 = full effect)', fontsize=11)
        ax_norm.set_title(f'{element_id} — Normalized response', fontsize=12)
        ax_norm.set_ylim(-0.15, 1.15)
        ax_norm.axhline(0, ls='-', lw=0.5, color='black', alpha=0.4)
        ax_norm.axhline(1, ls='-', lw=0.5, color='black', alpha=0.4)
        ax_norm.legend(fontsize=8)
        ax_norm.grid(True, alpha=0.3)

        plt.suptitle(f'{wt_genotype} vs {mutant_genotype}: Dose-Response',
                     fontsize=13, fontweight='bold', y=1.01)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

# ==================== EXAMPLE USAGE ====================

if __name__ == "__main__":
    # ── Example 1: Original FACS workflow (unchanged behavior) ────────────────
    analyzer_facs = DoseResponseAnalyzer(
        fluorescence_data_path='FACSdata.csv',
        expression_data_paths={
            'WT': 'WT_elementExpDF_zscore.csv',
            'H542R': 'H542R_elementExpDF_zscore.csv'
        },
        fit_method='hill',
        use_robust_fitting=True,
        concentration_source='facs'          # default; log x-axis, log10(x+1) linear model
    )
    
    # ── Example 2: EGFP/β-actin protein quantification ─────────────────────────
    # protein_concentrations_for_dose_response.csv generated by
    # jess_analysis_multiGenotype.py with EXPORT_APPROACH = 'EGFP_proxy'
    analyzer_egfp = DoseResponseAnalyzer(
        fluorescence_data_path='protein_concentrations_for_dose_response.csv',
        expression_data_paths={
            'WT': 'WT_elementExpDF_zscore.csv',
            'H542R': 'H542R_elementExpDF_zscore.csv'
        },
        fit_method='hill',
        use_robust_fitting=True,
        concentration_source='egfp_proxy'    # linear x-axis, log10(x) linear model,
                                             # data-adaptive EC50 bounds
    )
    
    # ── Example 3: Isotonic MYT1L/β-actin protein quantification ──────────────
    # Same CSV but generated with EXPORT_APPROACH = 'MYT1L_isotonic'
    analyzer_iso = DoseResponseAnalyzer(
        fluorescence_data_path='protein_concentrations_for_dose_response.csv',
        expression_data_paths={
            'WT': 'WT_elementExpDF_zscore.csv',
            'H542R': 'H542R_elementExpDF_zscore.csv'
        },
        fit_method='hill',
        use_robust_fitting=True,
        concentration_source='myt1l_isotonic'
    )
    
    # ── Shared downstream workflow (works identically for all three) ───────────
    analyzer = analyzer_egfp  # choose which source to use
    
    # Fit all elements
    fitted_params = analyzer.fit_all_elements(
        genotypes=['WT', 'H542R'],
        model='hill',
        n_workers=4
    )
    
    # Compare genotypes
    comparative_results = analyzer.compare_genotypes(
        wt_genotype='WT',
        mutant_genotype='H542R',
        min_r_squared=0.3,
        fold_change_threshold=1.5
    )
    
    # Visualize example element
    # X-axis will automatically be linear (not log) for protein quant sources
    example_element = comparative_results[0].element_id
    analyzer.plot_dose_response_comparison(
        element_id=example_element,
        wt_genotype='WT',
        mutant_genotype='H542R',
        save_path=f'{example_element}_dose_response.png'
    )
    
    # Parameter comparison scatter — standard single-axis plot
    # log_scale will automatically be False for protein quant EC50
    analyzer.plot_parameter_comparison_scatter(
        wt_genotype='WT',
        mutant_genotype='H542R',
        parameter='ec50',
        save_path='ec50_comparison_scatter.png'
    )

    # Parameter comparison scatter — broken-axis version
    # Splits both axes at 100 so the dense cluster (0-100) and outliers (>100)
    # are both legible.  dense_ratio controls how much space the main panel gets.
    analyzer.plot_parameter_comparison_scatter(
        wt_genotype='WT',
        mutant_genotype='H542R',
        parameter='ec50',
        split_axis_threshold=100,   # break point between dense and sparse regions
        dense_ratio=0.70,           # 70% of figure space for the 0-100 region
        save_path='ec50_comparison_scatter_broken.png'
    )
    
    # Export results
    analyzer.export_results(output_dir='dose_response_results')
