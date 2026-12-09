# Manuscript display labels (figure text only; IDs/keys stay raw)
import sys; sys.path.insert(0, r"C:\Users\jdlab\Desktop\myt1l\lentiMPRA\sortSeq_all\all_posthoc_and_plotting\update_naming")
from gene_labels import gene_label, condition_label, relabel_conditions


def calculate_motif_volcano_statistics(motif_results, motif_counts=[0,1,2,3,4,5,6,7], conditions_to_compare=None):
    """
    Calculate fold changes and p-values between different motif count groups.
    
    Parameters:
    - motif_results: output from integrated_motif_analysis()
    - motif_counts: list of motif counts to compare (default [0, 4])
    - conditions_to_compare: list of conditions to analyze
    
    Returns:
    - Dictionary with volcano plot statistics for each condition
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import ttest_ind, mannwhitneyu
    
    print("=== CALCULATING MOTIF COUNT VOLCANO STATISTICS ===")
    
    # Extract data
    averaged_expression = motif_results['averaged_expression']
    element_ids = motif_results['element_ids']
    motif_info = motif_results['motif_info']
    condition_names = motif_results['condition_names']
    
    if conditions_to_compare is None:
        conditions_to_compare = condition_names
    
    print(f"Comparing motif counts: {motif_counts}")
    print(f"Conditions: {conditions_to_compare}")
    
    # Group elements by motif count
    elements_by_motif = {}
    for motif_count in motif_counts:
        elements_by_motif[motif_count] = []
        for i, element_id in enumerate(element_ids):
            if motif_info[element_id]['motif_count'] == motif_count:
                elements_by_motif[motif_count].append(i)
        print(f"  {motif_count} motifs: {len(elements_by_motif[motif_count])} elements")
    
    # Calculate statistics for each condition
    volcano_results = {}
    
    for cond_idx, condition in enumerate(condition_names):
        if condition not in conditions_to_compare:
            continue
            
        print(f"\nProcessing condition: {condition}")
        condition_expression = averaged_expression[:, cond_idx]
        
        # Create comparison statistics for all pairwise motif count combinations
        condition_stats = []
        
        for i, motif1 in enumerate(motif_counts):
            for j, motif2 in enumerate(motif_counts):
                if i >= j:  # Only do each comparison once
                    continue
                
                group1_indices = elements_by_motif[motif1]
                group2_indices = elements_by_motif[motif2]
                
                if len(group1_indices) == 0 or len(group2_indices) == 0:
                    continue
                
                group1_exp = condition_expression[group1_indices]
                group2_exp = condition_expression[group2_indices]
                
                # Remove NaN values
                group1_valid = group1_exp[~np.isnan(group1_exp)]
                group2_valid = group2_exp[~np.isnan(group2_exp)]
                
                if len(group1_valid) < 2 or len(group2_valid) < 2:
                    continue
                
                # Calculate fold change (group2 - group1, i.e., higher motif count - lower motif count)
                mean1 = np.mean(group1_valid)
                mean2 = np.mean(group2_valid)
                fold_change = mean2 - mean1  # Log2 fold change (since data is already log2)
                
                # Statistical test
                try:
                    # Use Mann-Whitney U test (non-parametric)
                    u_stat, p_val = mannwhitneyu(group1_valid, group2_valid, alternative='two-sided')
                    log10_pval = -np.log10(p_val) if p_val > 0 else np.nan
                    
                    condition_stats.append({
                        'comparison': f'{motif2} vs {motif1} motifs',
                        'motif1': motif1,
                        'motif2': motif2,
                        'fold_change': fold_change,
                        'log10_pvalue': log10_pval,
                        'pvalue': p_val,
                        'mean1': mean1,
                        'mean2': mean2,
                        'n1': len(group1_valid),
                        'n2': len(group2_valid),
                        'significant': p_val < 0.05
                    })
                    
                except Exception as e:
                    print(f"    Error in comparison {motif1} vs {motif2}: {e}")
        
        volcano_results[condition] = {
            'stats': condition_stats,
            'elements_by_motif': elements_by_motif,
            'condition_expression': condition_expression
        }
    
    return volcano_results


def calculate_open_chromatin_volcano_statistics(open_chrom_results, conditions_to_compare):
    """
    Calculate fold changes and p-values between open chromatin and other 0-motif elements.
    
    Parameters:
    - open_chrom_results: output from run_open_chromatin_analysis()
    - conditions_to_compare: list of conditions to analyze
    
    Returns:
    - Dictionary with volcano plot statistics for each condition
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import mannwhitneyu
    
    print("=== CALCULATING OPEN CHROMATIN VOLCANO STATISTICS ===")
    
    # Extract data
    open_chrom_exp = open_chrom_results['open_chromatin_expression']
    other_zero_exp = open_chrom_results['other_zero_motif_expression']
    sample_names = open_chrom_results['sample_names']
    
    # Group samples by condition
    condition_groups = {}
    for condition in conditions_to_compare:
        indices = []
        for i, sample in enumerate(sample_names):
            if condition in sample:
                indices.append(i)
        condition_groups[condition] = indices
    
    volcano_results = {}
    
    for condition in conditions_to_compare:
        sample_indices = condition_groups[condition]
        
        if len(sample_indices) == 0:
            continue
            
        print(f"\nProcessing condition: {condition}")
        
        # Average across replicates
        if open_chrom_exp.shape[0] > 0:
            open_chrom_condition = np.nanmean(open_chrom_exp[:, sample_indices], axis=1)
            open_chrom_valid = open_chrom_condition[~np.isnan(open_chrom_condition)]
        else:
            open_chrom_valid = np.array([])
            
        if other_zero_exp.shape[0] > 0:
            other_zero_condition = np.nanmean(other_zero_exp[:, sample_indices], axis=1)
            other_zero_valid = other_zero_condition[~np.isnan(other_zero_condition)]
        else:
            other_zero_valid = np.array([])
        
        if len(open_chrom_valid) < 2 or len(other_zero_valid) < 2:
            print(f"  Insufficient data for {condition}")
            continue
        
        # Calculate statistics
        mean_open = np.mean(open_chrom_valid)
        mean_other = np.mean(other_zero_valid)
        fold_change = mean_open - mean_other  # Log2 fold change
        
        try:
            u_stat, p_val = mannwhitneyu(open_chrom_valid, other_zero_valid, alternative='two-sided')
            log10_pval = -np.log10(p_val) if p_val > 0 else np.nan
            
            volcano_results[condition] = {
                'fold_change': fold_change,
                'log10_pvalue': log10_pval,
                'pvalue': p_val,
                'mean_open_chromatin': mean_open,
                'mean_other_zero': mean_other,
                'n_open_chromatin': len(open_chrom_valid),
                'n_other_zero': len(other_zero_valid),
                'significant': p_val < 0.05
            }
            
            print(f"  Open chromatin vs Other 0-motif: FC={fold_change:.3f}, p={p_val:.3e}")
            
        except Exception as e:
            print(f"    Error calculating statistics for {condition}: {e}")
    
    return volcano_results


def create_motif_volcano_plots(volcano_results, plot_title_prefix="Motif Count Comparison"):
    """
    Create volcano plots for motif count comparisons.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("=== CREATING MOTIF VOLCANO PLOTS ===")
    
    conditions = list(volcano_results.keys())
    n_conditions = len(conditions)
    
    if n_conditions == 0:
        print("No conditions to plot")
        return
    
    # Determine layout
    if n_conditions <= 5:
        cols = n_conditions
        rows = 1
    else:
        cols = int(np.ceil(n_conditions / 2))
        rows = 2
    
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 6*rows))
    
    # Handle single subplot case
    if n_conditions == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes if hasattr(axes, '__len__') else [axes]
    else:
        axes = axes.flatten()
    
    for i, condition in enumerate(conditions):
        ax = axes[i]
        stats = volcano_results[condition]['stats']
        
        if not stats:
            ax.text(0.5, 0.5, f'No data for\n{condition_label(condition)}',
                   transform=ax.transAxes, ha='center', va='center')
            ax.set_title(f'{condition_label(condition)}')
            continue
        
        # Extract data for plotting
        fold_changes = [s['fold_change'] for s in stats]
        log10_pvals = [s['log10_pvalue'] for s in stats]
        comparisons = [s['comparison'] for s in stats]
        significant = [s['significant'] for s in stats]
        
        # Plot points
        for j, (fc, log_p, comp, sig) in enumerate(zip(fold_changes, log10_pvals, comparisons, significant)):
            color = 'red' if sig else 'gray'
            alpha = 0.8 if sig else 0.6
            ax.scatter(fc, log_p, c=color, alpha=alpha, s=50)
            
            # Add labels for significant points
            if sig:
                ax.annotate(comp, (fc, log_p), xytext=(5, 5), 
                           textcoords='offset points', fontsize=8, alpha=0.8)
        
        # Add significance threshold
        ax.axhline(y=-np.log10(0.05), color='blue', linestyle='--', alpha=0.7, label='p = 0.05')
        ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        
        # Labels and formatting
        ax.set_xlabel('Log2 Fold Change\n(Higher Motif Count - Lower Motif Count)')
        ax.set_ylabel('-Log10(p-value)')
        ax.set_title(f'{condition_label(condition)}\n{plot_title_prefix}')
        ax.grid(True, alpha=0.3)
        
        # Add summary
        n_sig = sum(significant)
        n_total = len(stats)
        summary_text = f'Comparisons: {n_total}\nSignificant: {n_sig}'
        ax.text(0.02, 0.98, summary_text, transform=ax.transAxes, 
               verticalalignment='top', fontsize=9,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Hide empty subplots
    for i in range(n_conditions, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()


def create_open_chromatin_volcano_plots(volcano_results):
    """
    Create volcano plots for open chromatin vs other 0-motif comparisons.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("=== CREATING OPEN CHROMATIN VOLCANO PLOTS ===")
    
    conditions = list(volcano_results.keys())
    n_conditions = len(conditions)
    
    if n_conditions == 0:
        print("No conditions to plot")
        return
    
    # Simple layout - one point per condition
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    fold_changes = []
    log10_pvals = []
    condition_labels = []
    significant = []
    
    for condition in conditions:
        result = volcano_results[condition]
        fold_changes.append(result['fold_change'])
        log10_pvals.append(result['log10_pvalue'])
        condition_labels.append(condition)
        significant.append(result['significant'])
    
    # Plot points
    for i, (fc, log_p, label, sig) in enumerate(zip(fold_changes, log10_pvals, condition_labels, significant)):
        color = 'red' if sig else 'gray'
        alpha = 0.8 if sig else 0.6
        ax.scatter(fc, log_p, c=color, alpha=alpha, s=100)
        ax.annotate(condition_label(label), (fc, log_p), xytext=(5, 5),
                   textcoords='offset points', fontsize=10, alpha=0.9)
    
    # Add significance threshold
    ax.axhline(y=-np.log10(0.05), color='blue', linestyle='--', alpha=0.7, label='p = 0.05')
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    
    # Labels and formatting
    ax.set_xlabel('Log2 Fold Change\n(Open Chromatin - Other 0-motif)')
    ax.set_ylabel('-Log10(p-value)')
    ax.set_title('Open Chromatin vs Other 0-motif Elements')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def analyze_motif_volcano_plots(motif_results, motif_counts=[0, 4], conditions_to_compare=None):
    """
    Complete workflow for motif count volcano plot analysis.
    
    Parameters:
    - motif_results: from integrated_motif_analysis()
    - motif_counts: list of motif counts to compare (default [0, 4])
    - conditions_to_compare: list of conditions (default: all conditions)
    
    Returns:
    - Dictionary with volcano plot statistics
    """
    
    print("Starting motif count volcano plot analysis...")
    
    # Calculate statistics
    volcano_stats = calculate_motif_volcano_statistics(
        motif_results, motif_counts, conditions_to_compare
    )
    
    if not volcano_stats:
        print("No valid results for motif volcano analysis")
        return None
    
    # Create volcano plots
    create_motif_volcano_plots(volcano_stats, f"Motif Counts: {motif_counts}")
    
    return volcano_stats


def analyze_open_chromatin_volcano_plots(open_chrom_results, conditions_to_compare):
    """
    Complete workflow for open chromatin volcano plot analysis.
    
    Parameters:
    - open_chrom_results: from run_open_chromatin_analysis()
    - conditions_to_compare: list of conditions
    
    Returns:
    - Dictionary with volcano plot statistics
    """
    
    print("Starting open chromatin volcano plot analysis...")
    
    # Calculate statistics
    volcano_stats = calculate_open_chromatin_volcano_statistics(
        open_chrom_results, conditions_to_compare
    )
    
    if not volcano_stats:
        print("No valid results for open chromatin volcano analysis")
        return None
    
    # Create volcano plots
    create_open_chromatin_volcano_plots(volcano_stats)
    
    return volcano_stats


def calculate_expression_vs_shuffled_volcano_statistics(
    normalized_motif_exp, normalized_element_ids, normalization_results,
    sample_names, conditions
):
    """
    Calculate per-element effect size and p-value vs the normalized shuffled distribution.

    For each condition the reference distribution is built by normalizing every
    shuffled element replicate to zero (shuffled_expr - shuffled_mean per sample),
    then pooling across all shuffled elements and replicates in that condition.
    Each test element is compared against this reference using a vectorized
    Welch's t-test (ttest_ind_from_stats), which replaces the previous per-element
    Mann-Whitney U loop and reduces runtime from O(n_elements × n_ref) to O(n_elements).

    Notes
    -----
    With only 2–4 replicates per element, Mann-Whitney U has near-zero statistical
    resolution (n1=2 yields only three distinct p-values). A Welch's t-test is both
    more informative and orders of magnitude faster via full numpy vectorization.

    Parameters
    ----------
    normalized_motif_exp : np.ndarray, shape (n_test_elements, n_samples)
        Test element expression already normalized to shuffled baseline
        (i.e. test_expr - shuffled_mean per replicate).
    normalized_element_ids : list of str
        Element IDs matching rows of normalized_motif_exp.
    normalization_results : dict
        Output of normalize_test_to_shuffled_by_condition().  Must contain:
          'shuffled_expression' : np.ndarray (n_shuffled x n_samples)
          'shuffled_means'      : dict {sample_name -> float}
          'sample_names'        : list of sample names (same order as columns)
    sample_names : list of str
        Full list of sample names matching columns of normalized_motif_exp.
    conditions : list of str
        Condition labels (prefix of each sample name before the first '_').

    Returns
    -------
    dict  {condition_name -> {'stats': list of per-element dicts,
                              'reference_distribution': np.ndarray}}
    """
    import numpy as np
    from scipy.stats import ttest_ind_from_stats

    print("=== CALCULATING EXPRESSION VS SHUFFLED VOLCANO STATISTICS ===")

    # ── Precompute once: pull out arrays and name list ───────────────────────────
    shuffled_expression = normalization_results['shuffled_expression']   # (n_shuf x n_samples)
    shuffled_means      = normalization_results['shuffled_means']        # {sample_name: float}
    norm_sample_names   = normalization_results.get('sample_names', sample_names)

    # Precompute per-sample shuffled mean array aligned to column order — avoids
    # repeated dict lookups inside the condition loop
    shuf_mean_arr = np.array(
        [shuffled_means.get(s, np.nan) for s in norm_sample_names]
    )  # shape (n_samples,)

    # Precompute condition → column index arrays once (numpy arrays for fast slicing)
    condition_col_map = {}
    for condition in conditions:
        idx = np.array(
            [i for i, s in enumerate(norm_sample_names) if s.split('_')[0] == condition],
            dtype=int
        )
        condition_col_map[condition] = idx
        print(f"  {condition}: {len(idx)} replicates → columns {idx.tolist()}")

    # Precompute element ID array for output construction
    element_ids_arr = np.array(normalized_element_ids)

    volcano_results = {}

    for condition in conditions:
        col_indices = condition_col_map[condition]
        if len(col_indices) == 0:
            print(f"  WARNING: no samples found for condition '{condition}' – skipping")
            continue

        print(f"\nProcessing condition: {condition}")

        # ── Reference distribution (precomputed in one vectorized pass) ───────────
        # Subtract per-sample shuffled mean from shuffled expression, then pool.
        # shape: (n_shuffled, n_condition_replicates)
        shuf_cols       = shuffled_expression[:, col_indices]
        shuf_mean_cond  = shuf_mean_arr[col_indices]           # (n_replicates,)
        valid_mean_mask = ~np.isnan(shuf_mean_cond)

        if not valid_mean_mask.any():
            print(f"  WARNING: no valid shuffled means for '{condition}' – skipping")
            continue

        # Subtract mean only for columns with a valid shuffled mean, flatten to 1-D pool
        normed_shuf = shuf_cols[:, valid_mean_mask] - shuf_mean_cond[valid_mean_mask]
        normed_shuf_flat = normed_shuf.ravel()
        reference_distribution = normed_shuf_flat[~np.isnan(normed_shuf_flat)]

        n_ref    = len(reference_distribution)
        ref_mean = float(np.mean(reference_distribution))
        ref_std  = float(np.std(reference_distribution, ddof=1))

        print(f"  Reference: {n_ref} values, mean={ref_mean:.4f}, std={ref_std:.4f}")

        # ── Vectorized element statistics ─────────────────────────────────────────
        # Extract condition submatrix for all elements at once: (n_elements, n_replicates)
        elem_matrix = normalized_motif_exp[:, col_indices]  # (n_elements, n_replicates)

        # Precompute sufficient statistics across replicates — all numpy, no loop
        with np.errstate(all='ignore'):
            elem_means = np.nanmean(elem_matrix, axis=1)                 # (n_elements,)
            elem_stds  = np.nanstd(elem_matrix, axis=1, ddof=1)          # (n_elements,)
            elem_ns    = np.sum(~np.isnan(elem_matrix), axis=1).astype(float)  # (n_elements,)

        # Mask elements with no valid replicates
        valid_mask = elem_ns > 0

        # Guard against zero std (single replicate or identical values) to avoid
        # division by zero in ttest_ind_from_stats
        elem_stds_safe = np.where(elem_stds == 0, 1e-10, elem_stds)

        # Vectorized Welch's t-test: one call for all elements simultaneously
        p_vals = np.full(len(normalized_element_ids), np.nan)
        if valid_mask.any():
            _, p_vals[valid_mask] = ttest_ind_from_stats(
                mean1 = elem_means[valid_mask],
                std1  = elem_stds_safe[valid_mask],
                nobs1 = elem_ns[valid_mask],
                mean2 = ref_mean,
                std2  = ref_std,
                nobs2 = n_ref,
                equal_var=False
            )

        # Vectorized significance and log10 p-value
        with np.errstate(divide='ignore', invalid='ignore'):
            log10_pvals = np.where(p_vals > 0, -np.log10(p_vals), np.nan)

        sig_up   = valid_mask & (elem_means >  0.25) & (p_vals < 0.05)
        sig_down = valid_mask & (elem_means < -0.25) & (p_vals < 0.05)

        # Build output list only for elements with valid data
        valid_indices = np.where(valid_mask)[0]
        element_stats = [
            {
                'element_id'  : element_ids_arr[i],
                'effect_size' : float(elem_means[i]),
                'pvalue'      : float(p_vals[i]),
                'log10_pvalue': float(log10_pvals[i]),
                'sig_up'      : bool(sig_up[i]),
                'sig_down'    : bool(sig_down[i]),
                'n_replicates': int(elem_ns[i])
            }
            for i in valid_indices
        ]

        n_up   = int(sig_up.sum())
        n_down = int(sig_down.sum())
        print(f"  Elements: {len(element_stats)} total | "
              f"{n_up} upregulated | {n_down} downregulated")

        volcano_results[condition] = {
            'stats'                  : element_stats,
            'reference_distribution' : reference_distribution
        }

    return volcano_results


def create_expression_vs_shuffled_volcano_plots(
    volcano_results,
    effect_size_cutoff=0.25,
    pval_cutoff=0.05,
    point_size=8,
    alpha=0.5,
    plot_title_prefix="Expression vs Shuffled Baseline",
    split_axis=False,
    split_axis_threshold=None,
    dense_ratio=0.7
    ):
    """
    Volcano plots for per-element expression vs shuffled baseline, one panel per condition.

    Colour coding
    -------------
      Red  : effect_size >  effect_size_cutoff AND p < pval_cutoff  (significantly up)
      Blue : effect_size < -effect_size_cutoff AND p < pval_cutoff  (significantly down)
      Gray : all other points

    Threshold lines
    ---------------
      Vertical dotted lines at ± effect_size_cutoff
      Horizontal dotted line at -log10(pval_cutoff)

    Parameters
    ----------
    volcano_results : dict
        Output of calculate_expression_vs_shuffled_volcano_statistics().
    effect_size_cutoff : float
        Absolute effect size (log2 units) threshold for the vertical dotted lines.
    pval_cutoff : float
        P-value threshold for the horizontal dotted line.
    point_size, alpha : float
        Scatter aesthetics.
    plot_title_prefix : str
        Prepended to each subplot title.
    split_axis : bool, default False
        When True, split the y-axis (-log10 p-value) at split_axis_threshold so
        that the dense cluster of low-significance points and the sparse high-
        significance outliers are both legible.  Each condition gets a pair of
        stacked panels: a large dense panel (bottom) and a small sparse panel (top).
    split_axis_threshold : float or None, default None
        y-value at which to split.  Defaults to -log10(pval_cutoff) when
        split_axis=True, placing the break exactly at the significance cutoff line.
    dense_ratio : float, default 0.7
        Fraction of each condition's total panel height allocated to the dense
        (below-threshold) panel.  The remainder (1 - dense_ratio) goes to the
        sparse (above-threshold) outlier panel.  Only used when split_axis=True.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    print("=== CREATING EXPRESSION VS SHUFFLED VOLCANO PLOTS ===")

    conditions  = list(volcano_results.keys())
    n_cond      = len(conditions)
    if n_cond == 0:
        print("No conditions to plot")
        return

    log10_thresh = -np.log10(pval_cutoff)
    cols         = min(n_cond, 4)
    cond_rows    = int(np.ceil(n_cond / cols))  # number of condition rows in the grid

    # ── Label constants shared by both code paths ────────────────────────────
    xlabel  = 'Mean Normalized Expression\n[log2(RNA/DNA) − shuffled mean]'
    ylabel  = '−log10(p-value)'
    leg_labels = {
        'gray' : 'Not significant',
        'red'  : f'Up (FC>{effect_size_cutoff}, p<{pval_cutoff})',
        'blue' : f'Down (FC<-{effect_size_cutoff}, p<{pval_cutoff})'
    }

    # ── Helper: draw diagonal break marks at the y-axis cut edge ─────────────
    # Mirrors the _break_marks pattern from dose_response_analyzer_v4.py.
    # ax_bot / ax_top are the dense (bottom) and sparse (top) panels respectively.
    def _y_break_marks(ax_bot, ax_top):
        d  = 0.012          # size of diagonal tick in axes-fraction units
        kw = dict(color='k', clip_on=False, lw=1.2)
        for ax_, y0 in [(ax_bot, 1.0), (ax_top, 0.0)]:
            kw['transform'] = ax_.transAxes
            ax_.plot((-d, +d),         (y0 - d, y0 + d), **kw)
            ax_.plot((1.0 - d, 1.0 + d), (y0 - d, y0 + d), **kw)

    # ── Helper: scatter data onto one axes, layering by colour group ──────────
    def _scatter_on(ax_, effect_sizes, log10_pvals, sig_up, sig_down):
        ns_mask = ~sig_up & ~sig_down
        for mask, c in [(ns_mask, 'gray'), (sig_down, 'blue'), (sig_up, 'red')]:
            if mask.any():
                ax_.scatter(
                    effect_sizes[mask], log10_pvals[mask],
                    c=c, s=point_size, alpha=alpha, linewidths=0,
                    label=leg_labels[c]
                    )

    # ══════════════════════════════════════════════════════════════════════════
    # CODE PATH A – SPLIT AXIS
    # Each condition row is represented by two grid rows: [sparse, dense].
    # GridSpec height_ratios repeat [sparse_ratio, dense_ratio] for each cond row.
    # ══════════════════════════════════════════════════════════════════════════
    if split_axis:
        thr          = split_axis_threshold if split_axis_threshold is not None else log10_thresh
        sparse_ratio = 1.0 - dense_ratio
        pad          = max(thr * 0.04, 0.05)   # gap around the break; floor so pad > 0

        # Collect global y-data range across all conditions for consistent limits
        all_log10p = []
        for cond in conditions:
            stats = volcano_results[cond]['stats']
            if stats:
                all_log10p.extend(
                    s['log10_pvalue'] for s in stats
                    if s['log10_pvalue'] is not None and not np.isnan(s['log10_pvalue'])
                )
        y_min_data = 0.0
        y_max_data = (max(all_log10p) * 1.05) if all_log10p else (thr * 3)

        # x-range: symmetric around zero, same for both panels
        all_es = []
        for cond in conditions:
            stats = volcano_results[cond]['stats']
            if stats:
                all_es.extend(s['effect_size'] for s in stats)
        x_abs_max = max(abs(v) for v in all_es) * 1.08 if all_es else 1.0
        x_lim = (-x_abs_max, x_abs_max)

        # Build height ratio list: [sparse, dense] repeated for each condition row,
        # separated by a small spacer row (ratio ≈ 0.05) between condition rows.
        # Spacer rows get turned into invisible axes and hidden.
        spacer = 0.25
        hr = []
        for r in range(cond_rows):
            hr.extend([sparse_ratio, dense_ratio])
            if r < cond_rows - 1:
                hr.append(spacer)

        n_grid_rows = len(hr)
        fig_h = (dense_ratio + sparse_ratio) * 5.5 * cond_rows   # 5.5 in per cond row
        fig   = plt.figure(figsize=(5.5 * cols, fig_h))
        gs    = fig.add_gridspec(n_grid_rows, cols,
                                 height_ratios=hr,
                                 hspace=0.0, wspace=0.25)

        # Map condition index → (sparse_grid_row, dense_grid_row, col)
        # Spacer rows sit at positions 2, 5, 8, … (every 3rd after position 1)
        def _grid_rows_for_cond(cond_idx):
            r = cond_idx // cols
            c = cond_idx %  cols
            sparse_row = r * 3       # 0, 3, 6, …
            dense_row  = r * 3 + 1
            return sparse_row, dense_row, c

        for cond_idx, condition in enumerate(conditions):
            sparse_row, dense_row, col = _grid_rows_for_cond(cond_idx)
            ax_dense  = fig.add_subplot(gs[dense_row,  col])
            ax_sparse = fig.add_subplot(gs[sparse_row, col], sharex=ax_dense)

            stats = volcano_results[condition]['stats']

            if not stats:
                ax_sparse.set_visible(False)
                ax_dense.text(0.5, 0.5, f'No data\n{condition_label(condition)}',
                  transform=ax_dense.transAxes, ha='center', va='center')
                ax_dense.set_title(condition_label(condition), fontsize=10)
                continue

            effect_sizes = np.array([s['effect_size']  for s in stats])
            log10_pvals  = np.array([s['log10_pvalue'] for s in stats], dtype=float)
            sig_up       = np.array([s['sig_up']       for s in stats])
            sig_down     = np.array([s['sig_down']      for s in stats])

            # ── Draw points on both panels; axis limits clip to their region ──
            _scatter_on(ax_dense,  effect_sizes, log10_pvals, sig_up, sig_down)
            _scatter_on(ax_sparse, effect_sizes, log10_pvals, sig_up, sig_down)

            # ── Axis limits ───────────────────────────────────────────────────
            ax_dense.set_xlim(x_lim)
            ax_sparse.set_xlim(x_lim)
            ax_dense.set_ylim(y_min_data - pad * 0.5, thr + pad)
            ax_sparse.set_ylim(thr - pad, y_max_data)

            # ── Threshold lines ───────────────────────────────────────────────
            # Significance cutoff: draw on dense panel only (sits at/near top edge)
            ax_dense.axhline(y=log10_thresh, color='black', linestyle=':',
                             linewidth=1.2, alpha=0.8)
            # Vertical effect-size cutoffs: draw on both panels
            for ax_ in (ax_dense, ax_sparse):
                ax_.axvline(x= effect_size_cutoff, color='black', linestyle=':',
                            linewidth=1.2, alpha=0.8)
                ax_.axvline(x=-effect_size_cutoff, color='black', linestyle=':',
                            linewidth=1.2, alpha=0.8)
                ax_.grid(True, alpha=0.2)

            # ── Spines ────────────────────────────────────────────────────────
            ax_dense.spines['top'].set_visible(False)
            ax_sparse.spines['bottom'].set_visible(False)

            # ── Ticks ─────────────────────────────────────────────────────────
            ax_sparse.xaxis.set_tick_params(labelbottom=False)
            ax_sparse.tick_params(axis='x', which='both', bottom=False)

            # ── Break marks ───────────────────────────────────────────────────
            _y_break_marks(ax_dense, ax_sparse)

            # ── Labels ────────────────────────────────────────────────────────
            ax_dense.set_xlabel(xlabel, fontsize=9)
            ax_dense.set_ylabel(ylabel, fontsize=9)
            ax_sparse.set_title(f'{plot_title_prefix}\n{condition_label(condition)}',
                                fontsize=10)

            # ── Counts annotation on dense panel ──────────────────────────────
            n_up   = int(sig_up.sum())
            n_down = int(sig_down.sum())
            n_ns   = len(stats) - n_up - n_down
            summary = f'↑ {n_up}   ↓ {n_down}   ns {n_ns}\nn = {len(stats)}'
            ax_dense.text(0.02, 0.98, summary, transform=ax_dense.transAxes,
                          verticalalignment='top', fontsize=8,
                          bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # ── Legend on sparse panel ─────────────────────────────────────────
            ax_sparse.legend(fontsize=7, loc='upper right', framealpha=0.8)

        # Hide unused columns in each spacer/condition row
        for cond_idx in range(n_cond, cond_rows * cols):
            sparse_row, dense_row, col = _grid_rows_for_cond(cond_idx)
            for gr in (sparse_row, dense_row):
                try:
                    fig.add_subplot(gs[gr, col]).set_visible(False)
                except Exception:
                    pass

        # Hide spacer rows that were added for inter-condition spacing
        for r in range(cond_rows - 1):
            spacer_row = r * 3 + 2
            for c in range(cols):
                try:
                    ax_sp = fig.add_subplot(gs[spacer_row, c])
                    ax_sp.set_visible(False)
                except Exception:
                    pass

        plt.subplots_adjust(left=0.1, right=0.97, top=0.95, bottom=0.08)

    # ══════════════════════════════════════════════════════════════════════════
    # CODE PATH B – STANDARD SINGLE AXIS (original behaviour)
    # ══════════════════════════════════════════════════════════════════════════
    else:
        fig, axes = plt.subplots(cond_rows, cols, figsize=(5.5 * cols, 5 * cond_rows))
        axes_flat = np.array(axes).flatten() if n_cond > 1 else [axes]

        for ax_idx, condition in enumerate(conditions):
            ax    = axes_flat[ax_idx]
            stats = volcano_results[condition]['stats']

            if not stats:
                ax.text(0.5, 0.5, f'No data\n{condition_label(condition)}',
                        transform=ax.transAxes, ha='center', va='center')
                ax.set_title(condition_label(condition))
                continue

            effect_sizes = np.array([s['effect_size']  for s in stats])
            log10_pvals  = np.array([s['log10_pvalue'] for s in stats], dtype=float)
            sig_up       = np.array([s['sig_up']       for s in stats])
            sig_down     = np.array([s['sig_down']      for s in stats])

            _scatter_on(ax, effect_sizes, log10_pvals, sig_up, sig_down)

            ax.axhline(y=log10_thresh,         color='black', linestyle=':', linewidth=1.2, alpha=0.8)
            ax.axvline(x= effect_size_cutoff,  color='black', linestyle=':', linewidth=1.2, alpha=0.8)
            ax.axvline(x=-effect_size_cutoff,  color='black', linestyle=':', linewidth=1.2, alpha=0.8)

            n_up   = int(sig_up.sum())
            n_down = int(sig_down.sum())
            n_ns   = len(stats) - n_up - n_down
            summary = f'↑ {n_up}   ↓ {n_down}   ns {n_ns}\nn = {len(stats)} elements'
            ax.text(0.02, 0.98, summary, transform=ax.transAxes,
                    verticalalignment='top', fontsize=8,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_title(f'{plot_title_prefix}\n{condition_label(condition)}',
                         fontsize=10)
            ax.legend(fontsize=7, loc='upper right', framealpha=0.8)
            ax.grid(True, alpha=0.2)

        for ax_idx in range(n_cond, len(axes_flat)):
            axes_flat[ax_idx].set_visible(False)

        plt.tight_layout()

    plt.show()


def analyze_expression_vs_shuffled_volcano(
    normalized_motif_exp, normalized_element_ids, normalization_results,
    sample_names, conditions,
    effect_size_cutoff=0.25,
    pval_cutoff=0.05,
    split_axis=False,
    split_axis_threshold=None,
    dense_ratio=0.7
):
    """
    Complete workflow: compute per-element statistics vs shuffled baseline and plot.

    Parameters
    ----------
    normalized_motif_exp : np.ndarray (elements x samples)
        Test element expression normalized to shuffled baseline.
    normalized_element_ids : list of str
        Element IDs matching rows of normalized_motif_exp.
    normalization_results : dict
        Output of normalize_test_to_shuffled_by_condition().
    sample_names : list of str
        Sample names matching columns of normalized_motif_exp.
    conditions : list of str
        Condition labels.
    effect_size_cutoff : float
        |log2FC| threshold for vertical dotted lines and significance classification.
    pval_cutoff : float
        P-value threshold for horizontal dotted line and significance classification.
    split_axis : bool, default False
        Split the y-axis at the significance threshold to separate the dense
        cluster of non-significant points from sparse high-significance outliers.
    split_axis_threshold : float or None, default None
        y-value at which to split (defaults to -log10(pval_cutoff)).
    dense_ratio : float, default 0.7
        Fraction of panel height for the dense (below-threshold) sub-panel.

    Returns
    -------
    dict  {condition -> {'stats': [...], 'reference_distribution': np.ndarray}}
    """
    print("Starting expression vs shuffled volcano analysis...")

    volcano_stats = calculate_expression_vs_shuffled_volcano_statistics(
        normalized_motif_exp=normalized_motif_exp,
        normalized_element_ids=normalized_element_ids,
        normalization_results=normalization_results,
        sample_names=sample_names,
        conditions=conditions
    )

    if not volcano_stats:
        print("No valid results for expression vs shuffled volcano analysis")
        return None

    create_expression_vs_shuffled_volcano_plots(
        volcano_results=volcano_stats,
        effect_size_cutoff=effect_size_cutoff,
        pval_cutoff=pval_cutoff,
        split_axis=split_axis,
        split_axis_threshold=split_axis_threshold,
        dense_ratio=dense_ratio
    )

    return volcano_stats


#%%
# usage
# For motif count volcano plots (comparing different motif counts)
motif_volcano_results = analyze_motif_volcano_plots(
    motif_results=motif_results,  # from integrated_motif_analysis()
    motif_counts=[0, 1, 2, 3, 4, 5, 6, 7],  # dynamic - can specify any motif counts
    conditions_to_compare= conditions# ['noDox', 'Dox4', 'Dox8']
)
#%%
# For open chromatin volcano plots (open chromatin vs other 0-motif)
open_volcano_results = analyze_open_chromatin_volcano_plots(
    open_chrom_results=open_chrom_results,  # from run_open_chromatin_analysis()
    conditions_to_compare=conditions
)
#%%
# run this if you want to subset a specific element type
unperturbed = pd.read_csv('unperturbed_with_motif.txt', header = None)
# unperturbed = pd.read_csv('openChrom.txt', header = None) 
# unperturbed = pd.read_csv('unperturbed_noMotif.txt', header = None)
unperturbed_noMotif_names = [x[1:] for x in unperturbed[0]] # remove ">"
unperturbed_noMotif_idx = []
unperturbed_noMotif_names_filtered = []
for idx in range(len(normalized_element_ids)):
    if str(normalized_element_ids[idx]) in unperturbed_noMotif_names:
        unperturbed_noMotif_idx.append(idx)
        unperturbed_noMotif_names_filtered.append(normalized_element_ids[idx])
unpert_exp = np.take(normalized_motif_exp, unperturbed_noMotif_idx, axis=0)

# filter full dict
normalization_results_filtered = {}
for key in normalization_results.keys():
    if key == 'normalized_expression':
        normalization_results_filtered[key] = unpert_exp
    elif key == 'test_element_ids':
        normalization_results_filtered[key] = unperturbed_noMotif_names
    elif key == 'test_expression':
        normalization_results_filtered[key] = np.take(normalization_results[key], unperturbed_noMotif_idx, axis=0)
    else:
        normalization_results_filtered[key] = normalization_results[key]

expression_volcano_results = analyze_expression_vs_shuffled_volcano(
    normalized_motif_exp=unpert_exp,       # from completeWorkflow normalization block
    normalized_element_ids=unperturbed_noMotif_names_filtered, # matching element IDs
    normalization_results=normalization_results_filtered,      # full dict from normalize_test_to_shuffled_by_condition()
    sample_names=tmp.dataList,                        # all sample names
    conditions=conditions                             # condition list
)

#%%
# For expression vs shuffled volcano plots (per-element test vs shuffled baseline)
# expression_volcano_results = analyze_expression_vs_shuffled_volcano(
#     normalized_motif_exp=normalized_motif_exp,       # from completeWorkflow normalization block
#     normalized_element_ids=normalized_element_ids,   # matching element IDs
#     normalization_results=normalization_results,      # full dict from normalize_test_to_shuffled_by_condition()
#     sample_names=tmp.dataList,                        # all sample names
#     conditions=conditions                             # condition list
# )
#%%
# Same but with split y-axis: break at the significance cutoff (-log10(0.05) ≈ 1.3)
# to separate the dense non-significant cluster from sparse high-significance outliers.
# Increase dense_ratio (e.g. 0.8) if most points are non-significant and the top
# panel looks too large relative to the data it contains.
# expression_volcano_results_split = analyze_expression_vs_shuffled_volcano(
#     normalized_motif_exp=normalized_motif_exp,
#     normalized_element_ids=normalized_element_ids,
#     normalization_results=normalization_results,
#     sample_names=tmp.dataList,
#     conditions=conditions,
#     split_axis=True,
#     # split_axis_threshold defaults to -log10(pval_cutoff); override if needed:
#     split_axis_threshold=20,
#     dense_ratio=0.7
# )
#%%
# ═══════════════════════════════════════════════════════════════════════════
# ACTIVATED-ELEMENT FOLLOW-UP
#   1) volcano plots with the activated elements ID-labelled (leader lines)
#   2) RFP vs bin1-1 boxplots for those elements
#   3) per-element Welch t-tests + BH FDR
#
# Lives in activated_elements.py next to this file.  volcano.py itself cannot be
# imported (these usage cells run at module level), so the stats function is
# handed in explicitly as volcano_stat_fn.
# ═══════════════════════════════════════════════════════════════════════════
import os, sys

_GA_DIR = r"C:\Users\jdlab\Desktop\myt1l\lentiMPRA\sortSeq_all\G527R_Lib2"
if _GA_DIR not in sys.path:
    sys.path.insert(0, _GA_DIR)

import activated_elements
import importlib
importlib.reload(activated_elements)          # picks up edits without a restart
from activated_elements import (
    run_activated_element_followup,
    create_labeled_volcano_plots,
    collect_activated_elements,
    subset_by_element_ids,
    load_element_id_list,
    compare_two_conditions,
    plot_condition_boxplots,
    plot_significance_counts,
    count_significant_by_condition,
    plot_bin_element_heatmap,
    build_bin_element_matrix,
    count_sign_transitions,
    test_transition_enrichment,
    plot_transition_enrichment,
)

# Directory holding unperturbed_with_motif.txt / unperturbed_noMotif.txt /
# openChrom_v2.txt.  '' means "current working directory".
_ID_DIR = r"C:\Users\jdlab\Desktop\myt1l\lentiMPRA\sortSeq_all\all_posthoc_and_plotting\update_naming"

element_groups = {
    'Unperturbed':            os.path.join(_ID_DIR, 'unperturbed_with_motif.txt'),
    'MYT1L-bound, no motif':  os.path.join(_ID_DIR, 'unperturbed_noMotif.txt'),
    'Open Chromatin Control': os.path.join(_ID_DIR, 'openChrom_v3.txt'),
}

followup = run_activated_element_followup(
    element_groups=element_groups,
    normalized_motif_exp=normalized_motif_exp,
    normalized_element_ids=normalized_element_ids,
    normalization_results=normalization_results,
    sample_names=tmp.dataList,
    conditions=conditions,
    volcano_stat_fn=calculate_expression_vs_shuffled_volcano_statistics,
    effect_size_cutoff=0.25,
    pval_cutoff=0.05,
    cond_a='RFP',
    cond_b='bin1-1',
    # label the SAME element set in every panel so an element can be tracked
    # across the [MYT1L] series ('per_panel' labels only that panel's hits)
    label_mode='union',
    label_elements=None,           # None = label every activated element
    max_labels=None,               # or an int to keep only the top N by p-value
    label_style='trim_motif',      # 'full' | 'trim_motif' | 'locus'
    offset_a=0.0,                  # set to 0.13 to remove the RFP anchor offset
    annotate='p',                  # 'p' | 'bh' | 'stars' | None
    savedir=None,                  # e.g. _GA_DIR to write 300-dpi PNGs
)

# tidy table of every RFP vs bin1-1 test, all three element types
activated_ttests = followup['_combined_ttests']
print(activated_ttests.to_string(float_format=lambda v: f'{v:.4g}'))
# activated_ttests.to_csv(os.path.join(_GA_DIR, 'activated_RFP_vs_bin1-1_ttests.csv'))

#%%
# How many elements are activated / repressed at each [MYT1L] step.
# Horizontal bars, one panel per element type, conditions top-to-bottom in the
# order of `conditions` (increasing [MYT1L]).  Counts come straight from the
# sig_up / sig_down flags behind the volcanoes, so the bars and the red/blue
# points always agree.
sig_counts, _ = plot_significance_counts(
    followup,
    conditions=conditions,       # None = use the volcano_results key order
    style='diverging',           # repressed left of zero, activated right
                                 # 'grouped' = two bars per condition from zero
    value='count',               # 'percent' to normalize by group size
                                 # (214 vs 91 vs 33 elements)
    sharex=True,                 # one x scale across panels
    savepath=None,               # e.g. os.path.join(_GA_DIR, 'sig_counts.png')
)
print(sig_counts.to_string())
# sig_counts.to_csv(os.path.join(_GA_DIR, 'significant_counts_by_condition.csv'))

#%%
# Percent version - use this when comparing the three element types directly,
# since they differ a lot in size.
plot_significance_counts(followup, conditions=conditions, value='percent',
                         title='Significant elements per [MYT1L] condition (%)')

# Counts alone, no plot:
# sig_counts = count_significant_by_condition(followup, conditions=conditions)

#%%
# ── Select elements volcano ─────────────────────────────────────────
# 'unperturbed' has enough activated elements that labelling all of them is
# unreadable.  Two ways to cut it down:
#
#   (a) keep the top N by p-value            -> max_labels=8
#   (b) hand-pick the elements you care about -> label_elements=[...]
#
# With label_elements set, EXACTLY those IDs are labelled on every panel and
# EXACTLY those get boxplots + t-tests.  They need not be significant, so you
# can track any element you like.  A flat list is routed automatically to
# whichever element group contains each ID.
#
# Typical route: run the cell above with the default, read the activated table,
# then paste the IDs you want back in here.
print(followup['Unperturbed']['activated'].to_string())

my_elements = [
    # paste IDs from the table printed above, e.g.
    # 'chr2:11777684-11778278;(88)',
    # 'chr17:24527630-24528224;(338)',
]

followup_picked = run_activated_element_followup(
    element_groups=element_groups,
    normalized_motif_exp=normalized_motif_exp,
    normalized_element_ids=normalized_element_ids,
    normalization_results=normalization_results,
    sample_names=tmp.dataList,
    conditions=conditions,
    volcano_stat_fn=calculate_expression_vs_shuffled_volcano_statistics,
    label_elements=my_elements,
    # per-group sets instead of one flat list:
    # label_elements={'MYT1L-bound, with motif': my_elements,
    #                 'Open chromatin': ['chr1:23921822-23922416']},
    annotate='p',
)

#%%
# Option (a): keep every group on the automatic set, just cap how many are
# labelled per panel.  Boxplots follow the same capped set.
followup_top8 = run_activated_element_followup(
    element_groups=element_groups,
    normalized_motif_exp=normalized_motif_exp,
    normalized_element_ids=normalized_element_ids,
    normalization_results=normalization_results,
    sample_names=tmp.dataList,
    conditions=conditions,
    volcano_stat_fn=calculate_expression_vs_shuffled_volcano_statistics,
    label_mode='union',
    max_labels=8,
)

#%%
# Same, but with the known +0.13 RFP normalization offset removed from the RFP
# replicates before testing.  Compare against the run above: differences that
# survive here are the ones not explained by the CPM-composition artifact.
followup_offsetCorrected = run_activated_element_followup(
    element_groups=element_groups,
    normalized_motif_exp=normalized_motif_exp,
    normalized_element_ids=normalized_element_ids,
    normalization_results=normalization_results,
    sample_names=tmp.dataList,
    conditions=conditions,
    volcano_stat_fn=calculate_expression_vs_shuffled_volcano_statistics,
    label_mode='union', max_labels=None,
    # label_elements=my_elements,   # or restrict to the hand-picked set
    offset_a=0.0,
)

#%%
# Split-axis version of the labelled volcanoes for one element type.
# Lower dense_ratio so the sparse (upper) panel has room for the labels.
_grp = 'MYT1L-bound, with motif'
create_labeled_volcano_plots(
    followup[_grp]['volcano_stats'],
    plot_title_prefix=f'{_grp}\nvs shuffled baseline',
    split_axis=True,
    split_axis_threshold=20,
    dense_ratio=0.58,
    label_mode='union',
    max_labels=8,
    # label_mode='given', label_elements=my_elements,   # hand-picked instead
)

#%%
# Manual route: label / box-plot an explicit element list of your choosing.
# my_ids = ['chr2:11777684-11778278;(88)', 'chr17:24527630-24528224;(338)']
# sub_exp, sub_ids, sub_norm = subset_by_element_ids(
#     load_element_id_list(os.path.join(_ID_DIR, 'unperturbed_with_motif.txt')),
#     normalized_motif_exp, normalized_element_ids, normalization_results)
# vstats = calculate_expression_vs_shuffled_volcano_statistics(
#     sub_exp, sub_ids, sub_norm, tmp.dataList, conditions)
# create_labeled_volcano_plots(vstats, label_mode='given', label_elements=my_ids)
# tt = compare_two_conditions(sub_exp, sub_ids, tmp.dataList, my_ids,
#                             cond_a='RFP', cond_b='bin1-1')
# plot_condition_boxplots(sub_exp, sub_ids, tmp.dataList, my_ids, stats_df=tt)


#%%
# ── Bin x element heatmap, clustered by element type ─────────────────────────
# One column per element (no IDs drawn), one row per sorted bin.  Columns are
# blocked by element type in the order of `element_groups` and, inside each
# block, sorted from lowest to highest RFP expression - so the top row runs
# dark-to-light left-to-right within every block and the rows below show what
# each element does as [MYT1L] rises.
#
# The three ID lists are NOT disjoint: 32 of the 33 openChrom_v2 elements are
# also in unperturbed_noMotif.  overlap='keep' (default) draws those in both
# blocks so each block keeps the size it has everywhere else in this analysis
# (214 / 91 / 33); overlap='first' would collapse 'Open chromatin' to a single
# column.
heat, heat_fig = plot_bin_element_heatmap(
    element_groups=element_groups,
    normalized_motif_exp=normalized_motif_exp,
    normalized_element_ids=normalized_element_ids,
    normalization_results=normalization_results,
    sample_names=tmp.dataList,
    conditions=conditions,         # rows, top to bottom; None = all conditions
    value_source='normalized',     # 'raw' = log2(RNA/DNA) before the shuffled
                                   # -mean subtraction
    agg='mean',                    # 'median' to collapse replicates robustly
    sort_by='RFP',                 # or 'mean' across the plotted bins
    sort_ascending=True,           # lowest RFP expression on the left
    overlap='keep',                # 'first' = each element in one block only
    drop_all_nan=True,             # omit elements NaN in every bin (grey columns)
    offset_a=0.0,                 # remove the RFP anchor offset from the RFP
                                   # row; 0.0 to leave it in.  This also moves
                                   # the repressed/activated split of the RFP
                                   # start state in the transition table.
    print_transitions=True,        # repressed/activated transition counts
    transition_start='RFP',
    transition_end=None,           # None = last bin (bin2-3); 'each' = a table
                                   # per bin; or a bin name / list of names
    # cmap='RdBu_r',
    cmap='viridis',
    # robust=(2, 98),                # colour limits from these percentiles
    # vmin=-1.5, vmax=1.5,         # or fix them by hand
    savepath=None,                 # e.g. os.path.join(_GA_DIR, 'bin_element_heatmap.png')
)

# The matrix behind the figure, columns already in plot order:
print(heat['matrix'].shape, heat['blocks'])
# heat['matrix'].to_csv(os.path.join(_GA_DIR, 'bin_element_matrix.csv'))
# heat['order'] carries element_id / group / sort_value per column, plus a
# transition_to_<bin> class per element for every transition table printed.

# Transition tables for every [MYT1L] step without redrawing the heatmap:
# trans = count_sign_transitions(heat, start_condition='RFP', end_conditions='each')
# trans['bin1-1']              # one DataFrame per end bin
# heat['order'][heat['order']['transition_to_bin2-3'] == 'Repressed -> activated']

#%%
# Ungrouped version: every element in one block, sorted by RFP across the whole
# set.  Each element appears ONCE - the 32 IDs shared by unperturbed_noMotif
# and openChrom_v2 are not duplicated as they are in the grouped panel - so n
# is the number of unique elements.  The transition table printed with it has
# a single 'All elements' column.  heat_all['order']['element_types'] records
# which ID list(s) each column came from.
heat_all, heat_all_fig = plot_bin_element_heatmap(
    element_groups=element_groups,
    normalized_motif_exp=normalized_motif_exp,
    normalized_element_ids=normalized_element_ids,
    normalization_results=normalization_results,
    sample_names=tmp.dataList,
    conditions=conditions,
    value_source='normalized',
    group_by_type=False,           # one pooled block, no type bar
    sort_by='RFP',
    offset_a=0.0,                 # keep matched to the grouped panel above
    cmap='viridis',
    savepath=None,                 # e.g. os.path.join(_GA_DIR, 'bin_element_heatmap_ungrouped.png')
)
# Use `heat` (grouped), not `heat_all`, for test_transition_enrichment - it
# compares element types.

#%%
# ── Hierarchically clustered, no type grouping ──────────────────────────────
# Orders the columns by how each element behaves ACROSS the bins instead of
# ranking them by their RFP value, so elements with a similar response sit
# together.  Rows stay in [MYT1L] order - only columns are clustered.
#
#   cluster_on='values' : level and shape together (elements that are high
#                         everywhere cluster apart from ones that are low)
#   cluster_on='delta'  : change from the first bin (RFP), so an element is
#                         placed by its RESPONSE regardless of baseline
#   cluster_on='zscore' : shape only, each element standardised
#
# n_clusters cuts the tree and adds a colour strip + heat_cl['order']['cluster'].
heat_cl, heat_cl_fig = plot_bin_element_heatmap(
    element_groups=element_groups,
    normalized_motif_exp=normalized_motif_exp,
    normalized_element_ids=normalized_element_ids,
    normalization_results=normalization_results,
    sample_names=tmp.dataList,
    conditions=conditions,
    group_by_type=False,           # single tree over every element
    sort_by='cluster',
    cluster_on='values',            # 'values' | 'delta' | 'zscore'
    cluster_metric='euclidean',    # 'correlation' = shape only
    cluster_method='average',      # 'ward' | 'complete' | 'single' | ...
    optimal_leaf_order=True,
    n_clusters=4,                  # None = order only, no strip
    show_dendrogram=True,
    offset_a=0.0,
    cmap='viridis',
    savepath=None,                 # e.g. os.path.join(_GA_DIR, 'bin_element_heatmap_clustered.png')
)

# Which elements landed in each cluster, and what each cluster is made of:
print(heat_cl['order'].groupby('cluster')['element_types'].value_counts()
      .unstack(fill_value=0).to_string())
# heat_cl['order'].to_csv(os.path.join(_GA_DIR, 'clustered_element_order.csv'))

# Cluster within each element type instead (keeps the type blocks):
# plot_bin_element_heatmap(..., group_by_type=True, sort_by='cluster',
#                          n_clusters=3)   # 3 clusters PER type

#%%
# Same panel on the un-normalized values, sorted by each element's mean across
# all bins instead of by RFP alone.
plot_bin_element_heatmap(
    element_groups=element_groups,
    normalized_motif_exp=normalized_motif_exp,
    normalized_element_ids=normalized_element_ids,
    normalization_results=normalization_results,
    sample_names=tmp.dataList,
    conditions=conditions,
    value_source='raw',            # centre_zero switches off automatically
    cmap='viridis',
    sort_by='mean',
    title='Per-element expression across sorted bins (un-normalized)',
)


#%%
# ── Is any transition class enriched in one element type? ───────────────────
# Per class and element type: that type vs every element outside it, Fisher's
# exact test (two-sided), Benjamini-Hochberg across all class x type tests.
# Uses the values drawn in `heat` above (all-NaN elements removed, RFP offset
# applied), so re-run the heatmap cell first if you change offset_a.
#
# 32 of the 33 openChrom_v2 elements are also in unperturbed_noMotif, so the
# 'no motif' and 'Open chromatin' rows test almost the same elements and will
# look alike; the with-motif row is the one that carries independent signal.
from activated_elements import test_transition_enrichment, plot_transition_enrichment
enrich = test_transition_enrichment(
    heat,
    end_condition=None,            # None = last bin (bin2-3); or e.g. 'bin1-1'
    start_condition='RFP',
    within_start_state=False,      # all six classes share one denominator
    alpha=0.05,
)
plot_transition_enrichment(
    enrich,
    savepath=None,                 # e.g. os.path.join(_GA_DIR, 'transition_enrichment_bin2-3.png')
)
# enrich.to_csv(os.path.join(_GA_DIR, 'transition_enrichment_bin2-3.csv'))

#%%
# Same test with the start state held fixed: each class is compared only among
# elements that start on the same side of 0 in RFP.  With the shared
# denominator above, a type that merely starts with more elements below 0
# shows every 'Repressed -> ...' class as enriched; this version asks whether
# the types differ in what happens once they start there.
enrich_ws = test_transition_enrichment(heat, within_start_state=True)
plot_transition_enrichment(enrich_ws)

# One end bin at a time; to walk the [MYT1L] series:
# for b in conditions[1:]:
#     plot_transition_enrichment(test_transition_enrichment(heat, end_condition=b))
