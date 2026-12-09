# count_distribution_analysis.py
"""
Comprehensive analysis of barcode and element-level count distributions.

Provides methods for:
1. Histogram/KDE plots for RNA and DNA counts (barcode-level and element-level)
   - Both log scale and linear scale versions
   - EXCLUDES control elements (>7xMotif, >CFH, >LRIG3, basalPromoter)
2. Correlation analysis between barcode counts per element
3. Summary statistics and sequencing depth recommendations
   - Uses ONLY control elements for depth calculations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import gaussian_kde


class CountDistributionAnalyzer:
    """
    Analyze count distributions at barcode and element levels.
    """
    
    def __init__(self, merged_data, data_ids, data_list, 
                 control_elements=['>7xMotif', '>CFH', '>LRIG3', 'basalPromoter']):
        """
        Initialize analyzer.
        
        Parameters
        ----------
        merged_data : np.ndarray
            Count matrix from tmp.mergedData (barcodes x samples)
        data_ids : list
            Barcode/element IDs from tmp.dataIDs
        data_list : list
            Sample names from tmp.dataList
        control_elements : list
            List of control element identifiers to use for depth calculations
            and exclude from distribution plots
        """
        self.merged_data = merged_data
        self.data_ids = data_ids
        self.data_list = data_list
        self.control_elements = control_elements
        
        # Parse barcode and element information
        self._parse_identifiers()
        
        # Identify control vs experimental barcodes/elements
        self._categorize_controls()
        
    def _parse_identifiers(self):
        """
        Parse barcode IDs to extract element IDs and barcode numbers.
        
        Assumes format: elementID_barcodeNumber
        Example: chr10:117792582-117793176_0000
        """
        self.barcode_to_element = {}
        self.element_to_barcodes = {}
        self.barcode_numbers = {}
        
        for bc_id in self.data_ids:
            bc_id_str = bc_id[0] if isinstance(bc_id, (list, tuple)) else bc_id[0]
            
            # Split on last underscore to separate element from barcode
            parts = bc_id_str.rsplit('_', 1)
            if len(parts) == 2:
                element_id = parts[0]
                barcode_num = parts[1]
            else:
                # Fallback if format is different
                element_id = bc_id_str
                barcode_num = '0000'
            
            self.barcode_to_element[bc_id_str] = element_id
            self.barcode_numbers[bc_id_str] = barcode_num
            
            if element_id not in self.element_to_barcodes:
                self.element_to_barcodes[element_id] = []
            self.element_to_barcodes[element_id].append(bc_id_str)
        
        print(f"Parsed {len(self.barcode_to_element)} barcodes")
        print(f"Found {len(self.element_to_barcodes)} unique elements")
        print(f"Average barcodes per element: {len(self.barcode_to_element)/len(self.element_to_barcodes):.1f}")
    
    def _categorize_controls(self):
        """
        Categorize barcodes and elements as control or experimental.
        """
        self.control_barcode_indices = []
        self.experimental_barcode_indices = []
        self.control_element_ids = []
        self.experimental_element_ids = []
        
        # Categorize barcodes
        for i, bc_id in enumerate(self.data_ids):
            bc_id_str = bc_id[0] if isinstance(bc_id, (list, tuple)) else bc_id[0]
            element_id = self.barcode_to_element[bc_id_str]
            
            is_control = any(ctrl in element_id for ctrl in self.control_elements)
            
            if is_control:
                self.control_barcode_indices.append(i)
            else:
                self.experimental_barcode_indices.append(i)
        
        # Categorize elements
        for element_id in self.element_to_barcodes.keys():
            is_control = any(ctrl in element_id for ctrl in self.control_elements)
            
            if is_control:
                self.control_element_ids.append(element_id)
            else:
                self.experimental_element_ids.append(element_id)
        
        print(f"\nControl/Experimental categorization:")
        print(f"  Control barcodes: {len(self.control_barcode_indices)}")
        print(f"  Experimental barcodes: {len(self.experimental_barcode_indices)}")
        print(f"  Control elements: {len(self.control_element_ids)} ({', '.join(self.control_element_ids)})")
        print(f"  Experimental elements: {len(self.experimental_element_ids)}")
    
    def _get_rna_dna_indices(self, dna_keyword='pDNA'):
        """
        Get sample indices for RNA and DNA samples.
        
        Parameters
        ----------
        dna_keyword : str
            Keyword to identify DNA samples (default: 'pDNA')
            All samples WITHOUT this keyword are considered RNA
        
        Returns
        -------
        tuple
            (rna_indices, rna_names, dna_indices, dna_names)
        """
        rna_indices = []
        rna_names = []
        dna_indices = []
        dna_names = []
        
        for i, sample_name in enumerate(self.data_list):
            if dna_keyword in sample_name:
                dna_indices.append(i)
                dna_names.append(sample_name)
            else:
                rna_indices.append(i)
                rna_names.append(sample_name)
        
        print(f"\nSample categorization:")
        print(f"  RNA samples: {len(rna_names)} ({', '.join(rna_names[:3])}{'...' if len(rna_names) > 3 else ''})")
        print(f"  DNA samples: {len(dna_names)} ({', '.join(dna_names)})")
        
        return rna_indices, rna_names, dna_indices, dna_names
    
    def plot_barcode_count_distributions(self, dna_keyword='pDNA', 
                                         plot_type='both', save_path=None):
        """
        Plot histogram and/or KDE for RNA and DNA barcode counts.
        EXCLUDES control elements from plots.
        Creates both log scale and linear scale versions.
        
        Parameters
        ----------
        dna_keyword : str
            Keyword to identify DNA samples (default: 'pDNA')
        plot_type : str
            'histogram', 'kde', or 'both' (default: 'both')
        save_path : str, optional
            Base path to save figures (will append _log.png and _linear.png)
        """
        # Get RNA and DNA indices
        rna_indices, rna_names, dna_indices, dna_names = self._get_rna_dna_indices(dna_keyword)
        
        if len(rna_indices) == 0 or len(dna_indices) == 0:
            print("ERROR: Could not find RNA or DNA samples")
            print(f"Available samples: {self.data_list}")
            return
        
        # Extract counts - ONLY EXPERIMENTAL BARCODES
        rna_counts = self.merged_data[self.experimental_barcode_indices, :][:, rna_indices].flatten()
        dna_counts = self.merged_data[self.experimental_barcode_indices, :][:, dna_indices].flatten()
        
        # Remove zeros for plotting
        rna_counts_nonzero = rna_counts[rna_counts > 0]
        dna_counts_nonzero = dna_counts[dna_counts > 0]
        
        # Create both log and linear scale plots
        for scale in ['log', 'linear']:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            for ax, counts, counts_nz, title, color in zip(
                axes,
                [rna_counts, dna_counts],
                [rna_counts_nonzero, dna_counts_nonzero],
                ['RNA Barcode Counts', 'DNA Barcode Counts'], # ['RNA Barcode Counts (Experimental)', 'DNA Barcode Counts (Experimental)'],
                ['steelblue', 'coral']
            ):
                if plot_type in ['histogram', 'both']:
                    if scale == 'log':
                        # Log-scale histogram
                        bins = np.logspace(0, np.log10(counts_nz.max()), 50)
                    else:
                        # Linear-scale histogram
                        bins = 250
                    
                    ax.hist(counts_nz, bins=bins, alpha=0.6, color=color, 
                           edgecolor='black', label='Histogram')
                
                if plot_type in ['kde', 'both']:
                    if scale == 'log':
                        # KDE on log-transformed data
                        log_counts = np.log10(counts_nz)
                        kde = gaussian_kde(log_counts)
                        x_range = np.linspace(log_counts.min(), log_counts.max(), 1000)
                        kde_values = kde(x_range)
                        
                        # Transform back to original scale for plotting
                        ax2 = ax.twinx()
                        ax2.plot(10**x_range, kde_values, color='darkred', 
                                linewidth=2, label='KDE')
                        ax2.set_ylabel('Density (KDE)', fontsize=11)
                        ax2.legend(loc='upper right')
                    else:
                        # KDE on linear scale
                        kde = gaussian_kde(counts_nz)
                        x_range = np.linspace(counts_nz.min(), counts_nz.max(), 1000)
                        kde_values = kde(x_range)
                        
                        ax2 = ax.twinx()
                        ax2.plot(x_range, kde_values, color='darkred',
                                linewidth=2, label='KDE')
                        ax2.set_ylabel('Density (KDE)', fontsize=11)
                        ax2.legend(loc='upper right')
                
                if scale == 'log':
                    ax.set_xscale('log')
                    ax.set_xlabel('Count (log scale)', fontsize=12)
                else:
                    ax.set_xlabel('Count', fontsize=12)
                
                ax.set_ylabel('Frequency', fontsize=12)
                ax.set_title(f'{title} ({scale.capitalize()} Scale)', 
                            fontsize=13, fontweight='bold')
                ax.grid(True, alpha=0.3)
                
                # Add statistics box
                stats_text = (
                    f'Total barcodes: {len(self.experimental_barcode_indices):,}\n'
                    f'Non-zero: {len(counts_nz):,} ({100*len(counts_nz)/len(counts):.1f}%)\n'
                    f'Mean: {counts_nz.mean():.1f}\n'
                    f'Median: {np.median(counts_nz):.1f}\n'
                    f'Min: {counts_nz.min():.0f}\n'
                    f'Max: {counts_nz.max():.0f}' #\n'
                    # f'Excludes controls'
                )
                ax.text(0.6, 0.98, stats_text, transform=ax.transAxes,
                       verticalalignment='top', fontsize=9,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

                ax.set_xlim(0,2500)
            
            # plt.tight_layout()
            
            if save_path:
                # Add scale suffix to filename
                base_path = save_path.replace('.png', '')
                scale_path = f'{base_path}_{scale}.png'
                plt.savefig(scale_path, dpi=300, bbox_inches='tight')
                print(f"Figure saved to {scale_path}")
            
            # plt.show()
        
        return fig
    
    def plot_element_count_distributions(self, dna_keyword='pDNA',
                                         plot_type='both', save_path=None):
        """
        Plot histogram and/or KDE for RNA and DNA counts collapsed on elements.
        EXCLUDES control elements from plots.
        Creates both log scale and linear scale versions.
        
        Parameters
        ----------
        dna_keyword : str
            Keyword to identify DNA samples (default: 'pDNA')
        plot_type : str
            'histogram', 'kde', or 'both'
        save_path : str, optional
            Base path to save figures (will append _log.png and _linear.png)
        """
        # Get RNA and DNA indices
        rna_indices, rna_names, dna_indices, dna_names = self._get_rna_dna_indices(dna_keyword)
        
        # Collapse counts on elements - ONLY EXPERIMENTAL ELEMENTS
        rna_element_counts = []
        dna_element_counts = []
        
        for element_id in self.experimental_element_ids:
            barcode_list = self.element_to_barcodes[element_id]

            # Get indices of barcodes for this element
            bc_indices = [i for i, bc_id in enumerate(self.data_ids) 
                         if (bc_id[0] if isinstance(bc_id, (list, tuple)) else bc_id[0]) in barcode_list]
            
            # Sum counts across barcodes for this element
            if len(bc_indices) > 0:
                rna_sum = self.merged_data[bc_indices, :][:, rna_indices].sum()
                dna_sum = self.merged_data[bc_indices, :][:, dna_indices].sum()
                
                rna_element_counts.append(rna_sum)
                dna_element_counts.append(dna_sum)
        
        rna_element_counts = np.array(rna_element_counts)
        dna_element_counts = np.array(dna_element_counts)
        
        # Remove zeros
        rna_nz = rna_element_counts[rna_element_counts > 0]
        dna_nz = dna_element_counts[dna_element_counts > 0]
        
        # Create both log and linear scale plots
        for scale in ['log', 'linear']:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            for ax, counts, counts_nz, title, color in zip(
                axes,
                [rna_element_counts, dna_element_counts],
                [rna_nz, dna_nz],
                ['RNA Element Counts', 'DNA Element Counts'], # ['RNA Element Counts (Experimental)', 'DNA Element Counts (Experimental)'],
                ['steelblue', 'coral']
            ):
                if plot_type in ['histogram', 'both']:
                    if scale == 'log':
                        bins = np.logspace(0, np.log10(counts_nz.max()), 50)
                    else:
                        bins = 100
                    
                    ax.hist(counts_nz, bins=bins, alpha=0.6, color=color,
                           edgecolor='black', label='Histogram')
                
                if plot_type in ['kde', 'both']:
                    if scale == 'log':
                        log_counts = np.log10(counts_nz)
                        kde = gaussian_kde(log_counts)
                        x_range = np.linspace(log_counts.min(), log_counts.max(), 1000)
                        kde_values = kde(x_range)
                        
                        ax2 = ax.twinx()
                        ax2.plot(10**x_range, kde_values, color='darkred',
                                linewidth=2, label='KDE')
                        ax2.set_ylabel('Density (KDE)', fontsize=11)
                        ax2.legend(loc='upper right')
                    else:
                        kde = gaussian_kde(counts_nz)
                        x_range = np.linspace(counts_nz.min(), counts_nz.max(), 1000)
                        kde_values = kde(x_range)
                        
                        ax2 = ax.twinx()
                        ax2.plot(x_range, kde_values, color='darkred',
                                linewidth=2, label='KDE')
                        ax2.set_ylabel('Density (KDE)', fontsize=11)
                        ax2.legend(loc='upper right')
                
                if scale == 'log':
                    ax.set_xscale('log')
                    ax.set_xlabel('Count (log scale)', fontsize=12)
                else:
                    ax.set_xlabel('Count', fontsize=12)
                
                ax.set_ylabel('Frequency', fontsize=12)
                ax.set_title(f'{title} ({scale.capitalize()} Scale)', 
                            fontsize=13, fontweight='bold')
                ax.grid(True, alpha=0.3)
                
                stats_text = (
                    f'Total elements: {len(self.experimental_element_ids):,}\n'
                    f'Non-zero: {len(counts_nz):,} ({100*len(counts_nz)/len(counts):.1f}%)\n'
                    f'Mean: {counts_nz.mean():.1f}\n'
                    f'Median: {np.median(counts_nz):.1f}\n'
                    f'Min: {counts_nz.min():.0f}\n'
                    f'Max: {counts_nz.max():.0f}'#\n'
                    #f'Excludes controls'
                )
                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                       verticalalignment='top', fontsize=9,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            # plt.tight_layout()
            
            if save_path:
                base_path = save_path.replace('.png', '')
                scale_path = f'{base_path}_{scale}.png'
                plt.savefig(scale_path, dpi=300, bbox_inches='tight')
                print(f"Figure saved to {scale_path}")
            
            # plt.show()
        
        return fig
    
    def plot_barcode_correlation(self, save_path=None, log_scale=False):
        """
        Correlation plot: number of barcodes per element vs total counts.
        EXCLUDES control elements from plot.
        
        Parameters
        ----------
        save_path : str, optional
            Path to save figure
        log_scale : bool, optional
            If True, use log scale for y-axis (default: False)
        """
        element_data = []
        
        # Only include experimental elements
        for element_id in self.experimental_element_ids:
            barcode_list = self.element_to_barcodes[element_id]
            n_barcodes = len(barcode_list)
            
            # Get total counts across all samples for this element
            bc_indices = [i for i, bc_id in enumerate(self.data_ids)
                         if (bc_id[0] if isinstance(bc_id, (list, tuple)) else bc_id[0]) in barcode_list]
            
            if len(bc_indices) > 0:
                total_counts = self.merged_data[bc_indices, :].sum()
                element_data.append({
                    'element_id': element_id,
                    'n_barcodes': n_barcodes,
                    'total_counts': total_counts
                })
        
        df = pd.DataFrame(element_data)
        
        # Create both linear and log scale versions
        for scale_type in ['linear', 'log']:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Scatter plot
            ax.scatter(df['n_barcodes'], df['total_counts'], 
                      alpha=0.5, s=30, color='steelblue')
            
            # Calculate correlation
            r, p_val = stats.pearsonr(df['n_barcodes'], df['total_counts'])
            
            # Add regression line
            z = np.polyfit(df['n_barcodes'], df['total_counts'], 1)
            p = np.poly1d(z)
            ax.plot(df['n_barcodes'], p(df['n_barcodes']), 
                   'r--', alpha=0.8, linewidth=2, label=f'Linear fit (R={r:.3f})')
            
            ax.set_xlabel('Number of Barcodes per Element', fontsize=12)
            
            if scale_type == 'log':
                ax.set_yscale('log')
                ax.set_ylabel('Total Counts per Element (log scale)', fontsize=12)
                title_suffix = ' (Log Scale)'
            else:
                ax.set_ylabel('Total Counts per Element', fontsize=12)
                title_suffix = ''
            
            # ax.set_title(f'Barcode Count vs Element Total Counts{title_suffix} (Experimental)',
            ax.set_title(f'Barcode Count vs Element Total Counts{title_suffix}', 
                        fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            # Add statistics
            stats_text = (
                f'Elements: {len(df):,}\n'
                f'Pearson R: {r:.3f}\n'
                f'p-value: {p_val:.2e}\n'
                f'Mean barcodes: {df["n_barcodes"].mean():.1f}\n'
                f'Median barcodes: {df["n_barcodes"].median():.0f}\n'
                f'Excludes controls'
            )
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                   verticalalignment='top', fontsize=10,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            # plt.tight_layout()
            
            if save_path:
                base_path = save_path.replace('.png', '')
                scale_path = f'{base_path}_{scale_type}.png'
                plt.savefig(scale_path, dpi=300, bbox_inches='tight')
                print(f"Figure saved to {scale_path}")
            
            # plt.show()
        
        return fig, df
    
    def generate_summary_statistics(self, dna_keyword='pDNA',
                                    target_counts=[10, 20, 30, 40, 50],
                                    alignment_rate=0.6):
        """
        Generate comprehensive summary statistics and sequencing depth recommendations.
        
        Uses ONLY CONTROL ELEMENTS for sequencing depth calculations.
        
        Parameters
        ----------
        dna_keyword : str
            Keyword to identify DNA samples (default: 'pDNA')
        target_counts : list
            Target count thresholds for depth calculation
        alignment_rate : float
            Expected sequencing alignment rate (default: 0.6 = 60%)
        
        Returns
        -------
        pd.DataFrame
            Summary statistics table
        """
        # Get sample indices
        rna_indices, rna_names, dna_indices, dna_names = self._get_rna_dna_indices(dna_keyword)
        
        results = []
        
        # Analyze each condition
        for condition_name, indices in [('RNA', rna_indices), ('DNA', dna_indices)]:
            if len(indices) == 0:
                continue
            
            # ===================================================================
            # EXPERIMENTAL BARCODES/ELEMENTS - for distribution statistics
            # ===================================================================
            exp_bc_counts = self.merged_data[self.experimental_barcode_indices, :][:, indices].flatten()
            exp_bc_counts_nz = exp_bc_counts[exp_bc_counts > 0]
            
            # Element-level statistics (experimental)
            exp_element_counts = []
            for element_id in self.experimental_element_ids:
                bc_idx = [i for i, bc_id in enumerate(self.data_ids)
                         if (bc_id[0] if isinstance(bc_id, (list, tuple)) else bc_id[0]) in self.element_to_barcodes[element_id]]
                if len(bc_idx) > 0:
                    element_sum = self.merged_data[bc_idx, :][:, indices].sum()
                    exp_element_counts.append(element_sum)
            
            exp_element_counts = np.array(exp_element_counts)
            exp_element_counts_nz = exp_element_counts[exp_element_counts > 0]
            
            # ===================================================================
            # CONTROL BARCODES - for depth calculations
            # ===================================================================
            ctrl_bc_counts = self.merged_data[self.control_barcode_indices, :][:, indices].flatten()
            ctrl_bc_counts_nz = ctrl_bc_counts[ctrl_bc_counts > 0]
            
            # Find minimum non-zero count IN CONTROLS
            min_ctrl_bc_count = ctrl_bc_counts_nz.min() if len(ctrl_bc_counts_nz) > 0 else 0
            
            # Calculate total current reads (from all barcodes - control + experimental)
            total_current_reads = self.merged_data[:, indices].sum()
            
            # Sequencing depth recommendations based on CONTROL barcodes
            depth_recs = {}
            for target in target_counts:
                # How many reads needed to bring minimum CONTROL barcode to target
                if min_ctrl_bc_count > 0:
                    fold_increase = target / min_ctrl_bc_count
                    additional_reads = total_current_reads * (fold_increase - 1)
                    # Adjust for alignment rate
                    raw_reads_needed = additional_reads / alignment_rate
                    depth_recs[f'For_{target}_counts'] = raw_reads_needed
                else:
                    depth_recs[f'For_{target}_counts'] = np.nan
            
            # Store experimental barcode stats
            results.append({
                'Condition': condition_name,
                'Level': 'Barcode',
                'Type': 'Experimental',
                'Total_Counts': int(exp_bc_counts.sum()),
                'Mean_Count': exp_bc_counts_nz.mean() if len(exp_bc_counts_nz) > 0 else 0,
                'Median_Count': np.median(exp_bc_counts_nz) if len(exp_bc_counts_nz) > 0 else 0,
                'Min_Count': exp_bc_counts_nz.min() if len(exp_bc_counts_nz) > 0 else 0,
                'Max_Count': exp_bc_counts_nz.max() if len(exp_bc_counts_nz) > 0 else 0,
                'N_Total': len(exp_bc_counts),
                'N_NonZero': len(exp_bc_counts_nz),
                'Pct_NonZero': 100 * len(exp_bc_counts_nz) / len(exp_bc_counts) if len(exp_bc_counts) > 0 else 0,
                **{k: np.nan for k in depth_recs.keys()}  # Don't show depth for experimental
            })
            
            # Store experimental element stats
            results.append({
                'Condition': condition_name,
                'Level': 'Element',
                'Type': 'Experimental',
                'Total_Counts': int(exp_element_counts.sum()),
                'Mean_Count': exp_element_counts_nz.mean() if len(exp_element_counts_nz) > 0 else 0,
                'Median_Count': np.median(exp_element_counts_nz) if len(exp_element_counts_nz) > 0 else 0,
                'Min_Count': exp_element_counts_nz.min() if len(exp_element_counts_nz) > 0 else 0,
                'Max_Count': exp_element_counts_nz.max() if len(exp_element_counts_nz) > 0 else 0,
                'N_Total': len(exp_element_counts),
                'N_NonZero': len(exp_element_counts_nz),
                'Pct_NonZero': 100 * len(exp_element_counts_nz) / len(exp_element_counts) if len(exp_element_counts) > 0 else 0,
                **{k: np.nan for k in depth_recs.keys()}
            })
            
            # Store control barcode stats with depth recommendations
            results.append({
                'Condition': condition_name,
                'Level': 'Barcode',
                'Type': 'Control',
                'Total_Counts': int(ctrl_bc_counts.sum()),
                'Mean_Count': ctrl_bc_counts_nz.mean() if len(ctrl_bc_counts_nz) > 0 else 0,
                'Median_Count': np.median(ctrl_bc_counts_nz) if len(ctrl_bc_counts_nz) > 0 else 0,
                'Min_Count': min_ctrl_bc_count,
                'Max_Count': ctrl_bc_counts_nz.max() if len(ctrl_bc_counts_nz) > 0 else 0,
                'N_Total': len(ctrl_bc_counts),
                'N_NonZero': len(ctrl_bc_counts_nz),
                'Pct_NonZero': 100 * len(ctrl_bc_counts_nz) / len(ctrl_bc_counts) if len(ctrl_bc_counts) > 0 else 0,
                **depth_recs  # Include depth calculations for controls
            })
        
        df = pd.DataFrame(results)
        
        # Print formatted results
        print("\n" + "="*80)
        print("SUMMARY STATISTICS")
        print("="*80)
        print("\nNOTE: Distribution statistics use EXPERIMENTAL elements only.")
        print("      Sequencing depth calculations use CONTROL elements only.")
        print("="*80)
        
        for idx, row in df.iterrows():
            print(f"\n{row['Condition']} - {row['Level']} Level - {row['Type']}:")
            print(f"  Total counts: {row['Total_Counts']:,}")
            print(f"  Mean count: {row['Mean_Count']:.2f}")
            print(f"  Median count: {row['Median_Count']:.2f}")
            print(f"  Min count: {row['Min_Count']:.0f}")
            print(f"  Max count: {row['Max_Count']:.0f}")
            print(f"  Total items: {int(row['N_Total']):,}")
            print(f"  Non-zero items: {int(row['N_NonZero']):,} ({row['Pct_NonZero']:.1f}%)")
            
            if row['Type'] == 'Control' and row['Level'] == 'Barcode':
                print(f"\n  Additional reads needed (at {alignment_rate*100:.0f}% alignment):")
                print(f"  (Based on minimum control barcode count = {row['Min_Count']:.0f})")
                for target in target_counts:
                    col_name = f'For_{target}_counts'
                    if not np.isnan(row[col_name]):
                        print(f"    To achieve {target} min counts: {row[col_name]:,.0f} reads")
        
        print("\n" + "="*80)
        
        return df


# Example usage functions to add to completeWorkflow_v5.py
def run_count_distribution_analysis(tmp, dna_keyword='pDNA',
                                   control_elements=['>7xMotif', '>CFH', '>LRIG3', 'basalPromoter']):
    """
    Run complete count distribution analysis.
    
    Add this function to your workflow after generating tmp.mergedData.
    
    Parameters
    ----------
    tmp : TDMlibrary
        The TDM library object with mergedData, dataIDs, and dataList
    dna_keyword : str
        Keyword to identify DNA samples (default: 'pDNA')
    control_elements : list
        List of control element identifiers
    """
    # Initialize analyzer
    analyzer = CountDistributionAnalyzer(
        merged_data=tmp.mergedData,
        data_ids=tmp.dataIDs,
        data_list=tmp.dataList,
        control_elements=control_elements
    )
    
    # 1. Barcode-level distributions (both log and linear) - EXPERIMENTAL ONLY
    print("\n1. Generating barcode-level count distributions (experimental elements only)...")
    analyzer.plot_barcode_count_distributions(
        dna_keyword=dna_keyword,
        plot_type='both',
        save_path='barcode_count_distributions.png'
    )
    
    # 2. Element-level distributions (both log and linear) - EXPERIMENTAL ONLY
    print("\n2. Generating element-level count distributions (experimental elements only)...")
    analyzer.plot_element_count_distributions(
        dna_keyword=dna_keyword,
        plot_type='both',
        save_path='element_count_distributions.png'
    )
    
    # 3. Barcode correlation analysis (both linear and log) - EXPERIMENTAL ONLY
    print("\n3. Generating barcode correlation plots (experimental elements only)...")
    fig, corr_df = analyzer.plot_barcode_correlation(
        save_path='barcode_correlation.png'
    )
    
    # 4. Summary statistics - USES CONTROLS FOR DEPTH CALCULATIONS
    print("\n4. Generating summary statistics...")
    print("   (Depth calculations based on control elements only)")
    summary_df = analyzer.generate_summary_statistics(
        dna_keyword=dna_keyword,
        target_counts=[10, 20, 30, 40, 50],
        alignment_rate=0.6
    )
    
    # Save summary to CSV
    summary_df.to_csv('count_summary_statistics.csv', index=False)
    print("\nSummary statistics saved to: count_summary_statistics.csv")
    
    return analyzer, summary_df