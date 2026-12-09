'''
This script builds a class object for expression of the library.
Uses counts matrix to generate expression as log2(RNA/DNA).
Requires that count data is in this format: element_name\tcount (see TDM_lib_setup.py)
    - additionally, it must be loaded via numpy.loadtxt()
'''

#import cython # try cythonizing the syntax at some point (vs. normal python syntax)
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu
from scipy.stats import pearsonr
import matplotlib.pyplot as plt 
import seaborn as sns

import sys; sys.path.insert(0, r"C:\Users\jdlab\Desktop\myt1l\lentiMPRA\sortSeq_all\2B11_Lib2\claude_code\update_naming")
from gene_labels import condition_label, relabel_conditions

# function for numpy unique without sorting values
def unique_no_sort(arr):
    unique, index = np.unique(arr, return_index=True)
    return unique[np.argsort(index)]

class libraryExpression(object):

    def __init__(self, sampleNames, sampleList, DNA=None, cpm_val=None, exp=None):
        self.sampleNames = sampleNames # name of sample (for use with a single sample) or list of samples (multiple conditions)
        self.sampleList = sampleList # takes a list of sample data (defined later as list of cpm values)

    
    def cpm(self):
        '''
        Normalizes counts for sequencing depth in cpm for each replicate.
        '''
        cpm_sample = ((10**6)*self.sampleList[:,0])/np.nansum(self.sampleList[:,0]) # treats NaN as 0
        cpm_sample = cpm_sample.reshape(cpm_sample.shape[0],1)
        for col in range(1, self.sampleList.shape[1]): 
            cpm_val = ((10**6)*self.sampleList[:,col])/np.nansum(self.sampleList[:,col])
            cpm_val = cpm_val.reshape(cpm_val.shape[0],1)
            cpm_sample = np.hstack((cpm_sample, cpm_val))

        self.cpm_val = cpm_sample

    def cpmPseudocount(self, pseudocount=0.01):
        '''
        Normalizes counts for sequencing depth in cpm for each replicate.
        Adds a pseudocount to NaN values before normalization.
        
        Parameters:
        - pseudocount: value to replace NaN values with (default: 0.01)
        '''
        # Make a copy of the data to avoid modifying the original
        count_data = self.sampleList.copy()
        
        # Replace NaN values with pseudocount
        count_data = np.where(np.isnan(count_data), pseudocount, count_data)
        
        # Calculate CPM for first column
        cpm_sample = ((10**6) * count_data[:,0]) / np.sum(count_data[:,0])  # using np.sum instead of np.nansum since we replaced NaNs
        cpm_sample = cpm_sample.reshape(cpm_sample.shape[0], 1)
        
        # Calculate CPM for remaining columns
        for col in range(1, count_data.shape[1]): 
            cpm_val = ((10**6) * count_data[:,col]) / np.sum(count_data[:,col])
            cpm_val = cpm_val.reshape(cpm_val.shape[0], 1)
            cpm_sample = np.hstack((cpm_sample, cpm_val))

        self.cpm_val = cpm_sample
        
        # Optional: Print info about pseudocount application
        nan_count = np.isnan(self.sampleList).sum()
        if nan_count > 0:
            print(f"Applied pseudocount of {pseudocount} to {nan_count} NaN values")
        else:
            print("No NaN values found in count data")

    def cpmPseudocount_conditional(self, groups, minSamples=1, minCounts=1):
        '''
        Adds a pseudocount of 1 only if a condition has >= minSamples 
        with counts < minCounts for a given element.
        
        groups: list/array of condition names mapping to columns in sampleList
        minSamples: minimum number of replicates in a condition that must be below threshold
        minCounts: the count threshold for defining a "low count" entry
        '''
        # Create a working copy of the data (as floats for calculation)
        modified_data = self.sampleList.copy().astype(float)
        
        # Get unique condition names
        unique_groups = unique_no_sort(groups)
        
        # Iterate through each condition group
        for group in unique_groups:
            # Find indices of columns belonging to this condition
            indices = [i for i, g in enumerate(groups) if g == group]
            group_data = self.sampleList[:, indices]
            
            # Identify rows where replicates meeting "low count" criteria >= minSamples
            # Boolean mask of shape (n_elements,)
            low_count_mask = np.sum(group_data < minCounts, axis=1) >= minSamples
            
            # For rows meeting the criteria, add +1 to the entries that are below minCounts
            # We iterate through the columns of the specific group
            for col_idx in indices:
                # Target: (rows meeting group criteria) AND (specific cell is < minCounts)
                update_mask = low_count_mask & (self.sampleList[:, col_idx] < minCounts)
                modified_data[update_mask, col_idx] += 1

        # Calculate CPM using the modified counts and original library sizes
        cpm_results = np.zeros_like(modified_data)
        for col in range(modified_data.shape[1]):
            lib_size = np.nansum(self.sampleList[:, col])
            if lib_size > 0:
                cpm_results[:, col] = (10**6 * modified_data[:, col]) / lib_size
            else:
                cpm_results[:, col] = 0.0
                
        self.cpm_val = cpm_results
        return self.cpm_val

    def normalize(self):
        '''
        Normalize RNA counts to DNA counts.
        This requires that "DNA" be in the sample name (either upper or lower case is acceptable).
        CORRECTED VERSION with proper broadcasting and error handling.
        '''
        # Find DNA and RNA sample indices
        DNAidx = [key for key, val in enumerate(self.sampleNames) if 'DNA' in str.upper(val)]
        RNAidx = [key for key, val in enumerate(self.sampleNames) if 'DNA' not in str.upper(val)]
        
        # Error checking
        if not DNAidx:
            raise ValueError("No DNA samples found in sampleNames. DNA samples must contain 'DNA' in their name.")
        if not RNAidx:
            raise ValueError("No RNA samples found in sampleNames.")
        
        print(f"Found {len(DNAidx)} DNA samples: {[self.sampleNames[i] for i in DNAidx]}")
        print(f"Found {len(RNAidx)} RNA samples: {[self.sampleNames[i] for i in RNAidx]}")
        
        # Extract DNA counts and handle zeros
        DNAcounts = self.cpm_val[:, DNAidx]
        DNAcounts = np.where(DNAcounts == 0, np.nan, DNAcounts)
        print('DNA zero counts after conversion:', np.any(DNAcounts == 0))
        
        # Calculate mean DNA with proper handling of NaN
        meanDNA = np.nanmean(DNAcounts, axis=1)
        
        # Check for problematic DNA values
        problematic_dna = np.isnan(meanDNA) | (meanDNA <= 0)
        if np.any(problematic_dna):
            print(f"Warning: {problematic_dna.sum()} elements have problematic DNA values (NaN or ≤0)")
        
        # Extract RNA counts and handle zeros
        RNAcounts = self.cpm_val[:, RNAidx]
        RNAcounts = np.where(RNAcounts == 0, np.nan, RNAcounts)
        print('RNA zero counts after conversion:', np.any(RNAcounts == 0))
        
        # CORRECTED: Proper broadcasting for normalization
        # Reshape meanDNA for broadcasting across RNA samples
        meanDNA_broadcast = meanDNA.reshape(-1, 1)  # Convert to column vector
        
        # Perform log2 normalization with proper broadcasting
        RnaDnaNorm = np.log2(RNAcounts / meanDNA_broadcast)
        
        # Handle infinite values that can occur from very small denominators
        inf_mask = np.isinf(RnaDnaNorm)
        if np.any(inf_mask):
            inf_count = inf_mask.sum()
            print(f"Warning: {inf_count} infinite values detected and converted to NaN")
            RnaDnaNorm[inf_mask] = np.nan
        
        print(f"Final expression matrix shape: {RnaDnaNorm.shape}")
        print(f"NaN values in final expression: {np.isnan(RnaDnaNorm).sum()}")
        
        self.exp = RnaDnaNorm

        self.exp = RnaDnaNorm

    def BCoutlier(self, dataIDs, cpm = False):
        '''
        This function looks at the BC cpm distribution for a given element for the purpose of removing outliers.
        Outliers are kept based on z-scores between the 5th and 95th percentile of expression values.
        If cpm==False, then expression (RNA/DNA) will be used. If True, then cpm values will be used. 
        '''
        if cpm == False:
            data = self.exp
        else:
            data = self.cpm_val

        # group IDs by substring; only works if your elements are named with element with _1, _2, etc. at the end
        # substrings = np.unique(['_'.join(x.split('_')[:-1]) for x in dataIDs[:,0]]) #OG
        substrings = unique_no_sort(['_'.join(x.split('_')[:-1]) for x in dataIDs[:,0]])
        # if you're concerned about sorting of the unique array, use the line below
        # However, if you're dataIDs are already sorted when generating your reference sequences, this should not be an issue
        # substrings, substringsIDX = np.unique(['_'.join(x.split('_')[:-1]) for x in dataIDs[:,0]], return_index = True)
        
        # initialize array for zscore filtered BC expression values
        # make this a class object at some point
        BCexp = np.zeros([data.shape[0], data.shape[1]], dtype = float) # give the array shape
        
        # loop through dimension 2 of expression data (i.e. samples)
        for dim in range(data.shape[1]):
            stackExp = np.zeros((0, 1)) # temporary array for vertically stacking expression values for samples
            for ID in substrings:
                tmpExp = []
                for BC, val in zip(dataIDs, data[:,dim]):
                    if '_'.join(BC[0].split('_')[:-1]) == ID:
                        tmpExp.append(val)
                tmpExp = np.asarray(tmpExp)
                
                # remove nan values for zscore calculation but remember the index for non-nan values
                idxKeep = [foo for foo,bar in enumerate(~np.isnan(tmpExp)) if bar]
                floatVals = ~np.isnan(tmpExp)
                expFilt = tmpExp[~np.isnan(tmpExp)]

                # catch edge cases where there are 0 counts for all BC's of that element
                if len(expFilt) == 0:
                    print('all nan')
                    stackExp = np.vstack((stackExp, tmpExp.reshape(tmpExp.shape[0], 1)))
                else:
                    zscores = stats.zscore(expFilt)
                    # convert values outside of the 5-95th percentile to nan
                    fifth = np.quantile(zscores, 0.05)
                    ninetyfifth = np.quantile(zscores, 0.95)
                    zscoreKeep = [x for x,y in zip(idxKeep, zscores) if fifth < y < ninetyfifth]
                    convert = [tmpExp[x] if floatVals[y] == True and y in zscoreKeep else np.nan for x,y in zip(range(tmpExp.shape[0]), range(len(floatVals)))]

                    # change class of convert and reshape to stack with BCexp
                    convert = np.asarray(convert).reshape(len(convert), 1)
                    stackExp = np.vstack((stackExp, convert))

            print(dim)
            # rebuild expression array with zscore filtered values
            BCexp[:,dim] = stackExp[:,0]
        print(BCexp.shape)

        self.filteredBCexp = BCexp

    def collapse(self, dataID, names, counts, useMean=False):
        '''
        Function that collapses BC counts into per element counts (i.e. mean of cpm)
        Requires BC/element names (i.e. TDM_lib_setup.dataList)
        Keep in mind this will still have DNA data in it.
        Alternatively, do I do this with expression values?
        '''
        exp = counts

        # make sure there are the same number of data columns and sample names
        #assert self.exp.shape[1] == len(names), 'Expression data dimension does not match length of sample names.'
        
        # group IDs by substring; only works if your elements are named with element with _1, _2, etc. at the end
        # substrings = np.unique(['_'.join(x.split('_')[:-1]) for x in dataID[:,0]]) #OG
        substrings = unique_no_sort(['_'.join(x.split('_')[:-1]) for x in dataID[:,0]])
        # initialize array for element collapsed expression values
        # make this a class object at some point
        #elementExp = np.zeros([1,self.exp.shape[1]], dtype = float) # give the array shape
        elementExp = np.zeros([1, exp.shape[1]], dtype = float)

        # calculate element-wise mean
        for substr in substrings:
            keep = [] # remember indexes of data that are all BCs of the same element
            #for ID,idx in zip(dataID, range(self.exp.shape[0])):
            for ID,idx in zip(dataID, range(exp.shape[0])):
                if substr == '_'.join(ID[0].split('_')[:-1]):
                    keep.append(idx)
            # subset BCs for a single element and average expression for each sample
            # subData = np.take(self.exp, keep)#.reshape(len(keep), self.exp.shape[1])
            #subData = np.array(self.exp[keep[0]], dtype = float).reshape(1, self.exp.shape[1]) # add first entry to give shape to array
            subData = np.array(exp[keep[0]], dtype = float).reshape(1, exp.shape[1])
            for idx in keep[1:]: # already added first entry
                #tmpData = np.array(self.exp[idx], dtype = float).reshape(1, self.exp.shape[1])
                tmpData = np.array(exp[idx], dtype = float).reshape(1, exp.shape[1])
                #subData = np.vstack((subData, self.exp[idx]))
                subData = np.vstack((subData, exp[idx]))
            #subData = np.nanmean(subData, axis = 0).reshape(1, self.exp.shape[1]) # ignore nan values
            if useMean:
                subData = np.nanmean(subData, axis = 0).reshape(1, exp.shape[1])
            else:
                subData = np.nanmedian(subData, axis = 0).reshape(1, exp.shape[1])
            elementExp = np.vstack((elementExp, subData))
        
        return elementExp[1:,:], substrings # do not return initial entry of zero values

    def enhanced_collapse(self, dataID, names, filtered, counts, elementExp, substrings): # need to change elementExp at some point since that's actually cpm now
        # Your existing collapse code...
        exp = counts # need to change this naming scheme too
        # Additional metrics
        intensity_data = elementExp  # Your current output

        # Calculate expression capacity (total per reporter)
        capacity_data = np.zeros([1, exp.shape[1]], dtype=float)
        recruitment_data = np.zeros([1, exp.shape[1]], dtype=float)

        for substr in substrings:
            keep = []
            for ID, idx in zip(dataID, range(exp.shape[0])):
                if substr == '_'.join(ID[0].split('_')[:-1]):
                    keep.append(idx)

            subData = np.array(exp[keep[0]], dtype=float).reshape(1, exp.shape[1])
            for idx in keep[1:]:
                tmpData = np.array(exp[idx], dtype=float).reshape(1, exp.shape[1])
                subData = np.vstack((subData, exp[idx]))

            # Intensity (your current method)
            intensity = np.nanmean(subData, axis=0).reshape(1, exp.shape[1])

            # Capacity (total expression)
            capacity = np.nansum(subData, axis=0).reshape(1, exp.shape[1])

            # Recruitment (active barcodes)
            recruitment = np.sum(~np.isnan(subData), axis=0).reshape(1, exp.shape[1])

            intensity_data = np.vstack((intensity_data, intensity))
            capacity_data = np.vstack((capacity_data, capacity))
            recruitment_data = np.vstack((recruitment_data, recruitment))

        return {
            'intensity': intensity_data[1:,:],  # Your current output
            'capacity': capacity_data[1:,:],    # NEW: Total expression
            'recruitment': recruitment_data[1:,:],  # NEW: Active barcodes
            'substrings': substrings
        }

    def motifCountExp():
        '''
        Function to look at expression by motif count in an element.
        '''
        return []

    @staticmethod
    def correlation(x,sample,limit=False,limitVal=None):
    #def correlation(x,y,sampleNames=sampleNames): 
        def pearson_corr(x, y, ax=None, **kws):

            #if len(sampleList) < 2:
            #   print('Cannot run correlations with one sample. Pearson correlations will not be computed.')
            #else:

            """Plot the correlation coefficient in the top left hand corner of a plot."""

            # Identify indices where either x or y is NaN or inf
            nan_inf_mask = np.logical_or(np.isnan(x), np.isinf(x)) | np.logical_or(np.isnan(y), np.isinf(y))

            # Filter out NaN and inf values
            x_filtered = x[~nan_inf_mask]
            y_filtered = y[~nan_inf_mask]

            # if len(x_filtered) < 2 or len(y_filtered) < 2:
            #   return np.nan, np.nan

            # r, _ = pearsonr(x, y)
            r, _ = pearsonr(x_filtered, y_filtered)
            ax = ax or plt.gca()
            ax.annotate(f'r = {r:.2f}', xy=(.1, .9), size=15, xycoords=ax.transAxes)
        # Create an instance of the PairGrid class.
        # input data is in a numpy array, so we need to convert it to a pandas data frame for plotting
        #grid = sns.PairGrid(data=x, vars=[sample[0], sample[1]])
        data = pd.DataFrame({names:x[:,idx] for names,idx in zip(sample, range(x.shape[1]))})
        data = data.rename(columns=condition_label)
        grid = sns.PairGrid(data=data, vars=relabel_conditions(sample))
        #grid = sns.PairGrid(data=pd.DataFrame({sample[0]: x[:,0], sample[1]: x[:,1]}), vars=[sample[0], sample[1]])
        #grid = sns.PairGrid(data=pd.DataFrame({sample[0]:x[0], sample[1]:x[1]}), vars=[sample[0], sample[1]])

        # Map a scatter plot to the lower triangle
        #grid = grid.map_lower(plt.scatter, color = 'darkred', s = 2)
        # fit a line to the scatter plot
        grid = grid.map_lower(sns.regplot, color = 'darkred', ci = 95, scatter_kws={'s': 2}, line_kws={"color": "blue", "alpha": 0.5})
        grid = grid.map_upper(pearson_corr)
        # Map a histogram to the diagonal
        grid = grid.map_diag(plt.hist, bins = 100, color = 'darkred', edgecolor = 'k')

        if limit:
            grid.set(xlim=(0, limitVal), ylim=(0, limitVal))

        # Map a density plot to the upper triangle
        # grid = grid.map_upper(sns.kdeplot, cmap = 'Reds')
        # the kde looks cool but takes a long time to run
            

    # this is where normalize() originally was

    @staticmethod
    def correlation_boxplot(x, sample_names, condition_map, limit=False, limitVal=None):
        """
        Compute all pairwise Pearson correlations for replicates within each condition
        and display results as a boxplot per condition.

        Parameters
        ----------
        x : np.ndarray
            2D array of shape (n_elements, n_samples), e.g. self.exp or self.cpm_val.
        sample_names : list of str
            Names corresponding to columns of x (length must equal x.shape[1]).
        condition_map : dict
            Maps each condition label (str) to a list of column indices (int) in x
            that belong to that condition.
            Example: {'WT': [0, 1, 2], 'KO': [3, 4, 5]}
        limit : bool, optional
            Not used for boxplots; kept for API consistency with correlation().
        limitVal : float, optional
            Not used for boxplots; kept for API consistency with correlation().

        Returns
        -------
        corr_dict : dict
            Keys are condition labels; values are lists of pairwise Pearson r values.
        """
        from itertools import combinations

        corr_dict = {}

        for condition, col_indices in condition_map.items():
            if len(col_indices) < 2:
                print(f"Condition '{condition}' has fewer than 2 replicates — skipping.")
                corr_dict[condition] = []
                continue

            pairwise_r = []
            for i, j in combinations(col_indices, 2):
                xi = x[:, i].astype(float)
                xj = x[:, j].astype(float)

                # Mask NaN and inf in either replicate
                mask = ~(np.isnan(xi) | np.isinf(xi) | np.isnan(xj) | np.isinf(xj))
                xi_clean = xi[mask]
                xj_clean = xj[mask]

                if len(xi_clean) < 2:
                    print(f"  Pair ({sample_names[i]}, {sample_names[j]}): "
                          f"insufficient valid data — skipping.")
                    continue

                r, _ = pearsonr(xi_clean, xj_clean)
                pairwise_r.append(r)
                print(f"  {condition} | {sample_names[i]} vs {sample_names[j]}: r = {r:.4f}")

            corr_dict[condition] = pairwise_r

        # ── Plot ────────────────────────────────────────────────────────────────
        conditions = [c for c, vals in corr_dict.items() if len(vals) > 0]
        data_to_plot = [corr_dict[c] for c in conditions]

        fig, ax = plt.subplots(figsize=(max(4, 2 * len(conditions)), 5))

        bp = ax.boxplot(
            data_to_plot,
            patch_artist=True,
            widths=0.5,
            medianprops=dict(color='black', linewidth=2),
        )

        # Color each box with a seaborn palette
        palette = sns.color_palette("Set2", len(conditions))
        for patch, color in zip(bp['boxes'], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)

        # Overlay individual points (jittered)
        for idx, (vals, color) in enumerate(zip(data_to_plot, palette), start=1):
            jitter = np.random.uniform(-0.1, 0.1, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                color=color,
                edgecolors='black',
                linewidths=0.6,
                s=40,
                zorder=3,
            )

        ax.set_xticks(range(1, len(conditions) + 1))
        ax.set_xticklabels(relabel_conditions(conditions), rotation=30, ha='right')
        ax.set_ylabel("Pearson r")
        ax.set_title("Pairwise Replicate Correlations per Condition")
        ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0] - 0.05))
        ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
        sns.despine(ax=ax)

        plt.tight_layout()
        plt.show()

        return corr_dict

    #def parsePrePost(self):
    #probably won't need this function as this info should be in the sampleNames list
        '''
        If using an intron-containing expression vector, separate pre- from post-splicing effects.
        '''


    # Add these methods to your TDM_expression_v2.py libraryExpression class

    def subset_by_motif_count(self, elementExp, collapsedID, ref_seqs_file, target_motif_counts=[0, 4]):
        """
        Subset expression data for elements with specific motif counts.
        
        Parameters:
        - elementExp: collapsed expression data (elements x samples) 
        - collapsedID: list of collapsed element IDs from collapse()
        - ref_seqs_file: path to reference sequences file with ID, seq, intactMotifs columns
        - target_motif_counts: list of motif counts to include (default [0, 4])
        
        Returns:
        - filtered_exp: expression data for selected elements
        - filtered_ids: corresponding element IDs  
        - motif_info: dictionary with motif count and positions for each selected element
        """
        
        print(f"Loading reference sequences from {ref_seqs_file}...")
        
        # Load reference sequences
        ref_seqs = pd.read_csv(ref_seqs_file, sep='\t')
        print(f"Loaded {len(ref_seqs)} reference sequences")
        
        # Remove shuffled sequences
        pre_filter_count = len(ref_seqs)
        ref_seqs = ref_seqs[~ref_seqs['ID'].str.contains('shuffled', case=False, na=False)]
        print(f"Excluded {pre_filter_count - len(ref_seqs)} shuffled sequences")
        
        # Function to count motifs from intactMotifs column
        def count_motifs(motif_string):
            """Count motifs from string like '(320_387_512)' or '()'"""
            if pd.isna(motif_string) or motif_string.strip() == '()':
                return 0
            
            # Remove parentheses and split by underscore
            motif_string = motif_string.strip('()')
            if motif_string == '':
                return 0
            
            # Count positions (split by underscore)
            positions = motif_string.split('_')
            return len([p for p in positions if p.strip() != ''])
        
        # Count motifs for each sequence
        ref_seqs['motif_count'] = ref_seqs['intactMotifs'].apply(count_motifs)
        
        print(f"\nMotif count distribution:")
        motif_counts = ref_seqs['motif_count'].value_counts().sort_index()
        for count, freq in motif_counts.items():
            marker = " <-- TARGET" if count in target_motif_counts else ""
            print(f"  {count} motifs: {freq} sequences{marker}")
        
        # Filter for target motif counts
        target_sequences = ref_seqs[ref_seqs['motif_count'].isin(target_motif_counts)].copy()
        print(f"\nSelected {len(target_sequences)} sequences with {target_motif_counts} motifs")
        
        # Create mapping dictionary for ID matching
        def normalize_id(id_string):
            """Normalize ID for matching - remove '>' if present"""
            return str(id_string).lstrip('>')
        
        # Normalize reference IDs
        target_sequences['normalized_id'] = target_sequences['ID'].apply(normalize_id)
        
        # Normalize collapsed IDs 
        normalized_collapsed_ids = [normalize_id(id_str) for id_str in collapsedID]
        
        # Find matches between expression data and reference sequences
        matches = []
        motif_info = {}
        
        print(f"\nLooking for matches...")
        print(f"Sample expression ID: '{normalized_collapsed_ids[0] if normalized_collapsed_ids else 'None'}'")
        print(f"Sample reference ID: '{target_sequences['normalized_id'].iloc[0] if len(target_sequences) > 0 else 'None'}'")
        
        for i, exp_id in enumerate(normalized_collapsed_ids):
            # Look for exact match first
            match = target_sequences[target_sequences['normalized_id'] == exp_id]
            
            if len(match) == 1:
                matches.append(i)
                orig_id = collapsedID[i]
                motif_info[orig_id] = {
                    'motif_count': match.iloc[0]['motif_count'],
                    'motif_positions': match.iloc[0]['intactMotifs'],
                    'ref_id': match.iloc[0]['ID']
                }
            elif len(match) > 1:
                print(f"Warning: Multiple matches found for {exp_id}")
                matches.append(i)
                orig_id = collapsedID[i] 
                motif_info[orig_id] = {
                    'motif_count': match.iloc[0]['motif_count'],
                    'motif_positions': match.iloc[0]['intactMotifs'], 
                    'ref_id': match.iloc[0]['ID']
                }
        
        print(f"\nMatching results:")
        print(f"  Expression data elements: {len(collapsedID)}")
        print(f"  Reference sequences (target motifs): {len(target_sequences)}")
        print(f"  Successfully matched: {len(matches)}")
        
        if len(matches) == 0:
            print("ERROR: No matches found between expression data and reference sequences!")
            print("First 5 expression IDs:", normalized_collapsed_ids[:5])
            print("First 5 reference IDs:", target_sequences['normalized_id'].head().tolist())
            return None, None, None
        
        # Subset expression data
        filtered_exp = elementExp[matches, :]
        filtered_ids = [collapsedID[i] for i in matches]
        
        print(f"\nFiltered expression data shape: {filtered_exp.shape}")
        print(f"Breakdown by motif count:")
        for count in target_motif_counts:
            count_elements = [id for id in filtered_ids if motif_info[id]['motif_count'] == count]
            print(f"  {count} motifs: {len(count_elements)} elements")
        
        return filtered_exp, filtered_ids, motif_info

    def analyze_motif_subset_data(self, filtered_exp, filtered_ids, motif_info, sample_names):
        """
        Analyze the motif-filtered expression data.
        """
        
        print("=== MOTIF SUBSET ANALYSIS ===")
        
        # Create expression DataFrame
        exp_df = pd.DataFrame(filtered_exp, 
                             index=filtered_ids,
                             columns=sample_names)
        
        # Add motif count as a column for analysis
        exp_df['motif_count'] = [motif_info[id]['motif_count'] for id in filtered_ids]
        
        # Summary statistics by motif count
        print("\nExpression summary by motif count:")
        for motif_count in sorted(exp_df['motif_count'].unique()):
            subset = exp_df[exp_df['motif_count'] == motif_count]
            subset_exp = subset[sample_names]  # Only expression columns
            
            print(f"\n{motif_count} motifs ({len(subset)} elements):")
            print(f"  Mean expression: {subset_exp.values.mean():.3f}")
            print(f"  Std expression: {subset_exp.values.std():.3f}")
            print(f"  Expression range: {subset_exp.values.min():.3f} to {subset_exp.values.max():.3f}")
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Box plot of expression by motif count
        plot_data = []
        for motif_count in sorted(exp_df['motif_count'].unique()):
            subset = exp_df[exp_df['motif_count'] == motif_count]
            subset_exp = subset[sample_names]
            for sample in sample_names:
                for value in subset_exp[sample]:
                    if not np.isnan(value):
                        plot_data.append({
                            'motif_count': f'{motif_count} motifs',
                            'expression': value,
                            'sample': sample
                        })
        
        plot_df = pd.DataFrame(plot_data)
        
        if len(plot_df) > 0:
            sns.boxplot(data=plot_df, x='motif_count', y='expression', ax=ax1)
            ax1.set_title('Expression Distribution by Motif Count')
            ax1.set_ylabel('Log2(RNA/DNA)')
            
            # Violin plot
            sns.violinplot(data=plot_df, x='motif_count', y='expression', ax=ax2)
            ax2.set_title('Expression Density by Motif Count') 
            ax2.set_ylabel('Log2(RNA/DNA)')
            
            plt.tight_layout()
            plt.show()
        
    def separate_test_shuffled_elements(self, elementExp, collapsedID, sample_names):
        """
        Separate test elements from shuffled controls and create matched datasets.
        
        Parameters:
        - elementExp: collapsed expression data (elements x samples)
        - collapsedID: list of collapsed element IDs
        - sample_names: list of sample names
        
        Returns:
        - Dictionary with test and shuffled data, plus matched pairs
        """
        
        print("=== SEPARATING TEST AND SHUFFLED ELEMENTS ===")
        
        # Identify test and shuffled elements
        test_indices = []
        shuffled_indices = []
        test_ids = []
        shuffled_ids = []
        
        for i, element_id in enumerate(collapsedID):
            if element_id.endswith('_shuffled'):
                shuffled_indices.append(i)
                shuffled_ids.append(element_id)
            else:
                test_indices.append(i)
                test_ids.append(element_id)
        
        print(f"Found {len(test_indices)} test elements")
        print(f"Found {len(shuffled_indices)} shuffled elements")
        
        # Extract expression data maintaining order
        test_expression = elementExp[test_indices, :] if test_indices else np.array([]).reshape(0, elementExp.shape[1])
        shuffled_expression = elementExp[shuffled_indices, :] if shuffled_indices else np.array([]).reshape(0, elementExp.shape[1])
        
        # Try to create matched pairs (test element with its shuffled control)
        matched_pairs = []
        matched_test_exp = []
        matched_shuffled_exp = []
        matched_test_ids = []
        matched_shuffled_ids = []
        
        for i, test_id in enumerate(test_ids):
            # Look for corresponding shuffled element
            expected_shuffled_id = test_id + '_shuffled'
            
            try:
                shuffled_idx = shuffled_ids.index(expected_shuffled_id)
                # Found a match
                matched_pairs.append((test_id, expected_shuffled_id))
                matched_test_exp.append(test_expression[i, :])
                matched_shuffled_exp.append(shuffled_expression[shuffled_idx, :])
                matched_test_ids.append(test_id)
                matched_shuffled_ids.append(expected_shuffled_id)
            except ValueError:
                # No matching shuffled element found
                continue
        
        matched_test_exp = np.array(matched_test_exp) if matched_test_exp else np.array([]).reshape(0, elementExp.shape[1])
        matched_shuffled_exp = np.array(matched_shuffled_exp) if matched_shuffled_exp else np.array([]).reshape(0, elementExp.shape[1])
        
        print(f"Found {len(matched_pairs)} matched test-shuffled pairs")
        
        # Print some examples of matched pairs
        if matched_pairs:
            print("\nExample matched pairs:")
            for i, (test_id, shuffled_id) in enumerate(matched_pairs[:5]):
                print(f"  {i+1}. {test_id} <-> {shuffled_id}")
        
        return {
            'all_test_expression': test_expression,
            'all_shuffled_expression': shuffled_expression, 
            'all_test_ids': test_ids,
            'all_shuffled_ids': shuffled_ids,
            'matched_test_expression': matched_test_exp,
            'matched_shuffled_expression': matched_shuffled_exp,
            'matched_test_ids': matched_test_ids,
            'matched_shuffled_ids': matched_shuffled_ids,
            'matched_pairs': matched_pairs,
            'sample_names': sample_names
        }

    def plot_test_shuffled_kde_by_condition(self, separated_data, conditions_to_compare):
        """
        Create KDE plots comparing test vs shuffled elements for each condition.
        
        Parameters:
        - separated_data: output from separate_test_shuffled_elements()
        - conditions_to_compare: list of condition strings to match in sample names
        """
        
        print("=== GENERATING TEST vs SHUFFLED KDE PLOTS ===")
        
        # Group samples by condition
        condition_groups = self.group_samples_by_condition(separated_data['sample_names'], conditions_to_compare)
        
        # Average replicates within conditions for both test and shuffled
        test_exp = separated_data['all_test_expression']
        shuffled_exp = separated_data['all_shuffled_expression']
        
        if test_exp.shape[0] == 0:
            print("Error: No test elements found")
            return
        if shuffled_exp.shape[0] == 0:
            print("Error: No shuffled elements found") 
            return
        
        # Average by condition
        test_by_condition = {}
        shuffled_by_condition = {}
        
        for condition in conditions_to_compare:
            sample_indices = condition_groups[condition]
            if len(sample_indices) > 0:
                # Average test elements across replicates
                test_condition_data = np.nanmean(test_exp[:, sample_indices], axis=1)
                test_by_condition[condition] = test_condition_data[~np.isnan(test_condition_data)]
                
                # Average shuffled elements across replicates  
                shuffled_condition_data = np.nanmean(shuffled_exp[:, sample_indices], axis=1)
                shuffled_by_condition[condition] = shuffled_condition_data[~np.isnan(shuffled_condition_data)]
        
        # Create plots - KDE plots on top, separate boxplots on bottom
        n_conditions = len(conditions_to_compare)
        fig = plt.figure(figsize=(5*n_conditions, 12))
        
        # Plot 1: Individual KDE plots for each condition (top row)
        for i, condition in enumerate(conditions_to_compare):
            ax = plt.subplot(3, n_conditions, i+1)
            
            if condition in test_by_condition and condition in shuffled_by_condition:
                test_data = test_by_condition[condition]
                shuffled_data = shuffled_by_condition[condition]
                
                # KDE plots
                if len(test_data) > 1:
                    sns.kdeplot(test_data, label=f'Test (n={len(test_data)})', ax=ax, alpha=0.7)
                if len(shuffled_data) > 1:  
                    sns.kdeplot(shuffled_data, label=f'Shuffled (n={len(shuffled_data)})', ax=ax, alpha=0.7)
                
                # Add vertical lines for means
                if len(test_data) > 0:
                    ax.axvline(np.mean(test_data), color='blue', linestyle='--', alpha=0.8, 
                              label=f'Test mean: {np.mean(test_data):.3f}')
                if len(shuffled_data) > 0:
                    ax.axvline(np.mean(shuffled_data), color='orange', linestyle='--', alpha=0.8,
                              label=f'Shuffled mean: {np.mean(shuffled_data):.3f}')
                
                ax.set_title(f'{condition_label(condition)}\nKDE Distribution')
                ax.set_xlabel('Log2(RNA/DNA)')
                ax.set_ylabel('Density')
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
                
                # Statistical test
                if len(test_data) > 1 and len(shuffled_data) > 1:
                    from scipy.stats import ttest_ind, mannwhitneyu
                    try:
                        # t-test
                        t_stat, t_pval = ttest_ind(test_data, shuffled_data)
                        # Mann-Whitney U (non-parametric alternative)
                        u_stat, u_pval = mannwhitneyu(test_data, shuffled_data, alternative='two-sided')
                        
                        ax.text(0.05, 0.95, f't-test p = {t_pval:.3e}\nMann-Whitney p = {u_pval:.3e}', 
                               transform=ax.transAxes, verticalalignment='top', fontsize=8,
                               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                    except:
                        pass
            else:
                ax.text(0.5, 0.5, f'Insufficient data\nfor {condition_label(condition)}', 
                       transform=ax.transAxes, ha='center', va='center')
                ax.set_title(f'{condition_label(condition)}\nNo Data')
        
        # Plot 2: Individual boxplots for each condition (middle row)
        for i, condition in enumerate(conditions_to_compare):
            ax = plt.subplot(3, n_conditions, n_conditions + i + 1)
            
            condition_plot_data = []
            if condition in test_by_condition:
                for value in test_by_condition[condition]:
                    condition_plot_data.append({'type': 'Test', 'expression': value})
            if condition in shuffled_by_condition:
                for value in shuffled_by_condition[condition]:
                    condition_plot_data.append({'type': 'Shuffled', 'expression': value})
            
            if condition_plot_data:
                condition_df = pd.DataFrame(condition_plot_data)
                sns.boxplot(data=condition_df, x='type', y='expression', ax=ax)
                ax.set_title(f'{condition_label(condition)}\nBoxplot Comparison')
                ax.set_xlabel('Element Type')
                ax.set_ylabel('Log2(RNA/DNA)')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, f'No data for\n{condition_label(condition)}', 
                       transform=ax.transAxes, ha='center', va='center')
                ax.set_title(f'{condition_label(condition)}\nNo Data')
        
        # Plot 3: Overall ANOVA analysis and combined visualization (bottom row)
        ax_combined = plt.subplot(3, 1, 3)
        
        # Create combined dataframe for ANOVA
        plot_data = []
        for condition in conditions_to_compare:
            if condition in test_by_condition:
                for value in test_by_condition[condition]:
                    plot_data.append({
                        'condition': condition_label(condition),
                        'type': 'Test',
                        'expression': value
                    })
            if condition in shuffled_by_condition:
                for value in shuffled_by_condition[condition]:
                    plot_data.append({
                        'condition': condition_label(condition), 
                        'type': 'Shuffled',
                        'expression': value
                    })
        
        if plot_data and len(plot_data) > 4:  # Need sufficient data for ANOVA
            plot_df = pd.DataFrame(plot_data)
            
            # Create overall comparison boxplot
            sns.boxplot(data=plot_df, x='condition', y='expression', hue='type', ax=ax_combined)
            ax_combined.set_title('Test vs Shuffled: Overall Comparison Across Conditions')
            ax_combined.set_xlabel('Experimental Condition')
            ax_combined.set_ylabel('Log2(RNA/DNA)')
            ax_combined.grid(True, alpha=0.3)
            ax_combined.legend(title='Element Type')
            
            # Two-way ANOVA
            print("\n=== OVERALL ANOVA: TEST vs SHUFFLED ACROSS CONDITIONS ===")
            try:
                import statsmodels.api as sm
                from statsmodels.formula.api import ols
                from statsmodels.stats.anova import anova_lm
                
                # Two-way ANOVA: Type * Condition
                model = ols('expression ~ C(type) * C(condition)', data=plot_df).fit()
                anova_results = anova_lm(model, typ=2)
                
                print("Two-way ANOVA Results (Test vs Shuffled by Condition):")
                print("=" * 65)
                print(anova_results)
                
                # Effect sizes
                ss_total = anova_results['sum_sq'].sum()
                print(f"\nEffect sizes (eta-squared):")
                for index, row in anova_results.iterrows():
                    eta_sq = row['sum_sq'] / ss_total
                    print(f"  {index}: η² = {eta_sq:.4f}")
                
                # Add ANOVA results to plot
                main_type_p = anova_results.loc['C(type)', 'PR(>F)'] if 'C(type)' in anova_results.index else 1.0
                main_condition_p = anova_results.loc['C(condition)', 'PR(>F)'] if 'C(condition)' in anova_results.index else 1.0
                interaction_p = anova_results.loc['C(type):C(condition)', 'PR(>F)'] if 'C(type):C(condition)' in anova_results.index else 1.0
                
                anova_text = f'ANOVA Results:\nType effect: p = {main_type_p:.3e}\nCondition effect: p = {main_condition_p:.3e}\nInteraction: p = {interaction_p:.3e}'
                ax_combined.text(0.02, 0.98, anova_text, transform=ax_combined.transAxes, 
                               verticalalignment='top', fontsize=9,
                               bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                
            except ImportError:
                print("Note: Install statsmodels for ANOVA analysis: pip install statsmodels")
                ax_combined.text(0.02, 0.98, 'ANOVA requires statsmodels\n(pip install statsmodels)', 
                               transform=ax_combined.transAxes, verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
            except Exception as e:
                print(f"ANOVA analysis error: {e}")
                ax_combined.text(0.02, 0.98, f'ANOVA error:\n{str(e)[:50]}...', 
                               transform=ax_combined.transAxes, verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='pink', alpha=0.8))
        else:
            ax_combined.text(0.5, 0.5, 'Insufficient data for\noverall ANOVA analysis', 
                           transform=ax_combined.transAxes, ha='center', va='center',
                           bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
            ax_combined.set_title('Insufficient Data for Overall Analysis')
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print("\n=== SUMMARY STATISTICS ===")
        for condition in conditions_to_compare:
            if condition in test_by_condition and condition in shuffled_by_condition:
                test_data = test_by_condition[condition]
                shuffled_data = shuffled_by_condition[condition]
                
                print(f"\n{condition}:")
                print(f"  Test elements: n={len(test_data)}, mean={np.mean(test_data):.3f}, std={np.std(test_data):.3f}")
                print(f"  Shuffled elements: n={len(shuffled_data)}, mean={np.mean(shuffled_data):.3f}, std={np.std(shuffled_data):.3f}")
                if len(test_data) > 0 and len(shuffled_data) > 0:
                    print(f"  Difference (Test - Shuffled): {np.mean(test_data) - np.mean(shuffled_data):.3f}")

    def normalize_test_to_shuffled_by_condition(self, elementExp, collapsedID, sample_names, conditions_to_compare,
                                                baseline_shuffled_mask=None):
        """
        Normalize test elements to shuffled controls per condition while preserving replicate information.
        
        For each condition and replicate, subtracts the mean shuffled expression from each test element.
        This approach:
        - Uses the mean of ALL shuffled elements per condition (not pairwise matching)
          -- pass baseline_shuffled_mask, or call the
          normalize_test_to_shuffled_by_condition_motif_free variant, to build
          the baseline from a subset instead
        - Preserves replicate-level variation for proper error calculation
        - Normalizes to the shuffled distribution baseline per condition
        
        Parameters:
        -----------
        elementExp : np.ndarray
            Expression data array (elements x samples)
        collapsedID : list
            List of element IDs corresponding to rows in elementExp
        sample_names : list
            List of sample names corresponding to columns in elementExp
        conditions_to_compare : list
            List of condition strings to match against sample names
        
        Returns:
        --------
        Dictionary with:
            - 'normalized_expression': np.ndarray (test_elements x samples)
                Test element expression normalized to shuffled mean per condition
            - 'test_element_ids': list
                Element IDs for test elements (in same order as rows)
            - 'shuffled_means': dict
                Dictionary mapping sample_name -> mean shuffled expression for that sample
            - 'n_shuffled': dict
                Dictionary mapping sample_name -> number of shuffled elements used
            - 'test_expression': np.ndarray (test_elements x samples)
                Original unnormalized test element expression
            - 'shuffled_expression': np.ndarray (shuffled_elements x samples)
                Shuffled element expression (for diagnostics)
        """
        
        print("\n=== NORMALIZING TEST ELEMENTS TO SHUFFLED CONTROLS ===")
        print(f"Input data shape: {elementExp.shape}")
        print(f"Number of element IDs: {len(collapsedID)}")
        print(f"Number of samples: {len(sample_names)}")
        
        # Separate test and shuffled elements
        test_indices = []
        shuffled_indices = []
        test_ids = []
        shuffled_ids = []
        
        for i, element_id in enumerate(collapsedID):
            if element_id.endswith('_shuffled'):
                shuffled_indices.append(i)
                shuffled_ids.append(element_id)
            else:
                test_indices.append(i)
                test_ids.append(element_id)
        
        print(f"Found {len(test_indices)} test elements")
        print(f"Found {len(shuffled_indices)} shuffled elements")
        
        if len(shuffled_indices) == 0:
            raise ValueError("No shuffled controls found! Cannot perform normalization.")
        
        # Extract expression data
        test_expression = elementExp[test_indices, :]
        shuffled_expression = elementExp[shuffled_indices, :]
        
        # Group samples by condition
        condition_groups = self.group_samples_by_condition(sample_names, conditions_to_compare)
        
        # Calculate shuffled means per replicate (per sample)
        # This preserves replicate-level information
        shuffled_means = {}
        n_shuffled = {}
        
        print("\nCalculating shuffled means per replicate:")
        for sample_idx, sample_name in enumerate(sample_names):
            # Get shuffled expression for this replicate.
            # `baseline_shuffled_mask` (added for the motif-free variant below)
            # selects WHICH shuffled elements define the baseline; None keeps
            # all of them, which is the original behaviour.
            shuffled_values = (shuffled_expression[:, sample_idx]
                               if baseline_shuffled_mask is None
                               else shuffled_expression[baseline_shuffled_mask,
                                                        sample_idx])
            
            # Calculate mean (excluding NaN)
            valid_shuffled = shuffled_values[~np.isnan(shuffled_values)]
            
            if len(valid_shuffled) > 0:
                shuffled_means[sample_name] = np.mean(valid_shuffled)
                # shuffled_means[sample_name] = np.median(valid_shuffled)
                n_shuffled[sample_name] = len(valid_shuffled)
            else:
                shuffled_means[sample_name] = np.nan
                n_shuffled[sample_name] = 0
            
            print(f"  {sample_name}: mean={shuffled_means[sample_name]:.4f}, n={n_shuffled[sample_name]}")
        
        # Normalize test elements: subtract shuffled mean from each replicate
        # normalized_expression = test_expression.copy()
        
        # print("\nPerforming normalization (test - shuffled_mean) per replicate...")
        # for sample_idx, sample_name in enumerate(sample_names):
        #   shuf_mean = shuffled_means[sample_name]
            
        #   if not np.isnan(shuf_mean):
        #       # Subtract shuffled mean from all test elements for this replicate
        #       normalized_expression[:, sample_idx] = test_expression[:, sample_idx] - shuf_mean
        #       print(f"  {sample_name}: normalized {len(test_indices)} elements")
        #   else:
        #       # If no valid shuffled controls, keep original values (or could set to NaN)
        #       print(f"  {sample_name}: WARNING - no valid shuffled controls, keeping original values")
        
        # # Verify normalization by condition
        # print("\nVerification - mean expression per condition (should be ~0 after normalization):")
        # for condition in conditions_to_compare:
        #   sample_indices = condition_groups[condition]
        #   if len(sample_indices) > 0:
        #       # Mean across all test elements and replicates for this condition
        #       condition_normalized = normalized_expression[:, sample_indices]
        #       overall_mean = np.nanmean(condition_normalized)
        #       print(f"  {condition}: normalized mean = {overall_mean:.4f}")
        
        # return {
        #   'normalized_expression': normalized_expression,
        #   'test_element_ids': test_ids,
        #   'shuffled_means': shuffled_means,
        #   'n_shuffled': n_shuffled,
        #   'test_expression': test_expression,
        #   'shuffled_expression': shuffled_expression,
        #   'sample_names': sample_names
        # }
        # Normalize BOTH test and shuffled elements: subtract shuffled mean from each replicate
        normalized_test_expression = test_expression.copy()
        normalized_shuffled_expression = shuffled_expression.copy()

        print("\nPerforming normalization (subtract shuffled_mean) per replicate...")
        for sample_idx, sample_name in enumerate(sample_names):
            shuf_mean = shuffled_means[sample_name]
            
            if not np.isnan(shuf_mean):
                # Subtract shuffled mean from all test elements for this replicate
                normalized_test_expression[:, sample_idx] = test_expression[:, sample_idx] - shuf_mean
                
                # ALSO subtract shuffled mean from all shuffled elements for this replicate
                normalized_shuffled_expression[:, sample_idx] = shuffled_expression[:, sample_idx] - shuf_mean
                
                print(f"  {sample_name}: normalized {len(test_indices)} test elements and {len(shuffled_indices)} shuffled elements")
            else:
                # If no valid shuffled controls, keep original values (or could set to NaN)
                print(f"  {sample_name}: WARNING - no valid shuffled controls, keeping original values")

        # Verify normalization by condition for both test and shuffled
        print("\nVerification - mean expression per condition (should be ~0 after normalization):")
        for condition in conditions_to_compare:
            sample_indices = condition_groups[condition]
            if len(sample_indices) > 0:
                # Mean across all test elements and replicates for this condition
                condition_normalized_test = normalized_test_expression[:, sample_indices]
                overall_mean_test = np.nanmean(condition_normalized_test)
                
                # Mean across all shuffled elements and replicates for this condition
                condition_normalized_shuffled = normalized_shuffled_expression[:, sample_indices]
                overall_mean_shuffled = np.nanmean(condition_normalized_shuffled)
                
                print(f"  {condition}:")
                print(f"    Test normalized mean = {overall_mean_test:.4f}")
                print(f"    Shuffled normalized mean = {overall_mean_shuffled:.4f}")

        # return {
        #     'normalized_expression': normalized_test_expression,
        #     'normalized_shuffled_expression': normalized_shuffled_expression,  # NEW: return normalized shuffled
        #     'test_element_ids': test_ids,
        #     'shuffled_means': shuffled_means,
        #     'n_shuffled': n_shuffled,
        #     'test_expression': test_expression,
        #     'shuffled_expression': shuffled_expression,
        #     'sample_names': sample_names
        # }
        # the return below adds actual shuffled IDs and the normalized shuffled expression values
        return {
            'normalized_expression': normalized_test_expression,
            'normalized_shuffled_expression': normalized_shuffled_expression,
            'test_element_ids': test_ids,
            'shuffled_ids': shuffled_ids,           # FIX: expose actual element names
            'baseline_shuffled_mask': baseline_shuffled_mask,
            'shuffled_means': shuffled_means,
            'n_shuffled': n_shuffled,
            'test_expression': test_expression,
            'shuffled_expression': shuffled_expression,
            'sample_names': sample_names
        }

    # ==================================================================== #
    # ALTERNATIVE NORMALIZATION: motif-free shuffled baseline
    # ==================================================================== #
    # The shuffled controls are the zero point of every downstream number --
    # normalize_test_to_shuffled_by_condition subtracts their per-replicate
    # MEAN from every element, test and shuffled alike.  But "shuffled"
    # describes how the sequence was GENERATED, not what it contains: at 594 bp
    # roughly half the Lib2 shuffled controls carry at least one copy of the
    # MYT1L core word AAGTT (counting both strands) purely by chance.  If those
    # elements respond to MYT1L, they move the baseline in the same direction
    # as the real response, and that response is then subtracted out of every
    # test element.
    #
    # normalize_test_to_shuffled_by_condition_motif_free builds the baseline
    # from the motif-FREE shuffled elements only.  Nothing else changes: the
    # carriers are still normalized and still returned, so they can be plotted
    # against the clean baseline (see fig12_core_motif_split_profile in
    # basic_response_analysis.py), unless drop_motif_shuffled_from_output=True.
    #
    # Two things to know before switching:
    #   * it discards ~half the shuffled controls, so the baseline is estimated
    #     from fewer elements per replicate and is correspondingly noisier;
    #   * AAGTT is AT-rich, so the carriers are not a random half -- excluding
    #     them shifts the base composition of the baseline set, and any
    #     GC-linked expression effect rides along with the motif effect.
    # Both are reported per replicate in the return dict ('baseline_shift',
    # 'n_shuffled_baseline', 'n_shuffled_excluded'), so the size of the change
    # is always visible rather than assumed.

    @staticmethod
    def _revcomp_seq(seq):
        return str(seq).translate(str.maketrans('ACGTNacgtn', 'TGCANtgcan'))[::-1]

    @staticmethod
    def count_word_both_strands(seq, word):
        """Overlapping occurrences of `word` on either strand; NaN if no sequence."""
        if not isinstance(seq, str) or not seq:
            return np.nan
        u, w = seq.upper(), str(word).upper()

        def _n(hay, needle):
            n, i = 0, hay.find(needle)
            while i >= 0:
                n += 1
                i = hay.find(needle, i + 1)
            return n

        r = libraryExpression._revcomp_seq(w)
        return float(_n(u, w) + (_n(u, r) if r != w else 0))

    @staticmethod
    def load_reference_sequences(refseq_file='Lib2_refseqs.txt', refseq_dirs=None,
                                 verbose=True):
        """
        element ID -> sequence, from a tab-separated ``ID / seq / ...`` table
        (IDs may carry a leading '>').  `refseq_file` may be an absolute path;
        otherwise it is looked for in `refseq_dirs`, then this module's
        directory, then the working directory.
        """
        import os
        cands = []
        if os.path.isabs(refseq_file):
            cands.append(refseq_file)
        else:
            here = os.path.dirname(os.path.abspath(__file__))
            for base in list(refseq_dirs or []) + [here, os.getcwd()]:
                if base:
                    cands.append(os.path.join(base, refseq_file))
        path = next((p for p in cands if os.path.isfile(p)), None)
        if path is None:
            raise FileNotFoundError(
                "Could not find reference sequences %r.  Looked in: %s.  Pass "
                "refseq_file= as an absolute path, or refseq_dirs=[...]."
                % (refseq_file, ', '.join(cands)))
        ref = pd.read_csv(path, sep='\t')
        if 'ID' not in ref.columns or 'seq' not in ref.columns:
            raise ValueError('%s needs ID and seq columns; found %s'
                             % (path, list(ref.columns)))
        ref['ID'] = ref['ID'].astype(str).str.strip().str.lstrip('>')
        seqs = (ref.drop_duplicates('ID').set_index('ID')['seq']
                   .astype(str).str.upper())
        if verbose:
            print("  reference sequences: %d from %s"
                  % (len(seqs), os.path.basename(path)))
        return seqs

    def classify_shuffled_by_core_motif(self, shuffled_ids, seqs=None,
                                        refseq_file='Lib2_refseqs.txt',
                                        refseq_dirs=None, core_motif='AAGTT',
                                        min_copies=1, verbose=True):
        """
        Which shuffled controls actually carry the MYT1L core word.

        Returns a dict with numpy arrays aligned to `shuffled_ids`:
            'counts'        float, both-strand copies (NaN = no sequence)
            'has_sequence'  bool
            'is_carrier'    bool, counts >= min_copies
        """
        if seqs is None:
            seqs = self.load_reference_sequences(refseq_file, refseq_dirs,
                                                 verbose=verbose)
        counts = np.array([self.count_word_both_strands(seqs.get(str(i)),
                                                        core_motif)
                           for i in shuffled_ids], dtype=float)
        has_seq = np.isfinite(counts)
        carrier = has_seq & (counts >= float(min_copies))
        if verbose:
            n = int(has_seq.sum())
            print("  shuffled controls carrying >= %d x %s (either strand): "
                  "%d / %d (%.0f%%)%s"
                  % (min_copies, core_motif, int(carrier.sum()), n,
                     100.0 * carrier.sum() / max(1, n),
                     '' if has_seq.all() else
                     '   [%d with no reference sequence]'
                     % int((~has_seq).sum())))
        return {'counts': counts, 'has_sequence': has_seq,
                'is_carrier': carrier}

    def normalize_test_to_shuffled_by_condition_motif_free(
            self, elementExp, collapsedID, sample_names, conditions_to_compare,
            refseq_file='Lib2_refseqs.txt', refseq_dirs=None,
            core_motif='AAGTT', core_motif_min_copies=1,
            keep_unclassified_in_baseline=True,
            drop_motif_shuffled_from_output=False,
            min_baseline_elements=30, verbose=True):
        """
        Drop-in alternative to normalize_test_to_shuffled_by_condition that
        builds the per-replicate baseline from the motif-FREE shuffled controls
        only.  Same arguments, same return keys, plus the diagnostics below.

        Parameters
        ----------
        refseq_file, refseq_dirs
            Tab-separated ``ID / seq / intactMotifs`` table the sequences come
            from (``Lib2_refseqs.txt``), and extra directories to look in.
        core_motif : str
            Core word, counted on BOTH strands, so the plus-strand word and its
            reverse complement are one event (AAGTT plus-strand reads AACTT on
            the minus strand).  NB: the bare half-site 'AAG' is present in 100%
            of the shuffled controls at a median of ~16 copies per element, so
            it excludes everything unless core_motif_min_copies is raised.
        core_motif_min_copies : int
            Copies at or above which a shuffled element counts as a carrier and
            is kept OUT of the baseline.
        keep_unclassified_in_baseline : bool
            What to do with shuffled elements that have no reference sequence
            and so cannot be classified.  True (default) keeps them -- they are
            not evidence of a motif; False is the strict reading.
        drop_motif_shuffled_from_output : bool
            False (default) still returns the carriers in
            'normalized_shuffled_expression' / 'shuffled_ids', normalized
            against the motif-free baseline, so the two halves stay comparable
            downstream.  True removes them from the returned shuffled set as
            well; the full set is then kept under the '*_all' keys.
        min_baseline_elements : int
            Warn when a replicate's baseline falls below this many elements.

        Returns
        -------
        Everything normalize_test_to_shuffled_by_condition returns, plus:
            'baseline_core_motif', 'baseline_min_copies'
            'shuffled_is_carrier'      bool array over the ORIGINAL shuffled order
            'shuffled_core_motif_counts'
            'baseline_shift'           {sample: motif_free_mean - all_shuffled_mean}
            'n_shuffled_baseline'      {sample: elements defining the baseline}
            'n_shuffled_excluded'      {sample: carriers left out of the baseline}
            'shuffled_ids_all', 'normalized_shuffled_expression_all'
        """
        print("\n=== NORMALIZING TO A MOTIF-FREE SHUFFLED BASELINE ===")

        # Same test/shuffled split rule as the parent method, so the mask lines
        # up with the shuffled rows it builds.
        shuffled_ids = [i for i in collapsedID if str(i).endswith('_shuffled')]
        if not shuffled_ids:
            raise ValueError('No shuffled controls found! Cannot perform '
                             'normalization.')

        cls = self.classify_shuffled_by_core_motif(
            shuffled_ids, refseq_file=refseq_file, refseq_dirs=refseq_dirs,
            core_motif=core_motif, min_copies=core_motif_min_copies,
            verbose=verbose)
        carrier, has_seq = cls['is_carrier'], cls['has_sequence']

        baseline_mask = ~carrier
        if not keep_unclassified_in_baseline:
            baseline_mask &= has_seq
        n_base = int(baseline_mask.sum())
        if n_base == 0:
            raise ValueError(
                'Every shuffled control carries >= %d copies of %s, so the '
                'motif-free baseline is empty.  Raise core_motif_min_copies or '
                'use a longer core word.'
                % (core_motif_min_copies, core_motif))
        print("  baseline built from %d / %d shuffled elements "
              "(%d carriers excluded%s)"
              % (n_base, len(shuffled_ids), int(carrier.sum()),
                 '' if keep_unclassified_in_baseline or has_seq.all() else
                 ', %d unclassified also excluded' % int((~has_seq).sum())))

        res = self.normalize_test_to_shuffled_by_condition(
            elementExp, collapsedID, sample_names, conditions_to_compare,
            baseline_shuffled_mask=baseline_mask)

        # ---- how far did the baseline actually move? ---------------------- #
        # This is the whole point of the option: if the shift is ~0 the two
        # normalizations are interchangeable, and if it is not, its sign says
        # whether the carriers were pulling the zero point up or down.
        raw_shuf = res['shuffled_expression']
        baseline_shift, n_baseline, n_excluded = {}, {}, {}
        for j, s in enumerate(sample_names):
            col = raw_shuf[:, j]
            all_mean = np.nanmean(col) if np.any(~np.isnan(col)) else np.nan
            n_baseline[s] = int(np.sum(baseline_mask & ~np.isnan(col)))
            n_excluded[s] = int(np.sum(~baseline_mask & ~np.isnan(col)))
            baseline_shift[s] = float(res['shuffled_means'][s] - all_mean)
        thin = [s for s in sample_names if n_baseline[s] < min_baseline_elements]
        print("\n  baseline shift (motif-free mean - all-shuffled mean), "
              "per replicate:")
        shifts = np.array([baseline_shift[s] for s in sample_names], float)
        for s in sample_names:
            print("    %-16s %+0.4f   (n baseline %d, excluded %d)"
                  % (s, baseline_shift[s], n_baseline[s], n_excluded[s]))
        print("  median shift %+0.4f, range %+0.4f to %+0.4f"
              % (np.nanmedian(shifts), np.nanmin(shifts), np.nanmax(shifts)))
        print("  NOTE: a shift that is constant across replicates and "
              "conditions cancels out of every")
        print("        between-bin comparison; only a shift that VARIES with "
              "MYT1L level changes the")
        print("        dose response.  Compare the per-condition shifts before "
              "adopting this option.")
        if thin:
            print("  WARNING: fewer than %d baseline elements in %d replicate(s)"
                  " (%s); the baseline is noisy there."
                  % (min_baseline_elements, len(thin), ', '.join(thin[:6])))

        res['baseline_core_motif'] = core_motif
        res['baseline_min_copies'] = core_motif_min_copies
        res['shuffled_is_carrier'] = carrier
        res['shuffled_core_motif_counts'] = cls['counts']
        res['shuffled_has_sequence'] = has_seq
        res['baseline_shuffled_mask'] = baseline_mask
        res['baseline_shift'] = baseline_shift
        res['n_shuffled_baseline'] = n_baseline
        res['n_shuffled_excluded'] = n_excluded
        res['shuffled_ids_all'] = list(res['shuffled_ids'])
        res['normalized_shuffled_expression_all'] = res['normalized_shuffled_expression']

        if drop_motif_shuffled_from_output:
            keep = ~carrier
            res['normalized_shuffled_expression'] = \
                res['normalized_shuffled_expression'][keep, :]
            res['shuffled_expression'] = res['shuffled_expression'][keep, :]
            res['shuffled_ids'] = [i for i, k in zip(shuffled_ids, keep) if k]
            print("  carriers also removed from the returned shuffled set: "
                  "%d -> %d elements" % (len(shuffled_ids),
                                         len(res['shuffled_ids'])))
        else:
            print("  carriers KEPT in the returned shuffled set (%d of %d), "
                  "normalized against the motif-free baseline"
                  % (int(carrier.sum()), len(shuffled_ids)))
        return res

    def plot_normalized_test_shuffled_kde_by_condition(self, normalized_data, conditions_to_compare):
        """
        Generate KDE plots comparing normalized test vs shuffled elements by condition.
        
        This function creates visualizations for test and shuffled elements AFTER normalization
        (i.e., after subtracting the shuffled mean from both test and shuffled elements).
        
        Parameters:
        - normalized_data: output from normalize_test_to_shuffled_by_condition() with normalized arrays
        - conditions_to_compare: list of condition strings to match in sample names
        """
        
        print("=== GENERATING NORMALIZED TEST vs SHUFFLED KDE PLOTS ===")
        
        # Group samples by condition
        condition_groups = self.group_samples_by_condition(normalized_data['sample_names'], conditions_to_compare)
        
        # Get normalized expression data
        norm_test_exp = normalized_data['normalized_expression']
        norm_shuffled_exp = normalized_data['normalized_shuffled_expression']
        
        if norm_test_exp.shape[0] == 0:
            print("Error: No test elements found")
            return
        if norm_shuffled_exp.shape[0] == 0:
            print("Error: No shuffled elements found") 
            return
        
        # Average by condition
        test_by_condition = {}
        shuffled_by_condition = {}
        
        for condition in conditions_to_compare:
            sample_indices = condition_groups[condition]
            if len(sample_indices) > 0:
                # Average normalized test elements across replicates
                test_condition_data = np.nanmean(norm_test_exp[:, sample_indices], axis=1)
                test_by_condition[condition] = test_condition_data[~np.isnan(test_condition_data)]
                
                # Average normalized shuffled elements across replicates  
                shuffled_condition_data = np.nanmean(norm_shuffled_exp[:, sample_indices], axis=1)
                shuffled_by_condition[condition] = shuffled_condition_data[~np.isnan(shuffled_condition_data)]
        
        # Create plots - KDE plots on top, boxplots in middle, combined analysis on bottom
        n_conditions = len(conditions_to_compare)
        fig = plt.figure(figsize=(5*n_conditions, 12))
        
        # Plot 1: Individual KDE plots for each condition (top row)
        for i, condition in enumerate(conditions_to_compare):
            ax = plt.subplot(3, n_conditions, i+1)
            
            if condition in test_by_condition and condition in shuffled_by_condition:
                test_data = test_by_condition[condition]
                shuffled_data = shuffled_by_condition[condition]
                
                # KDE plots
                if len(test_data) > 1:
                    sns.kdeplot(test_data, label=f'Test (n={len(test_data)})', ax=ax, alpha=0.7)
                if len(shuffled_data) > 1:  
                    sns.kdeplot(shuffled_data, label=f'Shuffled (n={len(shuffled_data)})', ax=ax, alpha=0.7)
                
                # Add vertical lines for means (should be near 0)
                if len(test_data) > 0:
                    ax.axvline(np.mean(test_data), color='blue', linestyle='--', alpha=0.8, 
                              label=f'Test mean: {np.mean(test_data):.3f}')
                if len(shuffled_data) > 0:
                    ax.axvline(np.mean(shuffled_data), color='orange', linestyle='--', alpha=0.8,
                              label=f'Shuffled mean: {np.mean(shuffled_data):.3f}')
                
                # Add zero line for reference
                ax.axvline(0, color='black', linestyle=':', alpha=0.5, linewidth=2, label='Zero')
                
                ax.set_title(f'{condition_label(condition)}\nNormalized KDE Distribution')
                ax.set_xlabel('Normalized Log2(RNA/DNA)')
                ax.set_ylabel('Density')
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
                
                # Statistical test
                if len(test_data) > 1 and len(shuffled_data) > 1:
                    from scipy.stats import ttest_ind, mannwhitneyu
                    try:
                        # t-test
                        t_stat, t_pval = ttest_ind(test_data, shuffled_data)
                        # Mann-Whitney U (non-parametric alternative)
                        u_stat, u_pval = mannwhitneyu(test_data, shuffled_data, alternative='two-sided')
                        
                        ax.text(0.05, 0.95, f't-test p = {t_pval:.3e}\nMann-Whitney p = {u_pval:.3e}', 
                               transform=ax.transAxes, verticalalignment='top', fontsize=8,
                               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                    except:
                        pass
            else:
                ax.text(0.5, 0.5, f'Insufficient data\nfor {condition_label(condition)}', 
                       transform=ax.transAxes, ha='center', va='center')
                ax.set_title(f'{condition_label(condition)}\nNo Data')
        
        # Plot 2: Individual boxplots for each condition (middle row)
        for i, condition in enumerate(conditions_to_compare):
            ax = plt.subplot(3, n_conditions, n_conditions + i + 1)
            
            condition_plot_data = []
            if condition in test_by_condition:
                for value in test_by_condition[condition]:
                    condition_plot_data.append({'type': 'Test', 'expression': value})
            if condition in shuffled_by_condition:
                for value in shuffled_by_condition[condition]:
                    condition_plot_data.append({'type': 'Shuffled', 'expression': value})
            
            if condition_plot_data:
                condition_df = pd.DataFrame(condition_plot_data)
                sns.boxplot(data=condition_df, x='type', y='expression', ax=ax)
                ax.axhline(0, color='black', linestyle=':', alpha=0.5, linewidth=2)
                ax.set_title(f'{condition_label(condition)}\nNormalized Boxplot Comparison')
                ax.set_xlabel('Element Type')
                ax.set_ylabel('Normalized Log2(RNA/DNA)')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, f'No data for\n{condition_label(condition)}', 
                       transform=ax.transAxes, ha='center', va='center')
                ax.set_title(f'{condition_label(condition)}\nNo Data')
        
        # Plot 3: Combined analysis (bottom row - spans all columns)
        ax_combined = plt.subplot(3, 1, 3)
        
        # Prepare data for combined plot
        all_plot_data = []
        for condition in conditions_to_compare:
            if condition in test_by_condition:
                for value in test_by_condition[condition]:
                    all_plot_data.append({'Condition': condition_label(condition), 'Type': 'Test', 'Expression': value})
            if condition in shuffled_by_condition:
                for value in shuffled_by_condition[condition]:
                    all_plot_data.append({'Condition': condition_label(condition), 'Type': 'Shuffled', 'Expression': value})
        
        if all_plot_data:
            all_df = pd.DataFrame(all_plot_data)
            sns.violinplot(data=all_df, x='Condition', y='Expression', hue='Type', ax=ax_combined, split=True)
            ax_combined.axhline(0, color='black', linestyle=':', alpha=0.5, linewidth=2, label='Zero baseline')
            ax_combined.set_title('Normalized Expression Distribution Across All Conditions')
            ax_combined.set_xlabel('Condition')
            ax_combined.set_ylabel('Normalized Log2(RNA/DNA)')
            ax_combined.legend()
            ax_combined.grid(True, alpha=0.3)
            
            # Two-way ANOVA if statsmodels is available
            if len(all_df) > 10:  # Need sufficient data for ANOVA
                try:
                    from statsmodels.formula.api import ols
                    from statsmodels.stats.anova import anova_lm
                    
                    # Fit two-way ANOVA model
                    model = ols('Expression ~ C(Type) + C(Condition) + C(Type):C(Condition)', data=all_df).fit()
                    anova_results = anova_lm(model, typ=2)
                    
                    # Extract p-values
                    main_type_p = anova_results.loc['C(Type)', 'PR(>F)'] if 'C(Type)' in anova_results.index else 1.0
                    main_condition_p = anova_results.loc['C(Condition)', 'PR(>F)'] if 'C(Condition)' in anova_results.index else 1.0
                    interaction_p = anova_results.loc['C(Type):C(Condition)', 'PR(>F)'] if 'C(Type):C(Condition)' in anova_results.index else 1.0
                    
                    anova_text = f'ANOVA Results (Normalized Data):\nType effect: p = {main_type_p:.3e}\nCondition effect: p = {main_condition_p:.3e}\nInteraction: p = {interaction_p:.3e}'
                    ax_combined.text(0.02, 0.98, anova_text, transform=ax_combined.transAxes, 
                                   verticalalignment='top', fontsize=9,
                                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                    
                except ImportError:
                    print("Note: Install statsmodels for ANOVA analysis: pip install statsmodels")
                    ax_combined.text(0.02, 0.98, 'ANOVA requires statsmodels\n(pip install statsmodels)', 
                                   transform=ax_combined.transAxes, verticalalignment='top',
                                   bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
                except Exception as e:
                    print(f"ANOVA analysis error: {e}")
                    ax_combined.text(0.02, 0.98, f'ANOVA error:\n{str(e)[:50]}...', 
                                   transform=ax_combined.transAxes, verticalalignment='top',
                                   bbox=dict(boxstyle='round', facecolor='pink', alpha=0.8))
        else:
            ax_combined.text(0.5, 0.5, 'Insufficient data for\noverall ANOVA analysis', 
                           transform=ax_combined.transAxes, ha='center', va='center',
                           bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
            ax_combined.set_title('Insufficient Data for Overall Analysis')
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print("\n=== NORMALIZED SUMMARY STATISTICS ===")
        for condition in conditions_to_compare:
            if condition in test_by_condition and condition in shuffled_by_condition:
                test_data = test_by_condition[condition]
                shuffled_data = shuffled_by_condition[condition]
                
                print(f"\n{condition}:")
                print(f"  Test elements: n={len(test_data)}, mean={np.mean(test_data):.3f}, std={np.std(test_data):.3f}")
                print(f"  Shuffled elements: n={len(shuffled_data)}, mean={np.mean(shuffled_data):.3f}, std={np.std(shuffled_data):.3f}")
                if len(test_data) > 0 and len(shuffled_data) > 0:
                    print(f"  Difference (Test - Shuffled): {np.mean(test_data) - np.mean(shuffled_data):.3f}")

    def analyze_test_shuffled_with_conditions(self, elementExp, collapsedID, sample_names, conditions_to_compare):
        """
        Complete workflow to separate test/shuffled elements and analyze by condition.
        
        Parameters:
        - elementExp: collapsed expression data
        - collapsedID: element IDs  
        - sample_names: sample names
        - conditions_to_compare: list of conditions to analyze
        
        Returns:
        - Dictionary with separated data and analysis results
        """
        
        print("Starting test vs shuffled analysis with condition comparison...")
        
        # Separate test and shuffled elements
        separated_data = self.separate_test_shuffled_elements(elementExp, collapsedID, sample_names)
        
        # Generate KDE plots
        self.plot_test_shuffled_kde_by_condition(separated_data, conditions_to_compare)
        
        return separated_data

    def group_samples_by_condition(self, sample_names, conditions_to_compare):
        """
        Group sample names by condition using string matching.
        
        Parameters:
        - sample_names: list of sample names
        - conditions_to_compare: list of condition strings to match
        
        Returns:
        - condition_groups: dict mapping condition -> list of sample indices
        """
        condition_groups = {}
        
        for condition in conditions_to_compare:
            indices = []
            for i, sample in enumerate(sample_names):
                if condition in sample:
                    indices.append(i)
            condition_groups[condition] = indices
            
            print(f"Condition '{condition}': {len(indices)} samples")
            for idx in indices:
                print(f"  - {sample_names[idx]}")
        
        return condition_groups

    def average_replicates_by_condition(self, expression_data, sample_names, conditions_to_compare):
        """
        Average replicate samples within each condition.
        
        Parameters:
        - expression_data: array (elements x samples)
        - sample_names: list of sample names
        - conditions_to_compare: list of condition strings
        
        Returns:
        - averaged_data: array (elements x conditions)
        - condition_names: list of condition names (ordered)
        """
        
        condition_groups = self.group_samples_by_condition(sample_names, conditions_to_compare)
        
        # Create averaged data matrix
        averaged_data = np.zeros((expression_data.shape[0], len(conditions_to_compare)))
        
        for i, condition in enumerate(conditions_to_compare):
            sample_indices = condition_groups[condition]
            if len(sample_indices) == 0:
                print(f"Warning: No samples found for condition '{condition}'")
                averaged_data[:, i] = np.nan
            else:
                # Average across replicates (handling NaN values)
                condition_data = expression_data[:, sample_indices]
                averaged_data[:, i] = np.nanmean(condition_data, axis=1)
                
                print(f"Averaged {len(sample_indices)} samples for condition '{condition}'")
        
        return averaged_data, conditions_to_compare

    def calculate_replicate_errors(self, expression_data, sample_names, conditions_to_compare):
        """
        Calculate standard error of the mean (SEM) for replicate samples within each condition.
        
        This function parallels average_replicates_by_condition() but returns error metrics
        instead of (or in addition to) mean values.
        
        Parameters:
        -----------
        expression_data : np.ndarray
            Array of shape (elements x samples)
        sample_names : list
            List of sample names corresponding to columns in expression_data
        conditions_to_compare : list
            List of condition strings to match against sample names
        
        Returns:
        --------
        mean_array : np.ndarray
            Array of shape (elements x conditions) with mean values per condition
        sem_array : np.ndarray
            Array of shape (elements x conditions) with SEM values per condition
        n_replicates : np.ndarray
            Array of shape (elements x conditions) with number of valid replicates per condition
        
        Notes:
        ------
        - SEM (Standard Error of Mean) = SD / sqrt(n)
        - For single replicates or all-NaN values, SEM is set to NaN
        - Uses ddof=1 for sample standard deviation (unbiased estimator)
        """
        
        # Reuse the grouping logic from average_replicates_by_condition
        condition_groups = self.group_samples_by_condition(sample_names, conditions_to_compare)
        
        n_elements = expression_data.shape[0]
        n_conditions = len(conditions_to_compare)
        
        # Initialize output arrays
        mean_array = np.zeros((n_elements, n_conditions))
        sem_array = np.zeros((n_elements, n_conditions))
        n_replicates = np.zeros((n_elements, n_conditions), dtype=int)
        
        for i, condition in enumerate(conditions_to_compare):
            sample_indices = condition_groups[condition]
            
            if len(sample_indices) == 0:
                print(f"Warning: No samples found for condition '{condition}' - setting to NaN")
                mean_array[:, i] = np.nan
                sem_array[:, i] = np.nan
                n_replicates[:, i] = 0
            else:
                # Extract data for this condition
                condition_data = expression_data[:, sample_indices]
                
                # Calculate statistics element-by-element
                for elem_idx in range(n_elements):
                    replicate_values = condition_data[elem_idx, :]
                    
                    # Remove NaN values for statistics
                    valid_values = replicate_values[~np.isnan(replicate_values)]
                    n_valid = len(valid_values)
                    
                    if n_valid == 0:
                        # No valid replicates
                        mean_array[elem_idx, i] = np.nan
                        sem_array[elem_idx, i] = np.nan
                        n_replicates[elem_idx, i] = 0
                    elif n_valid == 1:
                        # Single replicate - mean is defined but no error estimate
                        mean_array[elem_idx, i] = valid_values[0]
                        sem_array[elem_idx, i] = np.nan
                        n_replicates[elem_idx, i] = 1
                    else:
                        # Multiple replicates - calculate mean and SEM
                        mean_val = np.mean(valid_values)
                        std_val = np.std(valid_values, ddof=1)  # Sample standard deviation
                        sem_val = std_val / np.sqrt(n_valid)    # Standard error of mean
                        
                        mean_array[elem_idx, i] = mean_val
                        sem_array[elem_idx, i] = sem_val
                        n_replicates[elem_idx, i] = n_valid
                
                print(f"Calculated errors for {len(sample_indices)} samples in condition '{condition}'")
                print(f"  Elements with 0 replicates: {np.sum(n_replicates[:, i] == 0)}")
                print(f"  Elements with 1 replicate: {np.sum(n_replicates[:, i] == 1)}")
                print(f"  Elements with 2+ replicates: {np.sum(n_replicates[:, i] >= 2)}")
        
        return mean_array, sem_array, n_replicates

    def analyze_motif_condition_data(self, filtered_exp, filtered_ids, motif_info, condition_names):
        """
        Analyze motif-filtered expression data by condition.
        """
        
        print("=== MOTIF-CONDITION ANALYSIS ===")
        
        # Create expression DataFrame
        exp_df = pd.DataFrame(filtered_exp, 
                             index=filtered_ids,
                             columns=condition_names)
        
        # Add motif count information
        exp_df['motif_count'] = [motif_info[id]['motif_count'] for id in filtered_ids]
        
        # Summary statistics
        print("\nExpression summary by motif count and condition:")
        for motif_count in sorted(exp_df['motif_count'].unique()):
            print(f"\n{motif_count} motifs:")
            subset = exp_df[exp_df['motif_count'] == motif_count]
            for condition in condition_names:
                values = subset[condition].dropna()
                if len(values) > 0:
                    print(f"  {condition}: mean={values.mean():.3f}, std={values.std():.3f}, n={len(values)}")
                else:
                    print(f"  {condition}: No data")
        
        # Statistical comparisons between motif counts within each condition
        print("\nMotif count comparisons within conditions:")
        motif_counts = sorted(exp_df['motif_count'].unique())
        if len(motif_counts) == 2:
            from scipy.stats import ttest_ind
            for condition in condition_names:
                group1 = exp_df[exp_df['motif_count'] == motif_counts[0]][condition].dropna()
                group2 = exp_df[exp_df['motif_count'] == motif_counts[1]][condition].dropna()
                
                if len(group1) > 0 and len(group2) > 0:
                    t_stat, p_val = ttest_ind(group1, group2)
                    print(f"  {condition}: {motif_counts[0]} vs {motif_counts[1]} motifs, t={t_stat:.3f}, p={p_val:.3e}")
                else:
                    print(f"  {condition}: Insufficient data for comparison")
        
        # Create comprehensive plots
        n_conditions = len(condition_names)
        fig = plt.figure(figsize=(15, 10))
        
        # 1. Box plot comparing motif counts across conditions
        ax1 = plt.subplot(2, 3, 1)
        plot_data = []
        for condition in condition_names:
            for motif_count in motif_counts:
                subset = exp_df[exp_df['motif_count'] == motif_count]
                for value in subset[condition].dropna():
                    plot_data.append({
                        'condition': condition_label(condition),
                        'motif_count': f'{motif_count} motifs',
                        'expression': value
                    })
        
        if plot_data:
            plot_df = pd.DataFrame(plot_data)
            sns.boxplot(data=plot_df, x='condition', y='expression', hue='motif_count', ax=ax1)
            ax1.set_title('Expression by Condition and Motif Count')
            ax1.set_ylabel('Log2(RNA/DNA)')
            plt.setp(ax1.get_xticklabels(), rotation=45)
        
        # 2. Heatmap of mean expression by condition and motif count
        ax2 = plt.subplot(2, 3, 2)
        heatmap_data = []
        for motif_count in motif_counts:
            row = []
            for condition in condition_names:
                subset = exp_df[exp_df['motif_count'] == motif_count]
                mean_val = subset[condition].mean()
                row.append(mean_val)
            heatmap_data.append(row)
        
        heatmap_df = pd.DataFrame(heatmap_data, 
                                 index=[f'{mc} motifs' for mc in motif_counts],
                                 columns=relabel_conditions(condition_names))
        sns.heatmap(heatmap_df, annot=True, fmt='.3f', cmap='RdBu_r', center=0, ax=ax2)
        ax2.set_title('Mean Expression Heatmap')
        
        # 3. Violin plots
        ax3 = plt.subplot(2, 3, 3)
        if plot_data:
            sns.violinplot(data=plot_df, x='condition', y='expression', hue='motif_count', ax=ax3)
            ax3.set_title('Expression Density Distribution')
            ax3.set_ylabel('Log2(RNA/DNA)')
            plt.setp(ax3.get_xticklabels(), rotation=45)
        
        # 4-6. Individual condition comparisons
        for i, condition in enumerate(condition_names[:3]):  # Show up to 3 conditions
            ax = plt.subplot(2, 3, 4+i)
            condition_data = []
            for motif_count in motif_counts:
                subset = exp_df[exp_df['motif_count'] == motif_count]
                values = subset[condition].dropna()
                for value in values:
                    condition_data.append({
                        'motif_count': f'{motif_count} motifs',
                        'expression': value
                    })
            
            if condition_data:
                condition_df = pd.DataFrame(condition_data)
                sns.boxplot(data=condition_df, x='motif_count', y='expression', ax=ax)
                ax.set_title(f'{condition_label(condition)} Only')
                ax.set_ylabel('Log2(RNA/DNA)')
        
        plt.tight_layout()
        plt.show()
        
        return exp_df

    def integrated_motif_analysis(self, elementExp, collapsedID, sample_names, conditions_to_compare, ref_seqs_file='../../ref_seqs_v4.txt', target_motif_counts=[0,4]):
        """
        Complete workflow to subset and analyze motif-based expression data by condition.
        
        Parameters:
        - elementExp: collapsed expression data from collapse() method
        - collapsedID: element IDs from collapse() method  
        - sample_names: list of sample names (should match columns of elementExp)
        - conditions_to_compare: list of condition strings to match in sample names (e.g., ['Dox1', 'Dox6', 'noDox'])
        - ref_seqs_file: path to reference sequences file
        
        Returns:
        - Dictionary with filtered data and analysis results
        """
        
        print("Starting integrated motif analysis with condition comparison...")
        print(f"Input data shape: {elementExp.shape}")
        print(f"Number of element IDs: {len(collapsedID)}")
        print(f"Number of samples: {len(sample_names)}")
        print(f"Conditions to compare: {conditions_to_compare}")
        
        # Subset data for 0 and 4 motif elements
        filtered_exp, filtered_ids, motif_info = self.subset_by_motif_count(
            elementExp, collapsedID, ref_seqs_file, target_motif_counts=target_motif_counts #[0,1,2,3,4,5,6,7]
        )
        
        if filtered_exp is None:
            print("Failed to subset data - check ID matching")
            return None
        
        # Average replicates by condition
        print(f"\nAveraging replicates by condition...")
        averaged_exp, condition_names = self.average_replicates_by_condition(
            filtered_exp, sample_names, conditions_to_compare
        )
        
        print(f"Averaged data shape: {averaged_exp.shape}")
        
        # Analyze by condition
        exp_df = self.analyze_motif_condition_data(averaged_exp, filtered_ids, motif_info, condition_names)
        
        return {
            'expression_data': filtered_exp,  # Original data (elements x samples)
            'averaged_expression': averaged_exp,  # Averaged data (elements x conditions)
            'element_ids': filtered_ids, 
            'motif_info': motif_info,
            'condition_names': condition_names,
            'sample_names': sample_names,
            'expression_dataframe': exp_df
        }

class comparisons:

    def __call__(self, separated_results, motif_info, conditions_to_compare):
        separated_results=TestVsShuf_results,
        motif_info=results['motif_info'],  # From your motif analysis
        conditions_to_compare=conditions

    @staticmethod
    def analyze_open_chromatin_vs_other_zero_motifs(separated_results, motif_info, open_chrom_file='openChrom.txt', conditions_to_compare=None):
        """
        Separate 0-motif elements into open chromatin regions vs other sequences.
        
        Parameters:
        - separated_results: output from analyze_test_shuffled_with_conditions()
        - motif_info: motif information dictionary from motif analysis
        - open_chrom_file: path to file containing open chromatin region IDs
        - conditions_to_compare: list of conditions to analyze
        
        Returns:
        - Dictionary with open chromatin vs other 0-motif element data and analysis
        """
        
        print("=== OPEN CHROMATIN vs OTHER 0-MOTIF ANALYSIS ===")
        
        # Load open chromatin regions
        try:
            with open(open_chrom_file, 'r') as f:
                open_chrom_lines = f.readlines()
            
            # Parse open chromatin IDs (remove '>' prefix and strip whitespace)
            open_chrom_ids = [line.strip().lstrip('>') for line in open_chrom_lines if line.strip()]
            print(f"Loaded {len(open_chrom_ids)} open chromatin regions")
            print("Sample open chromatin IDs:", open_chrom_ids[:3])
            
        except FileNotFoundError:
            print(f"Error: Could not find {open_chrom_file}")
            return None
        
        # Get all test element IDs and their motif counts
        test_ids = separated_results['all_test_ids']
        test_expression = separated_results['all_test_expression']
        
        # Find 0-motif elements
        zero_motif_indices = []
        zero_motif_ids = []
        
        for i, element_id in enumerate(test_ids):
            if element_id in motif_info and motif_info[element_id]['motif_count'] == 0:
                zero_motif_indices.append(i)
                zero_motif_ids.append(element_id)
        
        print(f"\nFound {len(zero_motif_ids)} elements with 0 motifs")
        
        if len(zero_motif_ids) == 0:
            print("No 0-motif elements found!")
            return None
        
        # Function to normalize IDs for matching
        #@staticmethod
        def normalize_id_for_matching(element_id):
            """
            Normalize element ID to match against open chromatin coordinates.
            Handles various ID formats that might exist in the data.
            """
            # Remove common prefixes
            normalized = element_id.lstrip('>')
            
            # If ID looks like it already has genomic coordinates, use as-is
            if ':' in normalized and '-' in normalized:
                return normalized
            
            # Otherwise, return the ID and let manual inspection guide further normalization
            return normalized
        
        # Categorize 0-motif elements
        open_chrom_elements = []
        open_chrom_indices = []
        other_zero_motif_elements = []
        other_zero_motif_indices = []
        
        print(f"\nMatching 0-motif elements against open chromatin regions...")
        print("Sample 0-motif element IDs:", zero_motif_ids[:3])
        
        for i, element_id in enumerate(zero_motif_ids):
            normalized_id = normalize_id_for_matching(element_id)
            
            # Check if this element matches any open chromatin region
            is_open_chrom = False
            for open_chrom_id in open_chrom_ids:
                if normalized_id == open_chrom_id or open_chrom_id in normalized_id or normalized_id in open_chrom_id:
                    is_open_chrom = True
                    break
            
            original_index = zero_motif_indices[i]
            
            if is_open_chrom:
                open_chrom_elements.append(element_id)
                open_chrom_indices.append(original_index)
            else:
                other_zero_motif_elements.append(element_id)
                other_zero_motif_indices.append(original_index)
        
        print(f"\nCategorization results:")
        print(f"  Open chromatin regions: {len(open_chrom_elements)}")
        print(f"  Other 0-motif sequences: {len(other_zero_motif_elements)}")
        
        if len(open_chrom_elements) == 0:
            print("\nWarning: No matches found between 0-motif elements and open chromatin regions!")
            print("This might indicate ID format mismatch. Manual inspection recommended.")
            print("Sample comparisons:")
            for i in range(min(3, len(zero_motif_ids), len(open_chrom_ids))):
                print(f"  0-motif ID: '{zero_motif_ids[i]}'")
                print(f"  Open chrom ID: '{open_chrom_ids[i]}'")
        
        # Extract expression data
        if len(open_chrom_indices) > 0:
            open_chrom_expression = test_expression[open_chrom_indices, :]
        else:
            open_chrom_expression = np.array([]).reshape(0, test_expression.shape[1])
        
        if len(other_zero_motif_indices) > 0:
            other_zero_motif_expression = test_expression[other_zero_motif_indices, :]
        else:
            other_zero_motif_expression = np.array([]).reshape(0, test_expression.shape[1])
        
        # If conditions are specified, average by condition and create plots
        if (conditions_to_compare is not None and len(conditions_to_compare) > 0 and 
            len(open_chrom_elements) > 0 and len(other_zero_motif_elements) > 0):
            sample_names = separated_results['sample_names']
            
            # Group samples by condition
            condition_groups = {}
            for condition in conditions_to_compare:
                indices = []
                for i, sample in enumerate(sample_names):
                    if condition in sample:
                        indices.append(i)
                condition_groups[condition] = indices
            
            # Average by condition
            open_chrom_by_condition = {}
            other_zero_by_condition = {}
            
            for condition in conditions_to_compare:
                sample_indices = condition_groups[condition]
                if len(sample_indices) > 0:
                    # Open chromatin elements
                    if open_chrom_expression.shape[0] > 0:
                        open_chrom_condition_data = np.nanmean(open_chrom_expression[:, sample_indices], axis=1)
                        open_chrom_by_condition[condition] = open_chrom_condition_data[~np.isnan(open_chrom_condition_data)]
                    
                    # Other 0-motif elements  
                    if other_zero_motif_expression.shape[0] > 0:
                        other_zero_condition_data = np.nanmean(other_zero_motif_expression[:, sample_indices], axis=1)
                        other_zero_by_condition[condition] = other_zero_condition_data[~np.isnan(other_zero_condition_data)]
            
            # Create comparative plots
            n_conditions = len(conditions_to_compare)
            
            # Determine subplot layout - use 2 rows for up to 10 conditions
            if n_conditions <= 5:
                # Single row layout for 5 or fewer conditions
                fig = plt.figure(figsize=(5*n_conditions, 10))
                kde_rows = 1
                kde_cols = n_conditions
                box_rows = 1
                box_cols = n_conditions
            else:
                # Two row layout for more than 5 conditions
                kde_cols = int(np.ceil(n_conditions / 2))  # Distribute across 2 rows
                kde_rows = 2 if n_conditions > kde_cols else 1
                box_cols = int(np.ceil(n_conditions / 2))  
                box_rows = 2 if n_conditions > box_cols else 1
                
                total_rows = kde_rows + box_rows
                fig = plt.figure(figsize=(5*max(kde_cols, box_cols), 5*total_rows))
            
            # KDE plots
            for i, condition in enumerate(conditions_to_compare):
                if n_conditions <= 5:
                    ax = plt.subplot(2, kde_cols, i + 1)
                else:
                    row = i // kde_cols
                    col = i % kde_cols
                    ax = plt.subplot(kde_rows + box_rows, max(kde_cols, box_cols), 
                                   row * max(kde_cols, box_cols) + col + 1)
                
                if condition in open_chrom_by_condition and condition in other_zero_by_condition:
                    open_data = open_chrom_by_condition[condition]
                    other_data = other_zero_by_condition[condition]
                    
                    # KDE plots
                    if len(open_data) > 1:
                        sns.kdeplot(open_data, label=f'Open Chromatin (n={len(open_data)})', ax=ax, alpha=0.7)
                    if len(other_data) > 1:
                        sns.kdeplot(other_data, label=f'Other 0-motif (n={len(other_data)})', ax=ax, alpha=0.7)
                    
                    # Add mean lines
                    if len(open_data) > 0:
                        ax.axvline(np.mean(open_data), color='blue', linestyle='--', alpha=0.8)
                    if len(other_data) > 0:
                        ax.axvline(np.mean(other_data), color='orange', linestyle='--', alpha=0.8)
                    
                    ax.set_title(f'{condition_label(condition)}\nOpen Chromatin vs Other 0-motif')
                    ax.set_xlabel('Log2(RNA/DNA)')
                    ax.set_ylabel('Density')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    
                    # Non-parametric statistical test only (Mann-Whitney U)
                    if len(open_data) > 1 and len(other_data) > 1:
                        try:
                            u_stat, u_pval = mannwhitneyu(open_data, other_data, alternative='two-sided')
                            
                            ax.text(0.05, 0.95, f'Mann-Whitney p = {u_pval:.3e}', 
                                   transform=ax.transAxes, verticalalignment='top', fontsize=8,
                                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                        except:
                            pass
            
            # Boxplots for each condition
            for i, condition in enumerate(conditions_to_compare):
                if n_conditions <= 5:
                    ax = plt.subplot(2, box_cols, box_cols + i + 1)
                else:
                    row = i // box_cols
                    col = i % box_cols
                    ax = plt.subplot(kde_rows + box_rows, max(kde_cols, box_cols), 
                                   kde_rows * max(kde_cols, box_cols) + row * max(kde_cols, box_cols) + col + 1)
                
                condition_plot_data = []
                if condition in open_chrom_by_condition:
                    for value in open_chrom_by_condition[condition]:
                        condition_plot_data.append({'type': 'Open Chromatin', 'expression': value})
                if condition in other_zero_by_condition:
                    for value in other_zero_by_condition[condition]:
                        condition_plot_data.append({'type': 'Other 0-motif', 'expression': value})
                
                if condition_plot_data:
                    condition_df = pd.DataFrame(condition_plot_data)
                    sns.boxplot(data=condition_df, x='type', y='expression', ax=ax)
                    ax.set_title(f'{condition_label(condition)}\nBoxplot Comparison')
                    ax.set_xlabel('Element Category')
                    ax.set_ylabel('Log2(RNA/DNA)')
                    ax.grid(True, alpha=0.3)
                    plt.setp(ax.get_xticklabels(), rotation=45)
            
            plt.tight_layout()
            plt.show()
            
            # Print summary statistics
            print("\n=== SUMMARY STATISTICS ===")
            for condition in conditions_to_compare:
                if condition in open_chrom_by_condition and condition in other_zero_by_condition:
                    open_data = open_chrom_by_condition[condition]
                    other_data = other_zero_by_condition[condition]
                    
                    print(f"\n{condition}:")
                    print(f"  Open chromatin: n={len(open_data)}, mean={np.mean(open_data):.3f}, std={np.std(open_data):.3f}")
                    print(f"  Other 0-motif: n={len(other_data)}, mean={np.mean(other_data):.3f}, std={np.std(other_data):.3f}")
                    if len(open_data) > 0 and len(other_data) > 0:
                        print(f"  Difference (Open - Other): {np.mean(open_data) - np.mean(other_data):.3f}")
        
        return {
            'open_chromatin_elements': open_chrom_elements,
            'open_chromatin_indices': open_chrom_indices,
            'open_chromatin_expression': open_chrom_expression,
            'other_zero_motif_elements': other_zero_motif_elements, 
            'other_zero_motif_indices': other_zero_motif_indices,
            'other_zero_motif_expression': other_zero_motif_expression,
            'open_chromatin_regions_list': open_chrom_ids,
            'zero_motif_ids': zero_motif_ids,
            'sample_names': separated_results['sample_names'], # should be in same order
            'matching_summary': {
                'total_zero_motif': len(zero_motif_ids),
                'open_chromatin_matched': len(open_chrom_elements),
                'other_zero_motif': len(other_zero_motif_elements)
            }
        }

class individualElementVolcano:

    def __init__(self):
        pass

    def __call__(self, motif_results=None, open_chrom_results=None, motif_counts=[0, 4], 
        conditions_to_compare=None, normalized_exp_data=None, normalized_element_ids=None, 
        sample_names=None, motif_info=None, condition_names=None, plot_type='enhanced'):
        """
        Callable interface for individual element volcano analysis.
        
        Parameters:
        - plot_type: 'motif', 'open_chromatin', or 'enhanced'
        """
        if plot_type == 'motif':
            return self.analyze_individual_motif_volcano_plots_normalized(
                motif_results=motif_results, motif_counts=motif_counts, 
                conditions_to_compare=conditions_to_compare,
                normalized_exp_data=normalized_exp_data, normalized_element_ids=normalized_element_ids,
                sample_names=sample_names, motif_info=motif_info, condition_names=condition_names
            )
        elif plot_type == 'open_chromatin':
            return self.analyze_individual_open_chromatin_volcano_plots_normalized(
                open_chrom_results=open_chrom_results, conditions_to_compare=conditions_to_compare,
                normalized_exp_data=normalized_exp_data, normalized_element_ids=normalized_element_ids,
                sample_names=sample_names
            )
        else:  # 'enhanced'
            return self.analyze_individual_enhanced_motif_volcano_plots_normalized(
                motif_results=motif_results, open_chrom_results=open_chrom_results,
                motif_counts=motif_counts, conditions_to_compare=conditions_to_compare,
                normalized_exp_data=normalized_exp_data, normalized_element_ids=normalized_element_ids,
                sample_names=sample_names, motif_info=motif_info, condition_names=condition_names
            )

    def calculate_individual_element_statistics(self, expression_data, element_ids, background_elements_indices, 
                                               condition_idx, sample_names, condition_name):
        """
        Calculate statistics for individual elements relative to a background distribution.
        """
        import numpy as np
        from scipy import stats
        
        # Get background distribution for this condition
        if len(background_elements_indices) == 0:
            return []
        
        # For averaged data (single condition column)
        if expression_data.ndim == 1 or expression_data.shape[1] == 1:
            background_values = expression_data[background_elements_indices].flatten()
        else:
            background_values = expression_data[background_elements_indices, condition_idx]
        
        background_values = background_values[~np.isnan(background_values)]
        
        if len(background_values) < 3:
            return []
        
        # Calculate statistics for each element
        element_stats = []
        
        for i, element_id in enumerate(element_ids):
            if expression_data.ndim == 1 or expression_data.shape[1] == 1:
                element_value = expression_data[i] if expression_data.ndim == 1 else expression_data[i, 0]
            else:
                element_value = expression_data[i, condition_idx]
            
            if np.isnan(element_value):
                continue
            
            # Calculate z-score relative to background
            background_mean = np.mean(background_values)
            background_std = np.std(background_values)
            
            if background_std > 0:
                z_score = (element_value - background_mean) / background_std
                # Convert z-score to p-value (two-tailed)
                p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
            else:
                z_score = 0
                p_value = 1.0
            
            # Alternative: percentile-based p-value
            percentile = (background_values < element_value).sum() / len(background_values)
            percentile_p_value = 2 * min(percentile, 1 - percentile)
            
            element_stats.append({
                'element_id': element_id,
                'element_index': i,
                'expression': element_value,
                'z_score': z_score,
                'p_value_zscore': p_value,
                'p_value_percentile': percentile_p_value,
                'log10_p_value_zscore': -np.log10(p_value) if p_value > 0 else np.nan,
                'log10_p_value_percentile': -np.log10(percentile_p_value) if percentile_p_value > 0 else np.nan,
                'significant_zscore': p_value < 0.05,
                'significant_percentile': percentile_p_value < 0.05
            })
        
        return element_stats

    def create_individual_motif_volcano_plots_normalized(self, 
        motif_results=None, motif_counts=[0, 4], conditions_to_compare=None,
        normalized_exp_data=None, normalized_element_ids=None, sample_names=None, 
        motif_info=None, condition_names=None):
        """
        Create volcano plots showing individual elements color-coded by motif count.
        Can use either motif_results OR normalized expression data.
        """
        import matplotlib.pyplot as plt
        import numpy as np
        import seaborn as sns
        
        print("=== CREATING INDIVIDUAL MOTIF ELEMENT VOLCANO PLOTS ===")
        
        # Handle data source selection and filtering (similar to volcano class)
        if normalized_exp_data is not None and normalized_element_ids is not None:
            print("Using provided normalized expression data...")
            
            if motif_info is None:
                raise ValueError("motif_info must be provided when using normalized_exp_data")
            
            # Filter data to only include elements present in motif_info
            print(f"Original normalized data shape: {normalized_exp_data.shape}")
            print(f"Original element count: {len(normalized_element_ids)}")
            print(f"Elements with motif info: {len(motif_info)}")
            
            valid_indices = []
            valid_element_ids = []
            
            for i, element_id in enumerate(normalized_element_ids):
                if element_id in motif_info:
                    valid_indices.append(i)
                    valid_element_ids.append(element_id)
            
            if len(valid_indices) == 0:
                raise ValueError("No elements found that have both normalized expression data and motif information!")
            
            print(f"Found {len(valid_indices)} elements with both expression and motif data")
            
            # Filter expression data and element IDs
            averaged_expression = normalized_exp_data[valid_indices, :]
            element_ids = valid_element_ids
            
            # Handle condition names
            if condition_names is not None:
                final_condition_names = condition_names
            elif sample_names is not None:
                final_condition_names = list(set(['_'.join(name.split('_')[:-1]) for name in sample_names]))
                final_condition_names.sort()
            else:
                raise ValueError("Must provide either condition_names or sample_names when using normalized data")
                
            print(f"Filtered normalized data shape: {averaged_expression.shape}")
            print(f"Using condition names: {final_condition_names}")
            
        elif motif_results is not None:
            print("Using motif_results data...")
            averaged_expression = motif_results['averaged_expression']
            element_ids = motif_results['element_ids']
            motif_info = motif_results['motif_info']
            final_condition_names = motif_results['condition_names']
        else:
            raise ValueError("Must provide either motif_results OR (normalized_exp_data + normalized_element_ids + motif_info)")
        
        if conditions_to_compare is None:
            conditions_to_compare = final_condition_names
        
        # Group elements by motif count
        elements_by_motif = {}
        for motif_count in motif_counts:
            elements_by_motif[motif_count] = []
            for i, element_id in enumerate(element_ids):
                if motif_info[element_id]['motif_count'] == motif_count:
                    elements_by_motif[motif_count].append(i)
            print(f"  {motif_count} motifs: {len(elements_by_motif[motif_count])} elements")
        
        # Create plots for each condition
        n_conditions = len([c for c in final_condition_names if c in conditions_to_compare])
        
        if n_conditions <= 5:
            cols = n_conditions
            rows = 1
        else:
            cols = int(np.ceil(n_conditions / 2))
            rows = 2
        
        fig, axes = plt.subplots(rows, cols, figsize=(8*cols, 6*rows))
        
        if n_conditions == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes if hasattr(axes, '__len__') else [axes]
        else:
            axes = axes.flatten()
        
        # Define colors for motif counts
        colors = plt.cm.viridis(np.linspace(0, 1, len(motif_counts)))
        motif_colors = {motif_count: colors[i] for i, motif_count in enumerate(motif_counts)}
        
        plot_idx = 0
        
        for cond_idx, condition in enumerate(final_condition_names):
            if condition not in conditions_to_compare:
                continue
            
            ax = axes[plot_idx]
            
            # Handle condition-specific expression data
            if averaged_expression.shape[1] == len(final_condition_names):
                condition_expression = averaged_expression[:, cond_idx]
            elif sample_names is not None:
                condition_sample_indices = [i for i, name in enumerate(sample_names) if condition in name]
                if condition_sample_indices:
                    condition_expression = np.nanmean(averaged_expression[:, condition_sample_indices], axis=1)
                else:
                    print(f"Warning: No samples found for condition {condition}")
                    continue
            else:
                condition_expression = averaged_expression[:, cond_idx]
            
            # Use 0-motif elements as background (if available)
            background_indices = elements_by_motif.get(0, [])
            
            # Plot each motif count category
            for motif_count in motif_counts:
                element_indices = elements_by_motif[motif_count]
                
                if len(element_indices) == 0:
                    continue
                
                # Calculate statistics for these elements
                if motif_count == 0 or len(background_indices) == 0:
                    # For 0-motif elements or when no background, use all other elements as background
                    other_indices = []
                    for other_motif in motif_counts:
                        if other_motif != motif_count:
                            other_indices.extend(elements_by_motif[other_motif])
                    background_for_calc = other_indices if other_indices else list(range(len(element_ids)))
                else:
                    background_for_calc = background_indices
                
                element_stats = self.calculate_individual_element_statistics(
                    condition_expression, element_ids, background_for_calc, 
                    0, None, condition  # 0 because condition_expression is 1D
                )
                
                # Filter for current motif count elements
                current_motif_stats = [stat for stat in element_stats 
                                     if stat['element_index'] in element_indices]
                
                if not current_motif_stats:
                    continue
                
                # Extract data for plotting
                expressions = [stat['expression'] for stat in current_motif_stats]
                log10_pvals = [stat['log10_p_value_percentile'] for stat in current_motif_stats]
                significant = [stat['significant_percentile'] for stat in current_motif_stats]
                
                # Plot points
                alphas = [0.8 if sig else 0.5 for sig in significant]
                sizes = [60 if sig else 30 for sig in significant]
                
                scatter = ax.scatter(expressions, log10_pvals, 
                                   c=[motif_colors[motif_count]] * len(expressions),
                                   alpha=alphas, s=sizes, 
                                   label=f'{motif_count} motifs (n={len(expressions)})',
                                   edgecolors='black', linewidth=0.3)
            
            # Add significance threshold
            ax.axhline(y=-np.log10(0.05), color='gray', linestyle='--', alpha=0.7, label='p = 0.05')
            
            # Labels and formatting
            ax.set_xlabel('Log2(RNA/DNA) [Normalized to Shuffled]')
            ax.set_ylabel('-Log10(p-value)')
            ax.set_title(f'{condition_label(condition)}\nIndividual Elements by Motif Count')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            
            plot_idx += 1
        
        # Hide empty subplots
        for i in range(plot_idx, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.show()

    def create_individual_open_chromatin_volcano_plots_normalized(self, 
        open_chrom_results=None, conditions_to_compare=None,
        normalized_exp_data=None, normalized_element_ids=None, sample_names=None):
        """
        Create volcano plots showing individual 0-motif elements color-coded by open chromatin status.
        Can use either open_chrom_results OR normalized expression data.
        """
        import matplotlib.pyplot as plt
        import numpy as np
        
        print("=== CREATING INDIVIDUAL OPEN CHROMATIN VOLCANO PLOTS ===")
        
        if normalized_exp_data is not None and normalized_element_ids is not None:
            print("Using normalized expression data...")
            
            # Extract open chromatin categorization from open_chrom_results
            open_chrom_elements = set(open_chrom_results['open_chromatin_elements'])
            other_zero_elements = set(open_chrom_results['other_zero_motif_elements'])
            
            # Filter normalized data for these specific elements
            open_chrom_indices = []
            other_zero_indices = []
            
            for i, element_id in enumerate(normalized_element_ids):
                if element_id in open_chrom_elements:
                    open_chrom_indices.append(i)
                elif element_id in other_zero_elements:
                    other_zero_indices.append(i)
            
            print(f"Open chromatin elements: {len(open_chrom_indices)}")
            print(f"Other 0-motif elements: {len(other_zero_indices)}")
            
            if len(open_chrom_indices) == 0 and len(other_zero_indices) == 0:
                print("No matching elements found in normalized data")
                return
            
            # Extract expression data
            if len(open_chrom_indices) > 0:
                open_chrom_expression = normalized_exp_data[open_chrom_indices, :]
                open_chrom_element_list = [normalized_element_ids[i] for i in open_chrom_indices]
            else:
                open_chrom_expression = np.array([]).reshape(0, normalized_exp_data.shape[1])
                open_chrom_element_list = []
            
            if len(other_zero_indices) > 0:
                other_zero_expression = normalized_exp_data[other_zero_indices, :]
                other_zero_element_list = [normalized_element_ids[i] for i in other_zero_indices]
            else:
                other_zero_expression = np.array([]).reshape(0, normalized_exp_data.shape[1])
                other_zero_element_list = []
            
        else:
            print("Using open_chrom_results data...")
            # Use original data from open_chrom_results
            open_chrom_expression = open_chrom_results['open_chromatin_expression']
            other_zero_expression = open_chrom_results['other_zero_motif_expression']
            open_chrom_element_list = open_chrom_results['open_chromatin_elements']
            other_zero_element_list = open_chrom_results['other_zero_motif_elements']
            sample_names = open_chrom_results['sample_names']
        
        # Group samples by condition
        condition_groups = {}
        for condition in conditions_to_compare:
            indices = []
            for i, sample in enumerate(sample_names):
                if condition in sample:
                    indices.append(i)
            condition_groups[condition] = indices
        
        n_conditions = len(conditions_to_compare)
        
        if n_conditions <= 5:
            cols = n_conditions
            rows = 1
        else:
            cols = int(np.ceil(n_conditions / 2))
            rows = 2
        
        fig, axes = plt.subplots(rows, cols, figsize=(8*cols, 6*rows))
        
        if n_conditions == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes if hasattr(axes, '__len__') else [axes]
        else:
            axes = axes.flatten()
        
        plot_idx = 0
        
        for condition in conditions_to_compare:
            sample_indices = condition_groups[condition]
            
            if len(sample_indices) == 0:
                continue
            
            ax = axes[plot_idx]
            
            # Average across replicates for this condition
            if open_chrom_expression.shape[0] > 0:
                open_chrom_condition = np.nanmean(open_chrom_expression[:, sample_indices], axis=1)
            else:
                open_chrom_condition = np.array([])
                
            if other_zero_expression.shape[0] > 0:
                other_zero_condition = np.nanmean(other_zero_expression[:, sample_indices], axis=1)
            else:
                other_zero_condition = np.array([])
            
            # Combine both categories into a single array for proper background calculation
            combined_expression = []
            combined_ids = []
            combined_categories = []
            
            # Add open chromatin elements
            for i, (expr_val, element_id) in enumerate(zip(open_chrom_condition, open_chrom_element_list)):
                if not np.isnan(expr_val):
                    combined_expression.append(expr_val)
                    combined_ids.append(element_id)
                    combined_categories.append('open_chromatin')
            
            # Add other 0-motif elements
            for i, (expr_val, element_id) in enumerate(zip(other_zero_condition, other_zero_element_list)):
                if not np.isnan(expr_val):
                    combined_expression.append(expr_val)
                    combined_ids.append(element_id)
                    combined_categories.append('other_zero')
            
            combined_expression = np.array(combined_expression)
            
            if len(combined_expression) < 3:
                ax.text(0.5, 0.5, f'Insufficient data\nfor {condition_label(condition)}', 
                       transform=ax.transAxes, ha='center', va='center')
                ax.set_title(f'{condition_label(condition)}')
                plot_idx += 1
                continue
            
            # Calculate statistics for each category
            for category in ['open_chromatin', 'other_zero']:
                # Get indices for current category
                category_indices = [i for i, cat in enumerate(combined_categories) if cat == category]
                
                # Get indices for background (other category)
                background_indices = [i for i, cat in enumerate(combined_categories) if cat != category]
                
                if len(category_indices) == 0 or len(background_indices) == 0:
                    continue
                
                # Calculate statistics for this category
                element_stats = self.calculate_individual_element_statistics(
                    combined_expression, combined_ids, background_indices,
                    0, sample_names, condition  # 0 because combined_expression is 1D
                )
                
                # Filter for current category elements
                current_category_stats = [stat for stat in element_stats 
                                        if stat['element_index'] in category_indices]
                
                if not current_category_stats:
                    continue
                
                # Extract data for plotting
                expressions = [stat['expression'] for stat in current_category_stats]
                log10_pvals = [stat['log10_p_value_percentile'] for stat in current_category_stats]
                significant = [stat['significant_percentile'] for stat in current_category_stats]
                
                # Plot points
                alphas = [0.8 if sig else 0.5 for sig in significant]
                sizes = [60 if sig else 30 for sig in significant]
                
                if category == 'open_chromatin':
                    color = 'red'
                    label = f'Open chromatin (n={len(expressions)})'
                else:
                    color = 'blue'
                    label = f'Other 0-motif (n={len(expressions)})'
                
                ax.scatter(expressions, log10_pvals, c=color, alpha=alphas, s=sizes,
                          label=label, edgecolors='black', linewidth=0.3)
            
            # Add significance threshold
            ax.axhline(y=-np.log10(0.05), color='gray', linestyle='--', alpha=0.7, label='p = 0.05')
            
            # Labels and formatting
            ax.set_xlabel('Log2(RNA/DNA) [Normalized to Shuffled]')
            ax.set_ylabel('-Log10(p-value)')
            ax.set_title(f'{condition_label(condition)}\nIndividual 0-motif Elements')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            
            plot_idx += 1
        
        # Hide empty subplots
        for i in range(plot_idx, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.show()

    def create_individual_enhanced_motif_volcano_plots_normalized(self,
        motif_results=None, open_chrom_results=None, motif_counts=[0, 4], conditions_to_compare=None,
        normalized_exp_data=None, normalized_element_ids=None, sample_names=None, 
        motif_info=None, condition_names=None):
        """
        Create volcano plots showing individual elements with enhanced categorization.
        Can use either original data sources OR normalized expression data.
        """
        import matplotlib.pyplot as plt
        import numpy as np
        
        print("=== CREATING INDIVIDUAL ENHANCED MOTIF VOLCANO PLOTS ===")
        
        # Handle data source selection and filtering (similar to other methods)
        if normalized_exp_data is not None and normalized_element_ids is not None:
            print("Using provided normalized expression data...")
            
            if motif_info is None:
                raise ValueError("motif_info must be provided when using normalized_exp_data")
            
            # Filter data to only include elements present in motif_info
            valid_indices = []
            valid_element_ids = []
            
            for i, element_id in enumerate(normalized_element_ids):
                if element_id in motif_info:
                    valid_indices.append(i)
                    valid_element_ids.append(element_id)
            
            if len(valid_indices) == 0:
                raise ValueError("No elements found that have both normalized expression data and motif information!")
            
            averaged_expression = normalized_exp_data[valid_indices, :]
            element_ids = valid_element_ids
            
            # Handle condition names
            if condition_names is not None:
                final_condition_names = condition_names
            elif sample_names is not None:
                final_condition_names = list(set(['_'.join(name.split('_')[:-1]) for name in sample_names]))
                final_condition_names.sort()
            else:
                raise ValueError("Must provide either condition_names or sample_names when using normalized data")
            
        elif motif_results is not None:
            print("Using motif_results data...")
            averaged_expression = motif_results['averaged_expression']
            element_ids = motif_results['element_ids']
            motif_info = motif_results['motif_info']
            final_condition_names = motif_results['condition_names']
        else:
            raise ValueError("Must provide either motif_results OR (normalized_exp_data + normalized_element_ids + motif_info)")
        
        if conditions_to_compare is None:
            conditions_to_compare = final_condition_names
        
        # Extract open chromatin categorization
        open_chrom_elements = set(open_chrom_results['open_chromatin_elements'])
        other_zero_motif_elements = set(open_chrom_results['other_zero_motif_elements'])
        
        # Enhanced categorization
        elements_by_category = {
            'open_chromatin_0': [],
            'other_0_motif': []
        }
        
        # Add other motif counts
        for motif_count in motif_counts:
            if motif_count != 0:
                elements_by_category[f'{motif_count}_motifs'] = []
        
        # Categorize elements
        for i, element_id in enumerate(element_ids):
            element_motif_count = motif_info[element_id]['motif_count']
            
            if element_motif_count == 0:
                if element_id in open_chrom_elements:
                    elements_by_category['open_chromatin_0'].append(i)
                elif element_id in other_zero_motif_elements:
                    elements_by_category['other_0_motif'].append(i)
            elif element_motif_count in motif_counts:
                elements_by_category[f'{element_motif_count}_motifs'].append(i)
        
        n_conditions = len([c for c in final_condition_names if c in conditions_to_compare])
        
        if n_conditions <= 5:
            cols = n_conditions
            rows = 1
        else:
            cols = int(np.ceil(n_conditions / 2))
            rows = 2
        
        fig, axes = plt.subplots(rows, cols, figsize=(10*cols, 8*rows))
        
        if n_conditions == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes if hasattr(axes, '__len__') else [axes]
        else:
            axes = axes.flatten()
        
        # Define colors for categories
        category_colors = {
            'open_chromatin_0': 'red',
            'other_0_motif': 'blue',
            '1_motifs': 'green',
            '2_motifs': 'orange', 
            '3_motifs': 'purple',
            '4_motifs': 'brown'
        }
        
        plot_idx = 0
        
        for cond_idx, condition in enumerate(final_condition_names):
            if condition not in conditions_to_compare:
                continue
            
            ax = axes[plot_idx]
            
            # Handle condition-specific expression data
            if averaged_expression.shape[1] == len(final_condition_names):
                condition_expression = averaged_expression[:, cond_idx]
            elif sample_names is not None:
                condition_sample_indices = [i for i, name in enumerate(sample_names) if condition in name]
                if condition_sample_indices:
                    condition_expression = np.nanmean(averaged_expression[:, condition_sample_indices], axis=1)
                else:
                    print(f"Warning: No samples found for condition {condition}")
                    continue
            else:
                condition_expression = averaged_expression[:, cond_idx]
            
            # Use other 0-motif elements as background
            background_indices = elements_by_category['other_0_motif']
            
            # Add this as a backup right before the plotting loop in the enhanced method:
            if 'category_markers' not in locals():
                category_markers = {
                    'open_chromatin_0': 'o',    # Circle
                    'other_0_motif': 's',       # Square
                    '1_motifs': '^',            # Triangle up
                    '2_motifs': 'D',            # Diamond
                    '3_motifs': 'v',            # Triangle down
                    '4_motifs': '<',            # Triangle left
                    '5_motifs': '>',            # Triangle right
                    '6_motifs': 'p'             # Pentagon
                }
    
            # Plot each category
            for category, element_indices in elements_by_category.items():
                if len(element_indices) == 0:
                    continue
                
                # Calculate statistics
                if category == 'other_0_motif' or len(background_indices) == 0:
                    # Use all other elements as background
                    other_indices = []
                    for other_cat, other_indices_list in elements_by_category.items():
                        if other_cat != category:
                            other_indices.extend(other_indices_list)
                    background_for_calc = other_indices if other_indices else list(range(len(element_ids)))
                else:
                    background_for_calc = background_indices
                
                element_stats = self.calculate_individual_element_statistics(
                    condition_expression, element_ids, background_for_calc, 
                    0, None, condition  # 0 because condition_expression is 1D
                )
                
                # Filter for current category elements
                current_category_stats = [stat for stat in element_stats 
                                        if stat['element_index'] in element_indices]
                
                if not current_category_stats:
                    continue
                
                # Extract data for plotting
                expressions = [stat['expression'] for stat in current_category_stats]
                log10_pvals = [stat['log10_p_value_percentile'] for stat in current_category_stats]
                significant = [stat['significant_percentile'] for stat in current_category_stats]
                
                # Plot points
                alphas = [0.8 if sig else 0.5 for sig in significant]
                sizes = [60 if sig else 30 for sig in significant]
                
                color = category_colors.get(category, '#808080')  # Default to gray if category not found
                marker = category_markers.get(category, 'o')    # Default to circle if marker not found
                
                ax.scatter(expressions, log10_pvals, c=color, alpha=alphas, s=sizes,
                          marker=marker, 
                          label=f'{category.replace("_", " ")} (n={len(expressions)})',
                          edgecolors='black', linewidth=0.5)
            
            # Add significance threshold
            ax.axhline(y=-np.log10(0.05), color='gray', linestyle='--', alpha=0.7, label='p = 0.05')
            
            # Labels and formatting
            ax.set_xlabel('Log2(RNA/DNA) [Normalized to Shuffled]')
            ax.set_ylabel('-Log10(p-value)')
            ax.set_title(f'{condition_label(condition)}\nIndividual Elements (Enhanced Categories)')
            ax.legend(fontsize=8, bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, alpha=0.3)
            
            plot_idx += 1
        
        # Hide empty subplots
        for i in range(plot_idx, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.show()

    # Wrapper methods for easy use
    def analyze_individual_motif_volcano_plots_normalized(self, 
        motif_results=None, motif_counts=[0, 4], conditions_to_compare=None,
        normalized_exp_data=None, normalized_element_ids=None, sample_names=None, 
        motif_info=None, condition_names=None):
        """Complete workflow for individual motif element volcano plots."""
        self.create_individual_motif_volcano_plots_normalized(
            motif_results, motif_counts, conditions_to_compare,
            normalized_exp_data, normalized_element_ids, sample_names, 
            motif_info, condition_names)

    def analyze_individual_open_chromatin_volcano_plots_normalized(self, 
        open_chrom_results=None, conditions_to_compare=None,
        normalized_exp_data=None, normalized_element_ids=None, sample_names=None):
        """Complete workflow for individual open chromatin element volcano plots."""
        self.create_individual_open_chromatin_volcano_plots_normalized(
            open_chrom_results, conditions_to_compare,
            normalized_exp_data, normalized_element_ids, sample_names)

    def analyze_individual_enhanced_motif_volcano_plots_normalized(self,
        motif_results=None, open_chrom_results=None, motif_counts=[0, 4], conditions_to_compare=None,
        normalized_exp_data=None, normalized_element_ids=None, sample_names=None, 
        motif_info=None, condition_names=None):
        """Complete workflow for individual enhanced motif element volcano plots."""
        self.create_individual_enhanced_motif_volcano_plots_normalized(
            motif_results, open_chrom_results, motif_counts, conditions_to_compare,
            normalized_exp_data, normalized_element_ids, sample_names, 
            motif_info, condition_names)