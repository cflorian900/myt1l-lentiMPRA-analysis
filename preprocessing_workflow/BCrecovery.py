# -*- coding: utf-8 -*-
"""
Created on Sun Oct 26 12:23:36 2025

@author: jdlab
"""

def BCrecovery(dataID, counts):
    '''
    Function that collapses BC's with counts to get %BC recovery.
    Args:
        dataID = names (TDM_lib_setup.dataList)
        counts = can use raw counts (tmp.mergedData) or CPM (tmpExp.cpm_val)
    '''
    
    # group IDs by substring; only works if your elements are named with element with _1, _2, etc. at the end
    substrings = unique_no_sort(['_'.join(x.split('_')[:-1]) for x in dataID[:,0]])
    # initialize dictionary for storing key,value pairs of base element name and %BC recovery
    percBC = {}
    for substr in substrings:
        percBC[substr] = []
        keep = [] # remember indexes of data that are all BCs of the same element
        for ID,idx in zip(dataID, range(counts.shape[0])):
            if substr == '_'.join(ID[0].split('_')[:-1]):
                keep.append(idx)
        # subset BCs for a single element and count # of 0's for each sample
        subData = np.take(counts, keep, axis = 0)
        for idx in range(subData.shape[1]):
            num_zeros = np.count_nonzero(subData[:,idx] == 0)
            percBC[substr].append((len(keep)-num_zeros)/len(keep))
		
    return percBC

#%%
percBC = BCrecovery(tmp.dataIDs, tmp.mergedData)
percBCdf = pd.DataFrame.from_dict(percBC, orient = 'index', columns = samples)
#%%
# Heatmap with hierarchical clustering
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(percBCdf, cmap='RdYlGn', vmin=0, vmax=1, 
            cbar_kws={'label': '% BC Recovery'},
            xticklabels=True, yticklabels=False)
plt.title('Barcode Recovery Rate per Element and Sample')
plt.xlabel('Sample')
plt.ylabel('Element')
plt.tight_layout()
plt.show()
#%%
# Box plot or violin plot by sample
fig, ax = plt.subplots(figsize=(14, 6))
percBCdf.T.boxplot(ax=ax, rot=90)
# Remove x-axis tick labels
ax.tick_params(axis='x', labelbottom=False)
ax.axhline(y=0.8, color='r', linestyle='--', label='80% threshold')
ax.axhline(y=0.5, color='orange', linestyle='--', label='50% threshold')
plt.ylabel('% BC Recovery')
plt.xlabel('Element')
plt.title('Barcode Recovery Distribution by Element')
plt.legend()
plt.tight_layout()
plt.show()
#%%
# Calculate mean and standard error per sample
sample_means = percBCdf.mean(axis=0)
# from pDNA
# np.mean([0.767672,0.764343,0.763790]) = np.float64(0.7652683333333332)
# normalize each %BC to mean of pDNA
sample_means_mod = sample_means / np.mean([0.739137,0.735990,0.734142])
sample_se = percBCdf.sem(axis=0)  # Standard error of the mean

# Create bar plot with threshold coloring and error bars
fig, ax = plt.subplots(figsize=(12, 6))
# colors = ['green' if x >= 0.8 else 'orange' if x >= 0.5 else 'red' 
#           for x in sample_means]
colors = ['green' if x >= 0.8 else 'orange' if x >= 0.5 else 'red' 
          for x in sample_means_mod]

# bars = ax.bar(range(len(sample_means)), sample_means, 
#               yerr=sample_se, capsize=5, color=colors,
#               error_kw={'elinewidth': 1, 'ecolor': 'black', 'alpha': 0.7})
bars = ax.bar(range(len(sample_means_mod)), sample_means_mod, 
              yerr=sample_se, capsize=5, color=colors,
              error_kw={'elinewidth': 1, 'ecolor': 'black', 'alpha': 0.7})

ax.axhline(y=0.8, color='darkgreen', linestyle='--', alpha=0.7, label='Good (≥80%)')
ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='Acceptable (≥50%)')

# plt.xticks(range(len(sample_means)), sample_means.index, rotation=90)
plt.xticks(range(len(sample_means_mod)), sample_means_mod.index, rotation=90)
plt.ylabel('Mean % BC Recovery ± SE')
plt.xlabel('Sample')
plt.title('Mean Barcode Recovery per Sample (QC Metric)')
plt.legend()
plt.ylim(0, 1.05)
plt.tight_layout()
plt.show()

# Print summary statistics
print(f"Samples with <50% BC recovery: {sum(sample_means < 0.5)}")
print(f"Samples with 50-80% BC recovery: {sum((sample_means >= 0.5) & (sample_means < 0.8))}")
print(f"Samples with ≥80% BC recovery: {sum(sample_means >= 0.8)}")
#%%
# Separate DNA and RNA samples
dna_cols = [col for col in percBCdf.columns if 'DNA' in col]
rna_cols = [col for col in percBCdf.columns if 'DNA' not in col]

if dna_cols and rna_cols:
    dna_mean = percBCdf[dna_cols].mean(axis=1)
    rna_mean = percBCdf[rna_cols].mean(axis=1)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(dna_mean, rna_mean, alpha=0.5)
    ax.plot([0, 1], [0, 1], 'r--', label='y=x')
    ax.set_xlabel('Mean % BC Recovery (DNA)')
    ax.set_ylabel('Mean % BC Recovery (RNA)')
    ax.set_title('BC Recovery: DNA vs RNA Samples')
    ax.legend()
    plt.tight_layout()
    plt.show()
#%%
# Get condition groupings similar to your workflow
conditions = unique_no_sort([x.split('_')[0] for x in samples])

fig, axes = plt.subplots(2, len(conditions)//2 + len(conditions)%2, 
                         figsize=(15, 8))
axes = axes.flatten()

for idx, condition in enumerate(conditions):
    cond_samples = [s for s in samples if condition in s]
    cond_data = percBCdf[cond_samples].values.flatten()
    
    axes[idx].hist(cond_data, bins=20, edgecolor='black', alpha=0.7)
    axes[idx].axvline(x=0.8, color='r', linestyle='--')
    axes[idx].set_title(f'{condition}')
    axes[idx].set_xlabel('% BC Recovery')
    axes[idx].set_ylabel('Frequency')
    axes[idx].set_xlim(0, 1)

plt.tight_layout()
plt.show()
