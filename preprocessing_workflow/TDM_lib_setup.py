'''
This sets up a library class. Reads in counts files in this format: element_name\tcount
Data file names should not have a "." as a separately except preceding the file extension.
'''

import os
import numpy as np
import pandas as pd
from Bio.Seq import Seq
from Bio import SeqUtils
from itertools import repeat
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import textalloc as ta # for repelling labels on PCA

class TDMlibrary(object):

	#def __init__(self, setupFile, dataList=None, directory=None):
	def __init__(self, directory, dataList=None, mergedData=None, meta=None, dataIDs=None, countsFilter=None):
		#self.setupFile = setupFile
		self.directory = directory
		self.dataList = []
		self.mergedData = np.array([])
		self.meta = np.array([])
		self.dataIDs = np.array([], dtype = object)
		self.countsFilter = np.array([], dtype = int)
		self.BCrepFilter = np.array([], dtype = float)
	
	# don't think I'll actually use a configuration file at the moment
	# def configure(setupFile):

		# read in library setup file (not sure if I'm actually going to use this method as of 8/22/24)
		# the following fields are required in this specific order:
			# <directory where data is located\n> (for data description refer to TDMLibrary.py)
			# <\n>

	def load_data(self, directory, samples, mergedData=None):
		directory_byte = os.fsencode(directory)
		# prepare file lists for reading in counts files as a batch
		file_list = [os.fsdecode(file) for file in os.listdir(directory_byte)]
		data_names = [x+'.txt' for x in samples]
		# append base name of file (e.g. sample name) to dataList
		self.dataList = [x for x in samples]
		
		dataIDs = np.loadtxt(data_names[0], usecols = (0), skiprows = 1, dtype=object) # data with a header
		# dataIDs = np.loadtxt(data_names[0], usecols = (0), dtype=object) # data without header
		# give everything a definite shape
		dataIDs = dataIDs.reshape(dataIDs.shape[0],1)
		
		self.dataIDs = dataIDs

		# load first dataset as an array
		mergedData = np.loadtxt(data_names[0], usecols = (1), skiprows=1, dtype=int) # this is for data with a header, but you have to know which column has counts data in numerical order
		mergedData = mergedData.reshape(mergedData.shape[0],1)
		# mergedData = np.loadtxt(data_names[0], usecols = (1), dtype=int) 
		# mergedData = mergedData.reshape(mergedData.shape[0],1)
		
		# append counts columns for each sample to matrix
		for i in range(1, len(data_names)):
			tmp = np.loadtxt(data_names[i], usecols = (1), skiprows=1, dtype=int) # this is for data with a header, but you have to know which column has counts data in numerical order
			# tmp = np.loadtxt(data_names[i], usecols = (1), dtype = int) # data without header
			#tmp = tmp[:,1].reshape(tmp[:,1].shape[0],1) # array shapes must match for stacking
			tmp = tmp.reshape(tmp.shape[0],1) # without ID column 
			mergedData = np.hstack((mergedData, tmp))
			del tmp

		self.mergedData = mergedData

		#return mergedData

	def getFilterMetric(self):
		'''
		Function that looks at sequencing coverage: 
			- this is akin to a dispersion plot (coefficient of variation)
			- used for determining minimum read depth cutoff per BC
		'''
		# calculate the standard deviation and mean per BC (i.e. row)
		stdev = np.std(self.mergedData, axis = 1)
		rowMean = np.mean(self.mergedData, axis = 1)
		
		return stdev/rowMean, rowMean

	@staticmethod
	def calculatePCA(cpm, names, numPC, PCarg1, PCarg2):
		'''
		Calculates <numPC> principle components and plots PCarg1 and PCarg2 PCs.
		Returns filtered_df for use with PCplus function.
		'''
		# get numerical values from PCarg1 and PCarg2 parameters which should be the last index of the string.
		numPCarg1 = int(PCarg1[-1])
		numPCarg2 = int(PCarg2[-1])
		# PCA that handles missing data (i.e. NaN)
		# Create DataFrame from CPM values
		PCA_df = pd.DataFrame({x:cpm[:,y] for x,y in zip(names, range(cpm.shape[1]))})

		# Transpose the data so samples are rows and genes are columns
		PCA_df_T = PCA_df.T

		# Count NaN values in each column (each BC)
		nan_counts = PCA_df_T.isna().sum()
		total_samples = PCA_df_T.shape[0]

		# Define a threshold for the maximum percentage of NaN values allowed per BC
		# For example, keep BCs where at least 70% of samples have data
		threshold = 0.3  # maximum 30% NaNs allowed

		# Filter out columns (BCs) with too many NaN values
		filtered_df = PCA_df_T.loc[:, nan_counts/total_samples <= threshold]

		# For remaining NaN values, we'll impute them with the column mean
		filtered_df = filtered_df.fillna(filtered_df.mean())

		# Now perform PCA on the cleaned data
		scaler = StandardScaler()
		scaled_data = scaler.fit_transform(filtered_df)
		pca = PCA(n_components=numPC)  # Specify the number of components to retain
		pca.fit(scaled_data)
		transformed_data = pca.transform(scaled_data)

		# Create dataframe for PCA data
		transDFT = pd.DataFrame({
			'sample': PCA_df_T.index,
			PCarg1: transformed_data[:, numPCarg1-1], # subtract 1 for 0 indexing
			PCarg2: transformed_data[:, numPCarg2-1]
		})

		# Print some stats about the filtering and PCA results
		print(f"Number of genes/elements before filtering: {PCA_df_T.shape[1]}")
		print(f"Number of genes/elements after filtering: {filtered_df.shape[1]}")
		print(f"Explained variance: {PCarg1} = {pca.explained_variance_ratio_[0]*100:.2f}%, {PCarg2} = {pca.explained_variance_ratio_[1]*100:.2f}%")

		# Create the PCA plot using textalloc
		if PCarg1 == 'PC1' and PCarg2 == 'PC2':
			x, y = transDFT.PC1, transDFT.PC2
		elif PCarg1 == 'PC2' and PCarg2 == 'PC3':
			x, y = transDFT.PC2, transDFT.PC3
		elif PCarg1 == 'PC3' and PCarg2 == 'PC4':
			x, y = transDFT.PC3, transDFT.PC4
		fig, ax = plt.subplots(figsize=(10, 8))
		ax.scatter(x, y, c='b')

		# Create text labels for each sample
		text_list = [f'{i}' for i in transDFT['sample']]

		# Use textalloc to arrange the labels
		ta.allocate(ax, x, y,
			text_list,
			x_scatter=x, y_scatter=y,
			textsize=10)

		# Add labels and grid
		plt.xlabel(f'{PCarg1} ({pca.explained_variance_ratio_[numPCarg1-1]*100:.2f}%)')
		plt.ylabel(f'{PCarg2} ({pca.explained_variance_ratio_[numPCarg2-1]*100:.2f}%)')
		plt.title('PCA of Samples')
		plt.grid(True)
		plt.tight_layout()
		plt.show()

		# Get the explained variance
		explained_variance = pca.explained_variance_ratio_ * 100

		# If you need the transformed data for other purposes, it's in pca_result_df
		# Print out the results
		print(f"Number of genes/elements before filtering: {PCA_df_T.shape[1]}")
		print(f"Number of genes/elements after filtering: {filtered_df.shape[1]}")
		print(f"Explained variance: {PCarg1} = {explained_variance[0]:.2f}%, {PCarg2} = {explained_variance[1]:.2f}%")
		#print(pca_result_df)
		return filtered_df

	@staticmethod
	def PCplus(numPC, filtered_df):
		# check if any other principle components aid in explaining the variance
		# This plots the first <numPC> or maximum if not <numPC>

		# Calculate the number of components (min of <numPC> or max possible)
		n_components = min(numPC, filtered_df.shape[0], filtered_df.shape[1])

		# Now perform PCA
		scaler = StandardScaler()
		scaled_data = scaler.fit_transform(filtered_df)
		pca = PCA(n_components=n_components)
		pca.fit(scaled_data)

		# Get the explained variance
		explained_variance = pca.explained_variance_ratio_ * 100

		# Create a dataframe for plotting
		variance_df = pd.DataFrame({
			'Principal Component': [f'PC{i+1}' for i in range(n_components)],
			'Explained Variance (%)': explained_variance
		})

		# Create bar plot for the explained variance
		plt.figure(figsize=(12, 6))
		sns.set_style("whitegrid")
		ax = sns.barplot(x='Principal Component', y='Explained Variance (%)', data=variance_df, 
			color='steelblue', alpha=0.8)

		# Add exact percentage values on top of bars
		for i, v in enumerate(explained_variance):
			ax.text(i, v + 0.5, f'{v:.2f}%', ha='center', fontsize=10)

		# Calculate and display cumulative variance
		cumulative_variance = np.cumsum(explained_variance)
		ax2 = ax.twinx()
		ax2.plot(range(n_components), cumulative_variance, 'ro-', linewidth=2, markersize=6)
		ax2.set_ylabel('Cumulative Variance (%)', color='r')
		ax2.tick_params(axis='y', colors='r')
		ax2.set_ylim(0, 100.5)

		# Annotate the cumulative line
		for i, v in enumerate(cumulative_variance):
			if i % 2 == 0 or i == n_components-1:  # Only annotate every other point to avoid clutter
				ax2.text(i, v + 2, f'{v:.1f}%', ha='center', color='darkred', fontsize=9)

		# Add title and labels
		plt.title('Explained Variance by Principal Components', fontsize=14, pad=20)
		ax.set_xlabel('Principal Component', fontsize=12)
		ax.set_ylabel('Explained Variance (%)', fontsize=12)
		plt.tight_layout()
		plt.show()

		# Print the explained variance for each PC
		print("Explained Variance by Principal Component:")
		for i, var in enumerate(explained_variance):
			print(f"PC{i+1}: {var:.2f}%")
		print(f"\nCumulative Variance at PC{n_components}: {cumulative_variance[-1]:.2f}%")

		# Also print how many components are needed to explain 80% and 90% of variance
		pc_80 = np.where(cumulative_variance >= 80)[0][0] + 1 if any(cumulative_variance >= 80) else "More than 10"
		pc_90 = np.where(cumulative_variance >= 90)[0][0] + 1 if any(cumulative_variance >= 90) else "More than 10"
		print(f"Components needed to explain 80% of variance: {pc_80}")
		print(f"Components needed to explain 90% of variance: {pc_90}")

	def filterBCmetric(self, minCount, minRep, conditions):
		'''
		Function that looks at number of BCs/element that meet criteria #1 (above)
		in at least <minRep> number of replicates.

		Parameters:
		- minCount: minimum count threshold
		- minRep: minimum number of replicates that must exceed the count threshold
		- conditions: list of condition names (without rep number)

		Returns:
		- Updates self.countsFilter with filtered data (NaN for filtered-out values)
		
		IMPORTANT: This version preserves the original sample order in self.dataList
		'''
		
		# Build condition groups using a dictionary to track indices by condition
		# This approach does NOT reorder samples
		condIDX = {cond: [] for cond in conditions}
		
		# Map each sample to its condition group
		for idx, sample_name in enumerate(self.dataList):
			for cond in conditions:
				if cond in sample_name:
					condIDX[cond].append(idx)
					break  # Each sample belongs to only one condition

		def rowEval(row, minCount, minRep):
			'''Helper function to evaluate if a row meets filtering criteria.
			For each row:
			- Count how many replicates have counts > minCount
			- If at least minRep replicates meet this criterion, keep the row as is
			- Otherwise, replace the whole row with NaN values
			'''
			# Count how many elements exceed the threshold
			gtCount = 0
			for val in row:
				if val >= minCount:
					gtCount += 1
		
			# If enough replicates meet the criterion, return the row as is
			# Otherwise, return a row of NaNs
			if gtCount >= minRep:
				return row.astype(float)  # Convert to float to handle NaN
			else:
				return np.array([np.nan] * len(row), dtype=float)

		# Initialize filtered_data with same shape as mergedData to preserve column order
		filtered_data = np.zeros((self.mergedData.shape[0], self.mergedData.shape[1]), dtype=float)

		# Process each condition group and place results back in original positions
		for cond in conditions:
			indices = condIDX[cond]
			if not indices:
				continue
				
			# Extract data for the current condition
			tmpData = self.mergedData[:, indices]

			# Apply filtering row by row
			for i in range(tmpData.shape[0]):
				row_result = rowEval(tmpData[i], minCount, minRep)
				# Place filtered results back in their ORIGINAL column positions
				for j, col_idx in enumerate(indices):
					filtered_data[i, col_idx] = row_result[j]

		self.countsFilter = filtered_data
		# NOTE: self.dataList is NOT modified - original order is preserved

	# def filterBCmetric(self, minCount, minRep, conditions):
	# 	'''
	# 	Function that looks at number of BCs/element that meet criteria #1 (above)
	# 	in at least <minRep> number of replicates.

	# 	Parameters:
	# 	- minCount: minimum count threshold
	# 	- minRep: minimum number of replicates that must exceed the count threshold
	# 	- conditions: list of condition names (without rep number)

	# 	Returns:
	# 	- Updates self.countsFilter with filtered data (NaN for filtered-out values)
	# 	'''
	# 	condIDX = [] # will be a list of lists where each nested list is a group of replicates for a single condition
	# 	updatedSamples = [] # this function will get sample names and data columns out of order, so we need to update the sample names
	# 	for cond in conditions:
	# 		tmpCond = [] 
	# 		for idx in range(len(self.dataList)):
	# 			if cond in self.dataList[idx]:
	# 				tmpCond.append(idx)
	# 				updatedSamples.append(self.dataList[idx])
	# 		condIDX.append(tmpCond)
		
	# 	# update self.dataList
	# 	self.dataList = updatedSamples

	# 	def rowEval(row, minCount, minRep):
	# 		'''Helper function to evaluate if a row meets filtering criteria.
	# 		For each row:
	# 		- Count how many replicates have counts > minCount
	# 		- If at least minRep replicates meet this criterion, keep the row as is
	# 		- Otherwise, replace the whole row with NaN values
	# 		'''
	# 		# Count how many elements exceed the threshold
	# 		gtCount = 0
	# 		for val in row:
	# 			if val >= minCount:
	# 				gtCount += 1
		
	# 		# If enough replicates meet the criterion, return the row as is
	# 		# Otherwise, return a row of NaNs
	# 		if gtCount >= minRep:
	# 			return row
	# 		else:
	# 			return np.array([np.nan] * len(row), dtype=float)
	# 			#return np.full_like(row, np.nan)

	# 	# Create a copy of the merged data to avoid modifying the original
	# 	filtered_data = np.zeros((self.mergedData.shape[0], 0))
	# 	#filtered_data = np.zeros((self.mergedData.shape[0], 0))

	# 	for idx in range(len(condIDX)):
	# 		# Extract data for the current condition
	# 		tmpData = self.mergedData[:, condIDX[idx]]

	# 		# Apply filtering row by row
	# 		filtered_condition = np.zeros((tmpData.shape[0], tmpData.shape[1]), dtype=float)
	# 		#filtered_condition = np.zeros_like(tmpData)
	# 		for i in range(tmpData.shape[0]):
	# 			filtered_condition[i] = rowEval(tmpData[i], minCount, minRep)

	# 		# Append to the result
	# 		filtered_data = np.hstack((filtered_data, filtered_condition))

	# 	self.countsFilter = filtered_data

	def filterBCmetric_pDNA(self, minCount):
		'''
		Function that filters based on pDNA sample performance.
		If pDNA samples meet the minCount threshold, the entire row is kept.
		Otherwise, the entire row is set to NaN.

		Parameters:
		- minCount: minimum count threshold for pDNA samples

		Returns:
		- Updates self.countsFilter with filtered data (NaN for filtered-out values)
		'''
		
		# Find indices of pDNA samples
		pDNA_indices = []
		for idx, sample_name in enumerate(self.dataList):
			if 'pDNA' in sample_name:
				pDNA_indices.append(idx)
		
		if not pDNA_indices:
			print("Warning: No pDNA samples found in dataList")
			# If no pDNA samples found, return original data
			self.countsFilter = self.mergedData.astype(float)
			return
		
		print(f"Found {len(pDNA_indices)} pDNA samples: {[self.dataList[i] for i in pDNA_indices]}")
		
		def rowEval_pDNA(row, minCount, pDNA_indices):
			'''Helper function to evaluate if a row meets pDNA filtering criteria.
			For each row:
			- Check if ALL pDNA samples have counts >= minCount
			- If yes, keep the row as is
			- Otherwise, replace the whole row with NaN values
			'''
			
			# Check if all pDNA samples meet the threshold
			pDNA_values = [row[i] for i in pDNA_indices]
			
			# Check if all pDNA samples meet the minimum count threshold
			if all(val >= minCount for val in pDNA_values):
				return row
			else:
				return np.array([np.nan] * len(row), dtype=float)
		
		# Create a copy of the merged data and convert to float to handle NaN
		# filtered_data = np.zeros((self.mergedData.shape[0], self.mergedData.shape[1]), dtype=float)
		filtered_data = np.zeros((self.BCrepFilter.shape[0], self.BCrepFilter.shape[1]), dtype=float)
		
		# Apply filtering row by row
		# for i in range(self.mergedData.shape[0]):
		for i in range(self.BCrepFilter.shape[0]):
			# filtered_data[i] = rowEval_pDNA(self.mergedData[i], minCount, pDNA_indices)
			filtered_data[i] = rowEval_pDNA(self.BCrepFilter[i], minCount, pDNA_indices)
		
		# Identify rows that are not all NaN (i.e., rows to keep)
		non_nan_rows = ~np.isnan(filtered_data).all(axis=1)
		
		# Remove NaN rows from filtered data
		self.countsFilter = filtered_data[non_nan_rows]
		
		# Remove corresponding rows from dataIDs
		self.dataIDs = self.dataIDs[non_nan_rows]
		
		# Print some stats about the filtering
		print(f"Rows kept after pDNA filtering: {non_nan_rows.sum()} out of {filtered_data.shape[0]} ({non_nan_rows.sum()/filtered_data.shape[0]*100:.1f}%)")
		print(f"Final filtered data shape: {self.countsFilter.shape}")
		print(f"Final dataIDs shape: {self.dataIDs.shape}")


	# Alternative version if you want ANY pDNA sample to meet threshold instead of ALL
	def filterBCmetric_pDNA_any(self, minCount):
		'''
		Alternative version: keeps row if ANY pDNA sample meets the threshold
		(instead of requiring ALL pDNA samples to meet it)
		'''
		
		# Find indices of pDNA samples
		pDNA_indices = []
		for idx, sample_name in enumerate(self.dataList):
			if 'pDNA' in sample_name:
				pDNA_indices.append(idx)
		
		if not pDNA_indices:
			print("Warning: No pDNA samples found in dataList")
			self.countsFilter = self.mergedData.astype(float)
			return
		
		print(f"Found {len(pDNA_indices)} pDNA samples: {[self.dataList[i] for i in pDNA_indices]}")
		
		def rowEval_pDNA_any(row, minCount, pDNA_indices):
			'''Helper function - keeps row if ANY pDNA sample meets threshold'''
			
			pDNA_values = [row[i] for i in pDNA_indices]
			
			# Check if any pDNA sample meets the minimum count threshold
			if any(val >= minCount for val in pDNA_values):
				return row
			else:
				return np.array([np.nan] * len(row), dtype=float)
		
		# Create filtered data
		filtered_data = np.zeros((self.mergedData.shape[0], self.mergedData.shape[1]), dtype=float)
		
		# Apply filtering row by row
		for i in range(self.mergedData.shape[0]):
			filtered_data[i] = rowEval_pDNA_any(self.mergedData[i], minCount, pDNA_indices)
		
		# Identify rows that are not all NaN (i.e., rows to keep)
		non_nan_rows = ~np.isnan(filtered_data).all(axis=1)
		
		# Remove NaN rows from filtered data
		self.countsFilter = filtered_data[non_nan_rows]
		
		# Remove corresponding rows from dataIDs
		self.dataIDs = self.dataIDs[non_nan_rows]
		
		# Print stats
		print(f"Rows kept after pDNA filtering (any): {non_nan_rows.sum()} out of {filtered_data.shape[0]} ({non_nan_rows.sum()/filtered_data.shape[0]*100:.1f}%)")
		print(f"Final filtered data shape: {self.countsFilter.shape}")
		print(f"Final dataIDs shape: {self.dataIDs.shape}")
	
	def BCsimulation(self):
		'''
		Function that looks at the variance across BC representation to determine cutoff.
		'''
		return []

	# def minBC(self, minVal):
	# 	'''
	# 	Removes elements that are represented by less than minVal barcodes in each condition.
	# 	'''
	# 	uniqueID = {'_'.join(x[0].split('_')[:-1]):[] for x in self.dataIDs} # unique element names without BC number as dictionary keys

	# 	# dataIDs needs to be a str array
	# 	dataIDs_char = np.array(self.dataIDs, dtype=str)

	# 	# Create a copy of the merged data to avoid modifying the original
	# 	filtered_data = np.zeros((self.countsFilter.shape[0], self.countsFilter.shape[1]))

	# 	# get indices of counts array for unique elements using the unique ID as the search substring
	# 	for ID in uniqueID.keys():
	# 		#uniqueID[ID] = np.where(np.char.find(dataIDs_char, ID) >= 0)[0]
	# 		indices = np.where(np.char.find(dataIDs_char, ID) >= 0)[0]
	# 		#indices = np.where(np.char.find(dataIDs_char, 'allMod') >= 0)[0]
	# 		subset = np.take(self.countsFilter, indices, axis = 0)
			
	# 		# loop through samples (dimension 1 of subsetted array)
	# 		for dim in range(subset.shape[1]):
	# 			#if np.isnan(subset[:,dim]).sum():
	# 			# check if number of barcodes with counts exceed the minimum criteria
	# 			if (subset[:,dim] > 0).sum() > minVal:
	# 				for ind,idx in zip(indices, range(subset.shape[0])):
	# 					filtered_data[ind,dim] = subset[idx,dim]
	# 					keep_ind.append(ind)
				# else:
				# 	for ind in indices:
				# 		filtered_data[ind,dim] = np.nan

	# 	self.BCrepFilter = filtered_data

	def minBC(self, minVal):
	    '''
	    For each unique element, checks if at least minVal barcode rows have any
	    counts (i.e. at least one non-zero value across conditions).
	    - If yes: keep only those rows (drop zero-count barcodes).
	    - If no:  drop all barcodes for that element entirely.
	    self.BCrepFilter and self.dataIDs are updated in sync.
	    '''
	    # Flatten dataIDs to 1-D string array regardless of shape (n,1) vs (n,)
	    dataIDs_char = np.array(
	        [x[0] if isinstance(x, (list, np.ndarray)) else x for x in self.dataIDs],
	        dtype=str
	    )

	    # Unique base names in original order (strip trailing _BC# token)
	    unique_elements = list(
	        dict.fromkeys('_'.join(s.split('_')[:-1]) for s in dataIDs_char)
	    )

	    keep_rows = np.zeros(len(dataIDs_char), dtype=bool)  # default: drop everything

	    for elem_id in unique_elements:
	        indices = np.where(np.char.find(dataIDs_char, elem_id) >= 0)[0]
	        if len(indices) == 0:
	            continue
	        # subset = self.countsFilter[indices]          # shape: (n_barcodes, n_conditions)
	        subset = self.mergedData[indices]

	        # Row passes if it has any count > 0 across all conditions
	        row_has_counts = (subset > 0).any(axis=1)    # boolean, length n_barcodes

	        if row_has_counts.sum() >= minVal:
	            # Keep only the rows with counts
	            keep_rows[indices[row_has_counts]] = True
	        # else: leave keep_rows[indices] = False → entire element is dropped

	    # self.BCrepFilter = self.countsFilter.astype(float)[keep_rows]
	    self.BCrepFilter = self.mergedData.astype(float)[keep_rows]
	    self.dataIDs     = self.dataIDs[keep_rows]

	    n_in  = len(dataIDs_char)
	    n_out = keep_rows.sum()
	    print(f"Rows kept after minBC filtering: {n_out} / {n_in} "
	          f"({n_out / n_in * 100:.1f}%)")
	    print(f"Final BCrepFilter shape: {self.BCrepFilter.shape}")
	    print(f"Final dataIDs shape:     {self.dataIDs.shape}")

	def loadMotifPositions(self, meta, motif=None, generate=False):
		'''
		The meta object is a file supplied with the following format: element ID\tmotif positions,
		where motif positions is a tuple (generated from Bio.SeqUtils) of 0-indexed motif positions.
		If this type of file does not yet exist, this function can be fed a fasta-like file (>ID\nsequence)
		to generate the meta object by setteing generate equal to true. 
		'''

		# Might want to keep the sequences in the future (extended by 1nt on each side) to get a PWM score for the postitional motifs.

		if generate == True:
			metaFile = np.loadtxt(meta, dtype=object)
			meta = np.array(['',''], dtype=object)
			for i in range(1, metaFile.shape[0], 2): # iterates on every line with sequence per fasta format
				res = SeqUtils.nt_search(str.upper(metaFile[i]), motif) # User-specified motif (Bio.SeqUtils accepts any IUPAC nucleotide)
				meta = np.vstack((meta, np.array([metaFile[i-1], res[1:]], dtype=object))) # vertically stack the array
			self.meta = meta[1:] # don't include empty index from initializing the array
			
		else:
			# self.meta = np.loadtxt(meta, dtype=object, sep = '\t')
			self.meta = pd.read_csv(meta, sep = '\t')

		return self.meta

	@staticmethod
	def motifWeights(pwm):
	
		def pwm_score(pwm, motif):
		# specific binding constant (Keq):
		# PWM score; S(b,i) = log2[F(b,i)/P(b)], where P(b) = 0.25 for each nucleotide (arbitrary choice for mouse)
		# F(b,i) -> frequency matrix from PWM; the PWM read in above is already in frequencies
			pb = 0.25
			#motif_iter = cycle(motif)
			score = []
			#pwm_cols = pd.Series(pwm.columns)
			for i in range(len(motif)):
				score.append(pwm.loc[i, motif[i]])
				#next(motif_iter)
			#print(sum(score))
			#return np.log2(sum(score)/(pb*len(motif)))
			return np.log(np.prod(score)/(pb**len(motif)))

		# These are the possible 7nt motifs that keep the core 5nt constant
		####################################################################################
		# Eventually, I'll want to add the perturbed motif either here or in a new function#
		####################################################################################
		# there's definitely a more eloquent way to do this, but I hard coded it for now
		motifs = np.array(([x for x in 'AAAGTTT'],
			[x for x in 'AAACTTT'],
			[x for x in 'GAAGTTT'],
			[x for x in 'AAAGTTA'],
			[x for x in 'GAAGTTA'],
			[x for x in 'GAACTTT'],
			[x for x in 'AAACTTA'],
			[x for x in 'GAACTTA'],
			[x for x in 'TAACTTA'],
			[x for x in 'TAACTTT'],
			[x for x in 'TAACTTG'],
			[x for x in 'TAACTTC'],
			[x for x in 'TAAGTTA'],
			[x for x in 'TAAGTTT'],
			[x for x in 'TAAGTTG'],
			[x for x in 'TAAGTTC'],
			[x for x in 'AAACTTC'],
			[x for x in 'AAACTTG'],
			[x for x in 'AAAGTTC'],
			[x for x in 'AAAGTTG'],
			[x for x in 'CAACTTA'],
			[x for x in 'CAACTTT'],
			[x for x in 'CAACTTG'],
			[x for x in 'CAACTTC'],
			[x for x in 'CAAGTTA'],
			[x for x in 'CAAGTTT'],
			[x for x in 'CAAGTTG'],
			[x for x in 'CAAGTTC'],
			[x for x in 'GAACTTG'],
			[x for x in 'GAAGTTG'],
			[x for x in 'GAAGTTC'],
			[x for x in 'AACGTTT'], # "top" strand perturbation
			[x for x in 'AAACGTT'],
			[x for x in 'GAACTTC'])) # "bottom" strand perturbation
		# need to make all variations of first and last nucleotide of the motif
		# with the perturbation, but for now (with Incucyte data on 1/17/25),
		# I just need the 7nt motif for the 7xMotif reporter

		weights = {}
		for i in motifs:
			weights[''.join(x for x in i)] = pwm_score(pwm, i)

		return weights

	# for now, this is a static method, but I might make it part of the class object in the future
	############################################################################################
	# the other option is to use the range of possible weights for minimization bounds for Keq #
	############################################################################################
	@staticmethod
	def defineWeights(pwmWeights, seqs, fasta=True):

		if fasta == True:
			# this assumes the reference seqeuences are in a fasta-like file
			ids = np.loadtxt(seqs, dtype = object)[0::2]
			seqs = np.loadtxt(seqs, dtype = object)[1::2]
			#seqs = seqs.reshape(seqs.shape[0], 1)
		else:
			# this is if you have a 2-column delimited file with name and sequence as the two columns in that order
			seqs = np.loadtxt(seqs, dtype = object)[:,1]
			#seqs = seqs.reshape(seqs.shape[0], 1)

		seqWeights = []
		for seq in seqs:
			tmp_weights = []
			for k,v in pwmWeights.items():
				res = SeqUtils.nt_search(str.upper(seq), k)
				if len(res) > 1:
					# don't add the sequence found from nt_search
					# just put positions (this is also how many 
					# instances of that motif occur)
					tmp_weights.append(res[1:] + [v])
			seqWeights.append(tmp_weights)

		# seqWeight ends up being a bad data structure after this (nested list of nested lists)
		seqWeightsDict = {}
		for weight, ID in zip(seqWeights, ids):
			# need to put the weights in the order that the motifs appear (i.e. position in the sequence),
			# which is the key in the value dictionary of seqWeightsDict
			# the last entry of weight iterator is the numerical weight and each entry
			# before that is the corresponding position it occurs in the sequence
			
			# the line below captures what I want, which is at least true for using the Incucyte WT and 
			# all mod where the weights are all the same
			# this may not be true for elements with variable motifs, wherein, the last line before 
			# returning the function object might be the dict I want
			seqWeightsDict[ID] = [[y for y in repeat(x[-1],len(x)-1)] for x in weight]

			#print(sorted({x[0]:[y for y in repeat(x[-1],len(x)-1)] for x in weight}))
			#seqWeightsDict[ID] = sorted({[y for y in repeat(x[-1],len(x)-1)] for x in weight}).items()
			# the line above works to generate lists of with the weight added as many times
			# as it appears, but I need to figure out if that's what I want returned
			#seqWeightsDict[ID] = sorted({[x[:-1]]*(len(x)-1) for x in weight}.items())
			
			# seqWeightsDict[ID] = sorted({x[:-1]:x[-1]*(len(x)-1) for x in weight}.items()) # OG line

		return seqWeightsDict

