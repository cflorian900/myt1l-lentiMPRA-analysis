import sys
import pandas as pd
from collections import defaultdict
import math
from scipy.stats import pearsonr
import matplotlib.pyplot as plt 
import seaborn as sns
from statistics import mean
import numpy as np
import warnings
warnings.filterwarnings("ignore")

def corrfunc(x, y, ax=None, **kws):
    """Plot the correlation coefficient in the top left hand corner of a plot."""
    r, _ = pearsonr(x, y)
    ax = ax or plt.gca()
    ax.annotate(f'r = {r:.2f}', xy=(.1, .9), size=15, xycoords=ax.transAxes)

def percent_difference(value1, value2):
	per_dif = (value1 - value2)/((value1 + value2)/2)*100
	return(per_dif)

def hamming_distance(motif_G, motif_C, test_seq): 
	
	match = 0
	match_G = 0
	match_C = 0

	if test_seq[3] == 'G' and len(test_seq) == 7:
		match_G += 1 #binary output for yes 
		for s1, s2 in zip(motif_G, test_seq): 
			if s1 == s2:   
				match += 1
	elif test_seq[3] == 'C' and len(test_seq) == 7:
		match_C += 1 #binary output for yes 
		for s1, s2 in zip(motif_C, test_seq): 
			if s1 == s2:   
				match += 1

	return(match, match_G, match_C) 

alt_map = {'':''}
complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'N': 'N'} 

def reverse_complement(sequence):    
    for k,v in alt_map.items():
        sequence = sequence.replace(k,v)
    bases = list(sequence) 
    #print(bases)
    bases = reversed([complement.get(base,base) for base in bases])
    bases = ''.join(bases)
    for k,v in alt_map.items():
        bases = bases.replace(v,k)
    return bases

#Nearest Ensembl changed to ensembl_gene_id in csv for cut and run data
columns = ('PeakID', 'Chr', 'Start', 'End', 'Strand','Peak Score', 'Focus Ratio/Region Size', 
'Annotation', 'Detailed Annotation', 'Distance to TSS', 'Nearest PromoterID', 
'Entrez ID', 'Nearest Unigene', 'Nearest Refseq', 'ensembl_gene_id', 'Gene Name', 
'Gene Alias', 'Gene Description', 'Gene Type')
#, 'ensembl_gene_id', 'external_gene_name', 'gene_biotype', 'logFC.genotypeHet', 'logFC.genotypeHom', 'logCPM', 'LR', 'PValue', 'FDR')
data = pd.read_csv(sys.argv[1], usecols=columns, index_col='ensembl_gene_id')
#print(data.head(10))

columns2 = ('ensembl_gene_id', 'external_gene_name', 'gene_biotype', 'logFC', 'logCPM', 'LR', 'PValue', 'FDR')
data2 = pd.read_csv(sys.argv[2], usecols=columns2, index_col='ensembl_gene_id')

cat_data = pd.merge(data, data2, on="ensembl_gene_id")
del data
del data2
cat_data = cat_data.reset_index()

mod_data = pd.DataFrame(columns=columns)

#filter data frame for rows (ChIP peaks) that correspond to promoters
for i in range(len(cat_data['Annotation'])):
	data_list = []
	if cat_data.loc[i, 'Annotation'][:8] == 'promoter':
		mod_data = mod_data.append(cat_data.loc[i]) #ignore_index=True) #commented out 'ignore_index=True' for combining part below but may need to add it back in the future for creating bed file
#print(mod_data.head(15))
del cat_data

mod_data.drop(columns=['Peak Score', 'Focus Ratio/Region Size', 'Detailed Annotation', 'Nearest Unigene', 'Nearest Refseq','Gene Alias', 'Gene Description', 'Gene Type', 'external_gene_name', 'gene_biotype', 'LR', 'PValue', 'FDR'])
#mod_data.to_csv('mod_Jiayang_data.csv', index=False)
mod_data = mod_data.sort_values(by=['Start'] ,axis=0)
#combine counts for regions within the same promoter
bed_dict = mod_data.to_dict('index')

#print(len(bed_dict))


#not really sure if defaultdict() is needed below but the total number of entries in mod_bed_dict differs by 1 if normal dict assignment is used (i.e., {}) 
#the method below assigns key from bed_dict to temp_mod_bed_dict during first iteration and this key is
#stored as a new variable (i.e., temp_key) to be able to look back for purposes of finding multiple gene entries
#the output dictionary has 'Start' of first entry for that gene and 'End' from last entry of that gene
mod_bed_dict = defaultdict(dict)
temp_key = int()
for k,v in bed_dict.items():
	temp_mod_bed_dict = defaultdict(dict)
	temp_mod_bed_dict[k] = []
	try:
		for v1 in v.items():
			if v['Gene Name'] in mod_bed_dict[temp_key]['Gene Name']:
				mod_bed_dict[temp_key]['End'] = v['End']
			else:
				temp_mod_bed_dict[k] = v
				mod_bed_dict.update(temp_mod_bed_dict)
				temp_key = k
			break
	except KeyError:
		temp_mod_bed_dict[k] = v
		mod_bed_dict.update(temp_mod_bed_dict)
		temp_key = k

#print(len(mod_bed_dict))
#df = pd.DataFrame.from_dict(mod_bed_dict, orient='index')
#df.to_csv('mod_bed_dict.csv', index=False)


#count number of promoters found in dataframe
#print(len(mod_data))
count_df = mod_data.drop_duplicates('Annotation')
del mod_data
print("There are ", len(count_df), " unique promoters.")

#parse bed portion of dataframe to .bed formatted file for ChIP peaks
#bed_df = mod_data.iloc[:, 1:5]
#bed_df.to_csv('adult_pfc_bed_df.bed', sep='\t', header=False, index=False)

mod_bed_df = pd.DataFrame.from_dict(mod_bed_dict, orient='index')

#find locations in data frame for targets with an RNA-seq FDR of less than 0.05
#loc_list = []
#for i in range(len(mod_bed_df['FDR'])):
#	if mod_bed_df['FDR'][i] <= 0.05:
#		loc_list.append(i)
#print(loc_list)
#print(mod_bed_df.head())
#this includes control and experimental groups for MEF RNA-seq; iloc[:, 1:5] for bed file
#mod_bed_df = mod_bed_df.iloc[:, 1:5]
#use next line if you want to remove NaN associated with RNA-seq entries
#mod_bed_df = mod_bed_df.dropna(axis=0)
#mod_bed_df.to_csv('adult_pfc_bed_df.bed', sep='\t', header=False, index=False)
#print('bed file generated')

#convert ChIP peaks bed into fasta using mm10
#bedtools getfasta -fi mm10.fa -bed mod_bed_df.bed -fo mod_bed.fa

#count how many AAGTT and AACTT (for reverse strand) motifs are found in each sequence
#if I wanted to look at the effect of motif orientation, this is the spot to parse that 
#but all counts are currently being entered into the same list (12/17/21)

bed = np.loadtxt('adult_pfc_bed_df.fa', dtype=object)

count_list = []
ets_count_list = []
#distance_dict = {}
instance_list = []
ets_instance_list = []
position_list = []
ets_position_list = []
#instance_dict = {}
line_counter_list = []
ets_line_counter_list = []
rna_seq_list = [] 
#rna_seq_list2 = []
#seq_list = []
seq_dict = {}
ets_seq_dict = {}
#the code below should be reviewed becuase I don't think the correct genomic coordinates are being associated with the right sequences
counter = 0
#counter2 =0
#counter3 = 0

#need to add in iterator to change 'line' in loop below and add fpkm values to temp_distance_dict
#or make them lists to add to a dataframe created from temp_distance_dict
#will then need to do repeat the log2FC loop for that data frame as well
len_test_list = []
#print('the length of the fpkm columns are ',len(mod_bed_df['MEFs_rtTA_FPKM']), len(mod_bed_df['MEFs+Myt1l_48hrs_FPKM']))
#for i1,i2,i3 in zip(bed, mod_bed_df['MEFs_rtTA_FPKM'], mod_bed_df['MEFs+Myt1l_48hrs_FPKM']):
line_list = []
ets_line_list = []

for line in bed:
	counter+=1
	line = line.rstrip() + 'XXXXX'
	if line.startswith('>'):
		temp_dict = {}
		#seq_ID = i1
		seq_ID = line
		temp_dict[seq_ID] = str()
	elif not line.startswith('>') and 'AAGTT' in line or 'AACTT' in line:
		line_list.append(line)
		temp_dict[seq_ID] += line
		seq_dict.update(temp_dict)
		count_list.append(line.count('AAGTT') + line.count('AACTT'))
	#elif 'AAGTT' not in line and '>' not in line and 'AACTT' not in line:
		#count_list.append(0)
	else:
		count_list.append(0)

	if line.startswith('>'):
		ets_temp_dict = {}
		#seq_ID = i1
		seq_ID = line
		ets_temp_dict[seq_ID] = str()
	if not line.startswith('>') and 'CGGAAG' in line or 'CTTCCG' in line:
		ets_line_list.append(line)
		ets_temp_dict[seq_ID] += line
		ets_seq_dict.update(temp_dict)
		ets_count_list.append(line.count('CGGAAG') + line.count('CTTCCG'))
	elif 'CGGAAG' not in line and '>' not in line and 'CTTCCG' not in line:
		ets_count_list.append(0)

line_counter = 0
for i1,i2 in zip(line_list, mod_bed_df['logFC']):
	instance_counter = 1
	ets_instance_counter = 1
	line_counter += 1
	#if 'AAGTT' in line or 'AACTT' in i1:
	#	count_list.append(line.count('AAGTT') + line.count('AACTT'))
	#else:
	#	count_list.append(0)
	for i in range(len(i1)): #remember to change index slice if changing motif size
		if i1[i:i+5] == 'AAGTT' or i1[i:i+5] == 'AACTT':
			instance_list.append(instance_counter)
			position_list.append(i)
			line_counter_list.append(line_counter)
			rna_seq_list.append(i2)
			#rna_seq_list2.append(i3)
			instance_counter += 1
		if i1[i:i+6] == 'CGGAAG' or i1[i:i+6] == 'CTTCCG':
			ets_instance_list.append(ets_instance_counter)
			ets_position_list.append(i)
			ets_line_counter_list.append(line_counter)
			#rna_seq_list.append(i2)
			#rna_seq_list2.append(i3)
			ets_instance_counter += 1

#this loop is to test if myt1l and ets motifs overlap
myt1l_count = 0
ets_count = 0
overlap_count = 0
for i in line_list:
	for c in range(len(i)): 
		if i[c:c+5] == 'AAGTT':
			myt1l_count += 1
		if i[c:c+5] == 'CGGAA':
			ets_count += 1
		if i[c:c+8] == 'CGGAAGTT':
			overlap_count += 1
print('myt1l_count:',myt1l_count)
print('ets_count:',ets_count)
print('overlap_count:',overlap_count)
#there are some that overlap; maybe something to look into at a later date (4.6.22)

#couldn't get the length of ic_arr and mod_bed_df to match up for some reason when using subprocess
#therefore, other script was just pasted here 
#first set of functions is without using reverse complement
'''def information_content_expanded(i,seq):

	add_ic = 0
	if seq[i-1] == 'A':
		add_ic += pwm['A'][0]
	elif seq[i-1] == 'C':
		add_ic += pwm['C'][0]
	elif seq[i-1] == 'G':
		add_ic += pwm['G'][0]
	elif seq[i-1] == 'T':
		add_ic += pwm['T'][0]
	if seq[i+6] == 'A':
		add_ic += pwm['A'][6]
	elif seq[i+6] == 'C':
		add_ic += pwm['C'][6]
	elif seq[i+6] == 'G':
		add_ic += pwm['G'][6]
	elif seq[i+6] == 'T':
		add_ic += pwm['T'][6]

	return add_ic

def information_content(core_ic_G,core_ic_C,pwm,seq):

	ic = 0
	for i in range(1, len(seq)-6):
		if seq[i:i+5] == 'AAGTT':
			ic += (core_ic_G + information_content_expanded(i,seq))
		elif seq[i:i+5] == 'AACTT':
			ic += (core_ic_C + information_content_expanded(i,seq))
	
	return ic'''

#the two functions below are for using reverse complement
def information_content_expanded(pwm,i,seq):
	
	#middle_nt = str()
	ic = 0
	if seq[i-1] == 'A':
		ic += pwm['A'][0]
	elif seq[i-1] == 'C':
		ic += pwm['C'][0]
	elif seq[i-1] == 'G':
		ic += pwm['G'][0]
	elif seq[i-1] == 'T':
		ic += pwm['T'][0]
	if seq[i+6] == 'A':
		ic += pwm['A'][6]
	elif seq[i+6] == 'C':
		ic += pwm['C'][6]
	elif seq[i+6] == 'G':
		ic += pwm['G'][6]
	elif seq[i+6] == 'T':
		ic += pwm['T'][6]
	
	return ic

def information_content(core_ic_G,pwm,seq):

	ic = 0
	rev_seq = reverse_complement(seq)
	for i1,i2 in zip(range(1, len(seq)-6), range(1, len(rev_seq)-6)):
		if seq[i1:i1+5] == 'AAGTT':
			ic += (core_ic_G + information_content_expanded(pwm,i1,seq))
		elif rev_seq[i2:i2+5] == 'AACTT':
			ic += (core_ic_G + information_content_expanded(pwm,i2,seq))
		#elif rev_seq[i:i+5] == 'AACTT':
			#ic += (core_ic_C + information_content_expanded(pwm,i,seq))
	
	return ic

##############################################################
#IC for MYT1L
#PWM: column 1 = A, column 2 = C, column 3 = G, column 4 = T
#read in PWM
pwm = np.loadtxt(sys.argv[3], dtype=[('A', 'float'),('C', 'float'),('G', 'float'),('T', 'float')]) 
#print(pwm)

#pwm_core_G = [pwm['A'][1], pwm['A'][2], pwm['G'][3], pwm['T'][4], pwm['T'][5]]
#pre-define ic of core motif with either C or G in middle position
core_ic_G = sum([pwm['A'][1], pwm['A'][2], pwm['G'][3], pwm['T'][4], pwm['T'][5]])
print(core_ic_G)
#core_ic_C = sum([pwm['A'][1], pwm['A'][2], pwm['C'][3], pwm['T'][4], pwm['T'][5]])
#print(core_ic_C)

#read in fasta
#fasta = np.loadtxt(sys.argv[2], dtype=object) 

ic_arr = np.array([], dtype='float')
#for seq in fasta:
for seq in bed:
	if seq.startswith('>'):
		pass
	#first else: statement is for use WITHOUT reverse complement
	#else:
	#	total_ic = information_content(core_ic_G,core_ic_C,pwm,seq)
	#	ic_arr = np.append(ic_arr, total_ic)
	#second else: statement is for use WITH reverse complement
	else: 
		total_ic_1 = information_content(core_ic_G,pwm,seq)
		total_ic_2 = information_content(core_ic_G,pwm,reverse_complement(seq))
		ic_arr = np.append(ic_arr, (total_ic_1 + total_ic_2))

print('MYT1L ic_arr.shape:',ic_arr.shape)

#detect outliers
#gt5000 = (ic_arr > 5000).sum()
#print('There are',gt5000,'promoter with an IC > 5000')
#remove outliers; can't do this because it make the array 4 elements too short to add to dataframe in other script
#need to remove the outliers in other script
#ic_arr = ic_arr[ic_arr <= 5000]

#histogram of information content
n_points = len(ic_arr)    
n_bins = 20
n, bins, patches = plt.hist(ic_arr[ic_arr <= 1000], n_bins, facecolor='blue', alpha=.8)   
#plt.xticks(range(11))
plt.xlabel('Promoter') 
plt.ylabel('IC')  
plt.title('Information Content (less than 1000)') 
plt.savefig('information_content.png')
plt.clf()

print('The median IC is ',np.median(ic_arr))
print('The mean IC is ',np.mean(ic_arr))
print('The maximum IC is ',np.max(ic_arr), ', and the minimum is',np.min(ic_arr))

log_ic_arr = [math.log(x) for x in ic_arr if x > 0]
n_points = len(log_ic_arr)    
n_bins = 20
n, bins, patches = plt.hist(log_ic_arr, n_bins, facecolor='blue', alpha=.8)   
plt.xticks(range(11))
plt.xlabel('Promoter') 
plt.ylabel('IC')  
plt.title('Information Content') 
plt.savefig('log10_information_content.png')
plt.clf()

print('The median log10IC is ',np.median(log_ic_arr))
print('The mean log10IC is ',np.mean(log_ic_arr))
print('The maximum log10IC is ',np.max(log_ic_arr), ', and the minimum is',np.min(ic_arr))


######################################################################################
def ets_information_content_expanded(pwm,seq):

	add_ic = 0
	#need to think of a more concise way to do this; list comprehension?
	#add_ic += sum([x for x in ])
	for c in range(2):
		if seq[c] == 'A':
			add_ic += pwm['A'][c]
		elif seq[c] == 'C':
			add_ic += pwm['C'][c]
		elif seq[c] == 'G':
			add_ic += pwm['G'][c]
		elif seq[c] == 'T':
			add_ic += pwm['T'][c]
	for c in range(8,10):
		if seq[c] == 'A':
			add_ic += pwm['A'][c]
		elif seq[c] == 'C':
			add_ic += pwm['C'][c]
		elif seq[c] == 'G':
			add_ic += pwm['G'][c]
		elif seq[c] == 'T':
			add_ic += pwm['T'][c]

	return add_ic

def ets_information_content(core_ets_motif,pwm,seq):

	ic = 0
	for i in range(1, len(seq)-10):
		#rev_comp_seq = reverse_complement(seq)
		if seq[i+2:i+8] == 'CGGAAG':
			ic += (core_ets_motif + ets_information_content_expanded(pwm,seq[i:i+10]))
		#need to use reverse complement here
		#might need to make a reverse complement PWM before using this; work on it later
		#elif rev_comp_seq[i+3:i+6] == 'TTCC':
			#ic += (core_ic_C + ets_information_content_expanded(i,seq))
	
	return ic

#IC for ETS TF's
ets_pwm = np.loadtxt(sys.argv[4], dtype=[('A', 'float'),('C', 'float'),('G', 'float'),('T', 'float')]) 
#print(pwm)

#pwm_core_G = [pwm['A'][1], pwm['A'][2], pwm['G'][3], pwm['T'][4], pwm['T'][5]]
#pre-define ic of core motif with either C or G in middle position
core_ets_motif = sum([ets_pwm['C'][3], ets_pwm['G'][4], ets_pwm['G'][5], ets_pwm['A'][6], ets_pwm['A'][7], ets_pwm['G'][8]])
#print(core_ets_motif)

ets_ic_arr = np.array([], dtype='float')
#for seq in fasta:
for seq in bed:
	if seq.startswith('>'):
		pass
	#first else: is for use without reverse comlement
	#else:
	#	ets_total_ic = ets_information_content(core_ets_motif,ets_pwm,seq)
	#	ets_ic_arr = np.append(ets_ic_arr, ets_total_ic)
	else: 
		ets_total_ic_1 = ets_information_content(core_ets_motif,ets_pwm,seq)
		ets_total_ic_2 = ets_information_content(core_ets_motif,ets_pwm,reverse_complement(seq))
		ets_ic_arr = np.append(ets_ic_arr, (ets_total_ic_1 + ets_total_ic_2))

print('ets_ic_arr.shape:',ets_ic_arr.shape)


######################################################################################
def sp1_information_content_expanded(pwm,seq):

	add_ic = 0
	#need to think of a more concise way to do this; list comprehension?
	#add_ic += sum([x for x in ])
	for c in range(3):
		if seq[c] == 'A':
			add_ic += pwm['A'][c]
		elif seq[c] == 'C':
			add_ic += pwm['C'][c]
		elif seq[c] == 'G':
			add_ic += pwm['G'][c]
		elif seq[c] == 'T':
			add_ic += pwm['T'][c]
	for c in range(9,12):
		if seq[c] == 'A':
			add_ic += pwm['A'][c]
		elif seq[c] == 'C':
			add_ic += pwm['C'][c]
		elif seq[c] == 'G':
			add_ic += pwm['G'][c]
		elif seq[c] == 'T':
			add_ic += pwm['T'][c]

	return add_ic

def sp1_information_content(core_sp1_motif,pwm,seq):

	ic = 0
	for i in range(1, len(seq)-12):
		#rev_comp_seq = reverse_complement(seq)
		if seq[i+4:i+9] == 'CCGCC':
			ic += (core_sp1_motif + sp1_information_content_expanded(pwm,seq[i:i+12]))
		#need to use reverse complement here
		#might need to make a reverse complement PWM before using this; work on it later
		#elif rev_comp_seq[i+3:i+6] == 'TTCC':
			#ic += (core_ic_C + sp1_information_content_expanded(i,seq))
	
	return ic

#IC for sp1 TF's
sp1_pwm = np.loadtxt(sys.argv[5], dtype=[('A', 'float'),('C', 'float'),('G', 'float'),('T', 'float')]) 
#print(pwm)

#pwm_core_G = [pwm['A'][1], pwm['A'][2], pwm['G'][3], pwm['T'][4], pwm['T'][5]]
#pre-define ic of core motif with either C or G in middle position
core_sp1_motif = sum([sp1_pwm['G'][4], sp1_pwm['G'][5], sp1_pwm['A'][6], sp1_pwm['A'][7], sp1_pwm['A'][8]])
#print(core_sp1_motif)

sp1_ic_arr = np.array([], dtype='float')
#for seq in fasta:
for seq in bed:
	if seq.startswith('>'):
		pass
	#first else: is for use without reverse comlement
	#else:
	#	sp1_total_ic = sp1_information_content(core_sp1_motif,sp1_pwm,seq)
	#	sp1_ic_arr = np.append(sp1_ic_arr, sp1_total_ic)
	else: 
		sp1_total_ic_1 = sp1_information_content(core_sp1_motif,sp1_pwm,seq)
		sp1_total_ic_2 = sp1_information_content(core_sp1_motif,sp1_pwm,reverse_complement(seq))
		sp1_ic_arr = np.append(sp1_ic_arr, (sp1_total_ic_1 + sp1_total_ic_2))

print('sp1_ic_arr.shape:',sp1_ic_arr.shape)

######################################################################################
mod_bed_df['motif_count'] = count_list
mod_bed_df['ets_motif_count'] = ets_count_list

instance_position_line_seq_df = pd.DataFrame()
instance_position_line_seq_df['instance'] = instance_list
instance_position_line_seq_df['position'] = position_list
instance_position_line_seq_df['line'] = line_counter_list
instance_position_line_seq_df['logFC'] = rna_seq_list
#instance_position_line_seq_df['logFC_genotypeHom'] = rna_seq_list2

#instance_position_line_seq_df.to_csv('instance_position_line_seq_df.csv', index=False)
#the three lines below should remove rows that have 'line' instances of less than or equal to (.le()) and greater than (.gt()) conditional value in loc expression
v = instance_position_line_seq_df.line.value_counts()
mod_distance_df = instance_position_line_seq_df[instance_position_line_seq_df.line.isin(v.index[v.le(6)])]
mod_distance_df = mod_distance_df[mod_distance_df.line.isin(v.index[v.gt(1)])]
print('length of mod_distance_df:',len(mod_distance_df))
#mod_distance_df.to_csv('mod_distance_df.csv', index=False)
mod_distance_df_dict = mod_distance_df.to_dict('index')

#check if/how many motifs are within 11nt of each other
#after a quick glance of printing check_dist_dict, there 
#are some motifs that are within 11nt of each other; need to count how many
#appears to be less than 1% ... ?
check_dist_line = []
for i in mod_distance_df['line']:
	if i not in check_dist_line:
		check_dist_line.append(i)
check_dist_dict = {}
for i in check_dist_line:
	check_dist_dict[i] = []
	for line, pos in zip(mod_distance_df['line'], mod_distance_df['position']):
		if line == i:
			check_dist_dict[i].append(pos)
		#check_dist_dict[i].append(mod_distance_df.loc[mod_distance_df['line'] == i, 'position'].loc[0])

#twist_list is to determine how much helical turn is between motifs in promoters with more than one motif
#will use 10nt to be considered as 1 turn of a DNA helix
twist_list = []
for k,v in check_dist_dict.items():
	#print(v)
	x = [(v[val]-v[val-1])/10 for val in range(1,len(v))]
	#print(x)
	twist_list.append(x)
remainder_list = []
zero_remainder_list = []
for i in twist_list:
	for l in range(len(i)):
		if i[l]%1 != 0:
			remainder_list.append(i[l]%1)
		elif i[l]%1 == 0:
			zero_remainder_list.append(i[l]%1)
print('length of twist_list:',len(twist_list))
#######################################################################
#can probably comment this part out if I want it to run faster
#loop below counts how many promoters have motifs on same groove (total_same_counter)
#and counts motifs on different grooves (total_diff_counter)
#after running this, it looks like most spacings are "random" and not strictly
#full or half turns or a combination of the two
#will need to parse out each group (group by motif count) to see if there is a relationship
#between motif counts and the arrangement of motifs
total_same_counter = 0
total_diff_counter = 0
total_half_turn_counter = 0
strict_total_same_counter = 0
strict_total_diff_counter = 0
strict_total_half_turn_counter = 0
half_full_mix = 0 #this counts mixtures of full and half turns up to 6 motifs; can separate this into groups defined by motif count
strict_half_full_mix = 0
#first_space_full is for checking if fisrt motif spacing is a full turn
#and first_space_half is for half turn
first_space_full = 0
first_space_half = 0
same_plus_half_count = 0
for i in twist_list:
	x = [x%1 for x in i]
	x_len = len(x)
	#same_counter = 0
	#diff_counter = 0
	#half_turn_counter = 0
	strict_same_counter = 0
	strict_diff_counter = 0
	strict_half_turn_counter = 0
	if x[0] == 0.0:
		first_space_full += 1
	elif x[0] == 0.5:
		first_space_half += 1
	same_plus_half = 0 #this should be same value as len(x_len) if only full and half turns
	for c in x:
		if c == 0.0:
			strict_same_counter += 1
			same_plus_half += 1
		elif c == 0.5:
			strict_half_turn_counter += 1
			same_plus_half += 1
		else: #elif c != 0.5 or c != 0:
			strict_diff_counter += 1
		#if c == 0 or c == 0.1:
		#	c += 1
		#if 0.9 <= c <= 1.1:
		#	same_counter += 1
		#elif 0.4 <= c <= 0.6:
		#	half_turn_counter += 1
		#else:
		#	diff_counter += 1
	if x_len == same_plus_half:
		same_plus_half_count += 1
	if strict_same_counter == x_len:
		strict_total_same_counter += 1
	elif strict_half_turn_counter == x_len:
		strict_total_half_turn_counter += 1
	elif strict_same_counter == strict_half_turn_counter and strict_same_counter+strict_half_turn_counter == x_len:
		strict_half_full_mix += 1
	elif strict_same_counter+1 == strict_half_turn_counter and strict_same_counter+strict_half_turn_counter == x_len: 
		strict_half_full_mix += 1
	elif strict_same_counter-1 == strict_half_turn_counter and strict_same_counter+strict_half_turn_counter == x_len:
		strict_half_full_mix += 1
		#call function here to parse out into groups
	else:
		strict_total_diff_counter += 1
	#if same_counter == x_len:
	#	total_same_counter += 1
	#elif half_turn_counter == x_len:
	#	total_half_turn_counter += 1
	#elif same_counter == half_turn_counter or same_counter+1 == half_turn_counter or same_counter-1 == half_turn_counter:
	#	half_full_mix += 1
	#else:
	#	total_diff_counter += 1

#print('total_same_counter:',total_same_counter)
#print('total_diff_counter:',total_diff_counter)
#print('total_half_turn_counter:',total_half_turn_counter)
#print('half_full_mix:',half_full_mix)
print('strict_total_same_counter:',strict_total_same_counter)
print('strict_total_diff_counter:',strict_total_diff_counter)
print('strict_total_half_turn_counter:',strict_total_half_turn_counter)
print('strict_half_full_mix:',strict_half_full_mix)
print('first_space_full:',first_space_full)
print('first_space_half:',first_space_half)
print('same_plus_half_count:',same_plus_half_count)

delta_dist = []
#this is super hard coded and should probably think of a better method; this was just easy at the time
#delta_dist is a list of nt distances between motifs that are <= 11
for k,v in check_dist_dict.items():
	#for i in range(len(v)):
	if len(v) == 2:
		dist = v[1] - v[0]
		if dist < 12:
			delta_dist.append(dist)
	elif len(v) == 3:
		dist1 = v[1] - v[0]
		if dist1 < 12:
			delta_dist.append(dist1)
		dist2 = v[2] - v[1]
		if dist2 < 12:
			delta_dist.append(dist2)
	elif len(v) == 4:
		dist1 = v[1] - v[0]
		if dist1 < 12:
			delta_dist.append(dist1)
		dist2 = v[2] - v[1]
		if dist2 < 12:
			delta_dist.append(dist2)
		dist3 = v[3] - v[2]
		if dist3 < 12:
			delta_dist.append(dist3)
	elif len(v) == 5:
		dist1 = v[1] - v[0]
		if dist1 < 12:
			delta_dist.append(dist1)
		dist2 = v[2] - v[1]
		if dist2 < 12:
			delta_dist.append(dist2)
		dist3 = v[3] - v[2]
		if dist3 < 12:
			delta_dist.append(dist3)
		dist4 = v[4] - v[3]
		if dist4 < 12:
			delta_dist.append(dist4)
	elif len(v) == 6:
		dist1 = v[1] - v[0]
		if dist1 < 12:
			delta_dist.append(dist1)
		dist2 = v[2] - v[1]
		if dist2 < 12:
			delta_dist.append(dist2)
		dist3 = v[3] - v[2]
		if dist3 < 12:
			delta_dist.append(dist3)
		dist4 = v[4] - v[3]
		if dist4 < 12:
			delta_dist.append(dist4)
		dist5 = v[5] - v[4]
		if dist5 < 12:
			delta_dist.append(dist5)

print('delta_dist:',len(delta_dist))
#######################################################



distance_dict = {}
temp_distance_dict = {} #place holder for key and distance values to replace in distance_dict
seq_conversion_list = []
#the loop below doesn't exactly incorporate the fpkm values for promoters with several instances
#the current one in the dictionary is simply replaced by the new fpkm values 
#for v1,v2,v3,v4 in zip(instance_list, position_list, line_counter_list, rna_seq_list):
for v1,v2,v3,v4 in zip(mod_distance_df['instance'], mod_distance_df['position'], mod_distance_df['line'], mod_distance_df['logFC']):
	if v3 not in distance_dict.keys():
		#print(math.log(float(v4[1])/float(v4[0]), 2))
		try:
			distance_dict[v3] = [v1,v2,v4]
			temp_distance_dict[v3] = []
			#print(distance_dict[v3])
		except:
			distance_dict[v3] = [v1,v2,0]
			temp_distance_dict[v3] = []
			#print('first exception successful', distance_dict[v3])
	elif v3 in distance_dict.keys() and v1 == 2: #len(distance_dict[v3]) == 3:
		#print('first elif true')
		try:
			temp_distance_dict[v3].append(abs(distance_dict[v3][1]-v2))
			temp_distance_dict[v3].append(v4)
			distance_dict[v3].append(v1)
			distance_dict[v3].append(v2)
			distance_dict[v3].append(v4)
		except:
			#temp_distance_dict[v3].append(abs(distance_dict[v3][1]-v2))
			temp_distance_dict[v3].append(0)
			distance_dict[v3].append(v1)
			distance_dict[v3].append(v2)
			distance_dict[v3].append(0)
	elif v3 in distance_dict.keys() and v1 == 3: #len(distance_dict[v3]) == 6:# > 3 and len(distance_dict[v3]) < 6:
		try:
			temp_distance_dict[v3].append(abs(distance_dict[v3][4]-v2))
			temp_distance_dict[v3].append(v4)
			distance_dict[v3].append(v1)
			distance_dict[v3].append(v2)
			distance_dict[v3].append(v4)
		except:
			#temp_distance_dict[v3].append(abs(distance_dict[v3][4]-v2))
			temp_distance_dict[v3].append(0)
			distance_dict[v3].append(v1)
			distance_dict[v3].append(v2)
			distance_dict[v3].append(0)
	elif v3 in distance_dict.keys() and v1 == 4: #len(distance_dict[v3]) == 9:# > 5 and len(distance_dict[v3]) < 8:
		try:
			temp_distance_dict[v3].append(abs(distance_dict[v3][7]-v2))
			temp_distance_dict[v3].append(v4)
			distance_dict[v3].append(v1)
			distance_dict[v3].append(v2)
			distance_dict[v3].append(v4)
		except:
			#temp_distance_dict[v3].append(abs(distance_dict[v3][7]-v2))
			temp_distance_dict[v3].append(0)
			distance_dict[v3].append(v1)
			distance_dict[v3].append(v2)
			distance_dict[v3].append(0)
	elif v3 in distance_dict.keys() and v1 == 5:# len(distance_dict[v3]) == 12:# > 7 and len(distance_dict[v3]) < 10:
		try:
			temp_distance_dict[v3].append(abs(distance_dict[v3][10]-v2))
			temp_distance_dict[v3].append(v4)
			distance_dict[v3].append(v1)
			distance_dict[v3].append(v2)
			distance_dict[v3].append(v4)
		except:
			#temp_distance_dict[v3].append(abs(distance_dict[v3][10]-v2))
			temp_distance_dict[v3].append(0)
			distance_dict[v3].append(v1)
			distance_dict[v3].append(v2)
			distance_dict[v3].append(0)
	elif v3 in distance_dict.keys() and v1 == 6: #len(distance_dict[v3]) == 15:# > 9 and len(distance_dict[v3]) < 12:
		try:
			temp_distance_dict[v3].append(abs(distance_dict[v3][13]-v2))
			temp_distance_dict[v3].append(v4)
			distance_dict[v3].append(v1)
			distance_dict[v3].append(v2)
			distance_dict[v3].append(v4)
		except:
			#temp_distance_dict[v3].append(abs(distance_dict[v3][13]-v2))
			temp_distance_dict[v3].append(0)
			distance_dict[v3].append(v1)
			distance_dict[v3].append(v2)
			distance_dict[v3].append(0)


#get instance values from distance_dict
add_count_to_distance_df = []
for k,v in distance_dict.items():
	#if len(v) == 3:
	#	add_count_to_distance_df.append(v[0])
	if len(v) == 6:
		add_count_to_distance_df.append(v[3])
	if len(v) == 9:
		add_count_to_distance_df.append(v[6])
	if len(v) == 12:
		add_count_to_distance_df.append(v[9])
	if len(v) == 15:
		add_count_to_distance_df.append(v[12])
	if len(v) == 18:
		add_count_to_distance_df.append(v[15])

mean_list = []
span_list = []
logFC = []
#logFC_genotypeHom = []
for k in temp_distance_dict.keys():
	x = temp_distance_dict[k][::3]
	#print(temp_distance_dict[k])
	#print(x)
	mean_list.append(mean(x))
	span_list.append(abs(x[-1] - x[0]))
	logFC.append(temp_distance_dict[k][1])
	#logFC_genotypeHom.append(temp_distance_dict[k][2])
	#if x[0] > x[-1]:
	#	print(temp_distance_dict[k])

#the final_distance_df contains only promoters with > 0 motifs
final_distance_df = pd.DataFrame()
final_distance_df['mean'] = mean_list
final_distance_df['span'] = span_list
final_distance_df['logFC'] = logFC
#final_distance_df['logFC_genotypeHom'] = logFC_genotypeHom
final_distance_df['twist_list'] = twist_list

#the final_distance_df_2 contains only promoters with more than one motif
final_distance_df_2 = final_distance_df
final_distance_df_2['count'] = add_count_to_distance_df
final_distance_df_2 = final_distance_df_2[final_distance_df_2['span'] >= -1000] #removes one outlier, not sure how it was included 
final_distance_df_2 = final_distance_df_2[final_distance_df_2['mean'] < 1000]
final_distance_df_2.to_csv('distance_df_2.csv', index=False)

holder = mod_bed_df.motif_count.value_counts()
temp_mod_bed_df = mod_bed_df[mod_bed_df.motif_count.isin(holder.index[holder.lt(2)])]

final_mod_bed_df = pd.DataFrame()
zero_list = []
for i in range(len(temp_mod_bed_df['logFC'])):
	zero_list.append(0)
final_mod_bed_df['mean'] = zero_list
final_mod_bed_df['span'] = zero_list
final_mod_bed_df['logFC'] = temp_mod_bed_df['logFC']
#final_mod_bed_df['logFC_genotypeHom'] = temp_mod_bed_df['logFC_genotypeHom']

final_distance_df.append(final_mod_bed_df, ignore_index=True)
#final_distance_df.loc[len(final_distance_df.index)] = [[v1,v2,v3] for v1,v2,v2 in zip(final_mod_bed_df['mean'], final_mod_bed_df['span'], final_mod_bed_df['log2FC'])]
final_distance_df = final_distance_df[final_distance_df['span'] >= -1000] #removes one outlier, not sure how it was included 
final_distance_df = final_distance_df[final_distance_df['mean'] < 1000]
final_distance_df.to_csv('distance_df.csv', index=False)
# Create an instance of the PairGrid class.
#grid = sns.PairGrid(data=final_distance_df, vars=['logFC_genotypeHet', 'logFC_genotypeHom', 'mean', 'span' ])

# Map a scatter plot to the lower triangle
#grid = grid.map_lower(plt.scatter, color = 'darkred')
#grid = grid.map_upper(corrfunc)
# Map a histogram to the diagonal
#grid = grid.map_diag(plt.hist, bins = 100, color = 'darkred', edgecolor = 'k')

# Map a density plot to the upper triangle
#grid = grid.map_upper(sns.kdeplot, cmap = 'Reds')#corrfunc) #sns.kdeplot, cmap = 'Reds')

#grid.savefig('grid_pairplot_distance.png')


dist_df_dist_list = []
dist_df_logFC = []
#dist_df_logFC_genotypeHom = []
for k,v in temp_distance_dict.items():
	if len(v) == 3:
		dist_df_dist_list.append(v[0])
		dist_df_logFC.append(v[1])
		#dist_df_logFC_genotypeHom.append(v[2])
	else:
		dist_df_dist_list.append(0)
		dist_df_logFC.append(0)
		#dist_df_logFC_genotypeHom.append(0)
#print(dist_df_dist_list)
#print(dist_df_fc_list)
distance_df = pd.DataFrame()
distance_df['distance'] = dist_df_dist_list
distance_df['logFC'] = dist_df_logFC
#distance_df['logFC_genotypeHom'] = dist_df_logFC_genotypeHom
#distance_df = distance_df.dropna(axis=0)
distance_df = distance_df.loc[~(distance_df==0).all(axis=1)] #drops rows with values of 0

#print(len(avg_dist_list))
#mod_bed_df['avgerage_distance'] = avg_dist_list

#compare to expression
#def percent_difference(value1, value2):
#	per_dif = (value1 - value2)/((value1 + value2)/2)*100
#	return(per_dif)

#putting experimental sample first into calculation will give positive values for upregulated targets
#perc_diff_list = []
#for val1,val2 in zip(mod_bed_df['MEFs_rtTA_FPKM'], mod_bed_df['MEFs+Myt1l_48hrs_FPKM']):
#	try:
#		perc_diff_list.append(percent_difference(val2, val1))
#	except ZeroDivisionError:
#		perc_diff_list.append(0)

#mod_bed_df['percent_difference'] = perc_diff_list

#logFC_list =[]
#for v1,v2 in zip(mod_bed_df['MEFs_rtTA_FPKM'], mod_bed_df['MEFs+Myt1l_48hrs_FPKM']):
#	try:
#		logFC_list.append(math.log(v2/v1, 2))  #calculate the LOD score of treatment to control for RNA-seq in log2 space
#	except:
#		logFC_list.append(0)

#mod_bed_df['log2FC'] = logFC_list


##########################################
#affinity part is below
#seeq_arr = np.loadtxt(sys.argv[1], dtype=object)

motif_G = 'AAAGTTT'
motif_C = 'AAACTTT'

motif_G_list = [] #parsing the two will give info on orientation of the motif
motif_C_list = []
motif_G_1mm = [] #one mismatch with G motif
motif_C_1mm = [] #one mismatch with C motif
motif_G_2mm = [] #two mismatches with G motif
motif_C_2mm = [] #two mismatches with C motif

index_counter = 0
for i in range(1, len(bed), 2):
	motif_G_list.append(0)
	motif_C_list.append(0)
	motif_G_1mm.append(0)
	motif_C_1mm.append(0)
	motif_G_2mm.append(0)
	motif_C_2mm.append(0)
	for s in range(len(bed[i])-6): #last 6 strings will be less than 7 characters
		if bed[i][s:s+len(motif_G)] == motif_G:
			motif_G_list[index_counter] += 1
		elif bed[i][s:s+len(motif_G)] == motif_C:
			motif_C_list[index_counter] += 1
		else:
			match, match_G, match_C = hamming_distance(motif_G, motif_C, bed[i][s:s+len(motif_G)])
			if match == 6 and match_G == 1:
				motif_G_1mm[index_counter] += 1
			elif match == 6 and match_C == 1:
				motif_C_1mm[index_counter] += 1
			elif match == 5 and match_G == 1 and bed[i][s+1:s+len(motif_G)-1] == 'AAGTT': #5nt core motif with G in middle position
				motif_G_2mm[index_counter] += 1
			elif match == 5 and match_C == 1 and bed[i][s+1:s+len(motif_G)-1] == 'AACTT': #5nt core motif with C in middle position
				motif_C_2mm[index_counter] += 1

	index_counter += 1

#need to combine G and C list into a dictionary
#affinity_dict_G = {key:[x1,x2,x3] for key,x1,x2,x3 in zip(range(len(motif_G_list), motif_G_list, motif_G_1mm, motif_G_2mm))}
#affinity_dict_C = {key:[x1,x2,x3] for key,x1,x2,x3 in zip(range(len(motif_C_list), motif_C_list, motif_C_1mm, motif_C_2mm))}

#actually just add as columns in mod_bed_df
mod_bed_df['motif_G_7nt'] = motif_G_list
mod_bed_df['motif_G_7nt_1mm'] = motif_G_1mm
mod_bed_df['motif_G_7nt_2mm'] = motif_G_2mm

mod_bed_df['motif_C_7nt'] = motif_C_list
mod_bed_df['motif_C_7nt_1mm'] = motif_C_1mm
mod_bed_df['motif_C_7nt_2mm'] = motif_C_2mm


mod_bed_df['IC'] = ic_arr #MYT1L IC
mod_bed_df['ETS_IC'] = ets_ic_arr
mod_bed_df['SP1_IC'] = sp1_ic_arr

#activator binary is 1; repressor binary is 2
activator_repressor_list = []
for i in mod_bed_df['logFC']:
	#since were looking at KO (loss of MYT1L, negative logFC indicates loss of an activator)
	if i < 0:
		activator_repressor_list.append(1)
	elif i > 0:
		activator_repressor_list.append(2)
	elif i == 0:
		activator_repressor_list.append(0)

mod_bed_df['activator_repressor'] = activator_repressor_list

mod_bed_df.to_csv('mod_bed_df_perc_logFC.csv', index=False)



#correlation plots
mod_bed_df_2 = pd.DataFrame()
#mod_bed_df_2['Gene Name'] = mod_bed_df['Gene Name']
mod_bed_df_2['logFC'] = mod_bed_df['logFC']
#mod_bed_df_2['logFC_genotypeHom'] = mod_bed_df['logFC_genotypeHom']
mod_bed_df_2['motif_count'] = mod_bed_df['motif_count']
#mod_bed_df_2.loc[mod_bed_df_2['percent_difference'] == 200, ['percent_difference']] = 0 #this line is specific to this data set where a value of 200 for percent difference should really be ~0
#mod_bed_df_2.loc[mod_bed_df_2['percent_difference'] == -200, ['percent_difference']] = 0
df3 = mod_bed_df_2[mod_bed_df_2['motif_count'] < 25]
df3 = df3[df3['motif_count'] > 0]
pairplot = sns.pairplot(df3)
pairplot.map_lower(corrfunc)
pairplot.savefig('motif_greater_than_1_vs_expression.png')
plt.clf()

# Create an instance of the PairGrid class.
grid = sns.PairGrid(data=df3, vars=['logFC', 'motif_count'])

# Map a scatter plot to the lower triangle
grid = grid.map_lower(plt.scatter, color = 'darkred')
grid = grid.map_upper(corrfunc)
# Map a histogram to the diagonal
grid = grid.map_diag(plt.hist, bins = 100, color = 'darkred', edgecolor = 'k')

# Map a density plot to the upper triangle
grid = grid.map_upper(sns.kdeplot, cmap = 'Reds')#corrfunc) #sns.kdeplot, cmap = 'Reds')

grid.savefig('grid_pairplot_motif_greater_than_1.png')
plt.clf()
del df3

df3 = mod_bed_df_2[mod_bed_df_2['motif_count'] < 25]
pairplot = sns.pairplot(df3)
pairplot.map_lower(corrfunc)
pairplot.savefig('all_motif_vs_expression.png')
plt.clf()

#pairplot = sns.pairplot(distance_df)
#pairplot.map_lower(corrfunc)
#pairplot.savefig('motif_distance_vs_expression.png')

# Create an instance of the PairGrid class.
grid = sns.PairGrid(data=df3, vars=['logFC', 'motif_count'])

# Map a scatter plot to the lower triangle
grid = grid.map_lower(plt.scatter, color = 'darkred')
grid = grid.map_upper(corrfunc)
# Map a histogram to the diagonal
grid = grid.map_diag(plt.hist, bins = 100, color = 'darkred', edgecolor = 'k')

# Map a density plot to the upper triangle
grid = grid.map_upper(sns.kdeplot, cmap = 'Reds')#corrfunc) #sns.kdeplot, cmap = 'Reds')

grid.savefig('grid_pairplot_all_motif.png')