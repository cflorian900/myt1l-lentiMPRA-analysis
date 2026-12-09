import sys
import pandas as pd
from collections import defaultdict
import math
from scipy.stats import pearsonr
import matplotlib.pyplot as plt 
import seaborn as sns
from statistics import mean


def corrfunc(x, y, ax=None, **kws):
    """Plot the correlation coefficient in the top left hand corner of a plot."""
    r, _ = pearsonr(x, y)
    ax = ax or plt.gca()
    ax.annotate(f'r = {r:.2f}', xy=(.1, .9), size=15, xycoords=ax.transAxes)

def percent_difference(value1, value2):
	per_dif = (value1 - value2)/((value1 + value2)/2)*100
	return(per_dif)


columns = ('PeakID', 'Chr', 'Start', 'End', 'Strand', 'Annotation', 'Distance to TSS', 'Gene Name', 'MEFs_rtTA_FPKM', 'MEFs+Myt1l_48hrs_FPKM', 'MEFs+BAM_48hrs_FPKM', 'MEFs+BAM_13days_FPKM', 'MEFs+BAM_22days_FPKM', 'Hippo_shRNAcontrol_FPKM', 'Hippo_shRNA_Myt1l#1_FPKM', 'Hippo_shRNA_Myt1l#2_FPKM')
data = pd.read_csv(sys.argv[1], usecols=columns)
#print(data.head(10))

mod_data = pd.DataFrame(columns=columns)

#filter data frame for rows (ChIP peaks) that correspond to promoters
for i in range(len(data['Annotation'])):
	data_list = []
	if data.loc[i, 'Annotation'][:8] == 'promoter':
		mod_data = mod_data.append(data.loc[i])#, ignore_index=True) #commented out 'ignore_index=True' for combining part below but may need to add it back in the future for creating bed file
#print(mod_data.head(15))
mod_data.to_csv('mod_mall_data.csv', index=False)
#combine counts for regions within the same promoter
bed_dict = mod_data.to_dict('index')
#sprint(len(bed_dict))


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
				#print(v['Gene Name'], v['End'])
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
print("There are ", len(count_df), " unique promoters.")

#parse bed portion of dataframe to .bed formatted file for ChIP peaks
#bed_df = mod_data.iloc[:, 1:5]
#bed_df.to_csv('bed_df.bed', sep='\t', header=False, index=False)

mod_bed_df_all = pd.DataFrame.from_dict(mod_bed_dict, orient='index')
#this includes control and experimental groups for MEF RNA-seq; iloc[:, 1:5] for bed file
#mod_bed_df_all = mod_bed_df.iloc[:, 1:16] #includes shRNA/control FPKM; 2 columns for treatment reps

avg_shrna = []
for v1,v2 in zip(mod_bed_df_all['Hippo_shRNA_Myt1l#1_FPKM'], mod_bed_df_all['Hippo_shRNA_Myt1l#2_FPKM']):
	temp_mean = [v1,v2]
	avg_shrna.append(mean(temp_mean))
mod_bed_df_all['Hippo_shRNA_Myt1l_avg_FPKM'] = avg_shrna
#shrna_log2fc = []
#for v1,v2 in zip(mod_bed_df_all['Hippo_shRNAcontrol_FPKM'], mod_bed_df_all['Hippo_shRNA_Myt1l_avg_FPKM']):
#	try:
#		shrna_log2fc.append(math.log(v2/v1,2))
#	except:
#		shrna_log2fc.append(0)
#mod_bed_df_all['shrna_log2fc'] = shrna_log2fc
mod_bed_df_all.to_csv('mod_bed_df_shrna.csv', index=False)
#mod_bed_df_all = pd.DataFrame(mod_bed_df_all.iloc['Chr'], mod_bed_df_all.iloc['Start'], mod_bed_df_all.iloc['End'], mod_bed_df_all.iloc['Stand']) #includes shrna/control FPKM
mod_bed_df_all = mod_bed_df_all.iloc[:, 1:17]
#mod_bed_df = mod_bed_df.iloc[:, 1:10] #includes only Myt1l overexpression/control FPKM
#use next line if you want to remove NaN associated with RNA-seq entries
mod_bed_df_all = mod_bed_df_all.dropna(axis=0)
mod_bed_df_all.to_csv('mod_bed_df_all.bed', sep='\t', header=False, index=False)


#convert ChIP peaks bed into fasta using mm10
#bedtools getfasta -fi ./chip_seq/mm10.fa -bed mod_bed_df_all.bed -fo mod_bed_shrna.fa

#count how many AAGTT and AACTT (for reverse strand) motifs are found in each sequence
#if I wanted to look at the effect of motif orientation, this is the spot to parse that 
#but all counts are currently being entered into the same list (12/17/21)

bed = open('mod_bed_shrna.fa', 'r')
count_list = []
#distance_dict = {}
instance_list = []
position_list = []
#instance_dict = {}
line_counter_list = []
rna_seq_list = [] 
rna_seq_list2 = []
#seq_list = []
seq_dict = {}
#the code below should be reviewed becuase I don't think the correct genomic coordinates are being associated with the right sequences
counter = 0
counter2 =0
counter3 = 0

#need to add in iterator to change 'line' in loop below and add fpkm values to temp_distance_dict
#or make them lists to add to a dataframe created from temp_distance_dict
#will then need to do repeat the log2FC loop for that data frame as well
len_test_list = []
#print('the length of the fpkm columns are ',len(mod_bed_df['MEFs_rtTA_FPKM']), len(mod_bed_df['MEFs+Myt1l_48hrs_FPKM']))
#for i1,i2,i3 in zip(bed, mod_bed_df['MEFs_rtTA_FPKM'], mod_bed_df['MEFs+Myt1l_48hrs_FPKM']):
line_list = []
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
	elif 'AAGTT' not in line and '>' not in line and 'AACTT' not in line:
		count_list.append(0)
	#elif line.startswith('>'):
	#	temp_dict = {}
	#	#seq_ID = i1
	#	seq_ID = line
	#	temp_dict[seq_ID] = str()
	#elif 'AAGTT' in line or 'AACTT' in line:
	#	temp_dict[seq_ID] += line
	#	seq_dict.update(temp_dict)
	#	count_list.append(line.count('AAGTT') + line.count('AACTT'))
	#	print('okay')
	#else:
	#	count_list.append(0)
	#	print('this is also okay')

line_counter = 0
for i1,i2,i3 in zip(line_list, mod_bed_df_all['Hippo_shRNAcontrol_FPKM'], mod_bed_df_all['Hippo_shRNA_Myt1l_avg_FPKM']):
	instance_counter = 1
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
			rna_seq_list2.append(i3)
			instance_counter += 1

		#else:
		#	count_list.append(0)
	#elif 'AAGTT' in line:
	#elif 'AAGTT' in i1 or 'AACTT' in i1:
	#elif 'AAGTT' in line or 'AACTT' in line:
		#temp_dict[seq_ID] += i1
		#temp_dict[seq_ID] += line
		#seq_dict.update(temp_dict)
		#seq_list.append(line)
		#count_list.append(line.count('AAGTT'))
		#count_list.append(line.count('AAGTT') + line.count('AACTT'))
		#count_list.append(i1.count('AAGTT') + i1.count('AACTT'))
		#counter2+=1
		#count_list.append(line.count('AAGTT') + line.count('AACTT'))
		#for i in range(len(i1)):
			#if i1[i:i+5] == 'AAGTT' or i1[i:i+5] == 'AACTT':
				#instance_list.append(instance_counter)
				#position_list.append(i)
				#line_counter_list.append(line_counter)
				#rna_seq_list.append([i2,i3])
				#instance_counter += 1
	#elif 'AAGTT' and '>' and 'AACTT' not in i1:
	#elif 'AAGTT' not in line and '>' not in line and 'AACTT' not in line:
		#count_list.append(0)
		#counter3+=1
#print('elif AAGTT or AACTT in i1: ', counter2)
#print('elif AAGTT or AACTT not in i1: ', counter3)

#print('the loop passed ',counter, 'times')
#print('the length of the bed file is ', len(len_test_list), ', and the length of mod_bed_df is ', len(mod_bed_df))
#print(len(count_list),len(mod_bed_df),len(seq_dict))
print('the length of the bed file is ', len(line_list), ', the length of mod_bed_df_all is ', len(mod_bed_df_all), ', and the length of count_list is ', len(count_list))
mod_bed_df_all['motif_count'] = count_list

#print(len(instance_list), len(position_list), len(line_counter_list), len(rna_seq_list))
instance_position_line_seq_df = pd.DataFrame()
instance_position_line_seq_df['instance'] = instance_list
instance_position_line_seq_df['position'] = position_list
instance_position_line_seq_df['line'] = line_counter_list
instance_position_line_seq_df['Hippo_shRNAcontrol_FPKM'] = rna_seq_list
instance_position_line_seq_df['Hippo_shRNA_Myt1l_avg_FPKM'] = rna_seq_list2
#instance_position_line_seq_df['MEFs_rtTA_FPKM'] = mod_bed_df['MEFs_rtTA_FPKM']
#instance_position_line_seq_df['MEFs+Myt1l_48hrs_FPKM'] = mod_bed_df['MEFs+Myt1l_48hrs_FPKM']
#instance_position_line_seq_df.to_csv('instance_position_line_seq_df.csv', index=False)
#the three lines below should remove rows that have 'line' instances of less than or equal to (.le()) and greater than (.gt()) conditional value in loc expression
v = instance_position_line_seq_df.line.value_counts()
mod_distance_df = instance_position_line_seq_df[instance_position_line_seq_df.line.isin(v.index[v.le(6)])]
mod_distance_df = mod_distance_df[mod_distance_df.line.isin(v.index[v.gt(1)])]

mod_distance_df.to_csv('mod_distance_df.csv', index=False)
mod_distance_df_dict = mod_distance_df.to_dict('index')

#line_distance_list = []
#for k in mod_distance_df_dict.keys():
	#temp_key = mod_distance_df_dict[k]['line']
	#line_distance_list.append(mod_distance_df_dict[k]['line'])


#if line_counter_list has multiple entries for same line number, the final number associated with the same index
#in instance list is total instances for that line... I think


log2FC_list = []
for val1,val2 in zip(mod_distance_df['Hippo_shRNAcontrol_FPKM'], mod_distance_df['Hippo_shRNA_Myt1l_avg_FPKM']):
	try:
		log2FC_list.append(math.log(val2/val1,2))
	except:
		log2FC_list.append(0)

mod_distance_df['log2FC'] = log2FC_list

distance_dict = {}
temp_distance_dict = {} #place holder for key and distance values to replace in distance_dict
seq_conversion_list = []
#the loop below doesn't exactly incorporate the fpkm values for promoters with several instances
#the current one in the dictionary is simply replaced by the new fpkm values 
#for v1,v2,v3,v4 in zip(instance_list, position_list, line_counter_list, rna_seq_list):
for v1,v2,v3,v4 in zip(mod_distance_df['instance'], mod_distance_df['position'], mod_distance_df['line'], mod_distance_df['log2FC']):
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
fc = []
for k in temp_distance_dict.keys():
	x = temp_distance_dict[k][::2]
	mean_list.append(mean(x))
	span_list.append(abs(x[-1] - x[0]))
	fc.append(temp_distance_dict[k][1])
	#if x[0] > x[-1]:
	#	print(temp_distance_dict[k])

#the final_distance_df contains only promoters with > 0 motifs
final_distance_df = pd.DataFrame()
final_distance_df['mean'] = mean_list
final_distance_df['span'] = span_list
final_distance_df['log2FC'] = fc

#the final_distance_df_2 contains only promoters with more than one motif
final_distance_df_2 = final_distance_df
final_distance_df_2['count'] = add_count_to_distance_df
final_distance_df_2 = final_distance_df_2[final_distance_df_2['span'] >= -1000] #removes one outlier, not sure how it was included 
final_distance_df_2 = final_distance_df_2[final_distance_df_2['mean'] < 1000]
final_distance_df_2.to_csv('distance_df_2.csv', index=False)

holder = mod_bed_df_all.motif_count.value_counts()
temp_mod_bed_df_all = mod_bed_df_all[mod_bed_df_all.motif_count.isin(holder.index[holder.lt(2)])]
fc_temp_bed_df = []
for val1,val2 in zip(temp_mod_bed_df_all['Hippo_shRNAcontrol_FPKM'], temp_mod_bed_df_all['Hippo_shRNA_Myt1l_avg_FPKM']):
	try:
		fc_temp_bed_df.append(math.log(val2/val1,2))
	except:
		fc_temp_bed_df.append(0)
#temp_mod_bed_df_all['log2FC'] = fc_temp_bed_df
final_mod_bed_df_all = pd.DataFrame()
zero_list = []
for i in range(len(fc_temp_bed_df)):
	zero_list.append(0)
final_mod_bed_df_all['mean'] = zero_list
final_mod_bed_df_all['span'] = zero_list
final_mod_bed_df_all['log2FC'] = fc_temp_bed_df

final_distance_df.append(final_mod_bed_df_all, ignore_index=True)
#final_distance_df.loc[len(final_distance_df.index)] = [[v1,v2,v3] for v1,v2,v2 in zip(final_mod_bed_df_all['mean'], final_mod_bed_df_all['span'], final_mod_bed_df_all['log2FC'])]
final_distance_df = final_distance_df[final_distance_df['span'] >= -1000] #removes one outlier, not sure how it was included 
final_distance_df = final_distance_df[final_distance_df['mean'] < 1000]
final_distance_df.to_csv('distance_df.csv', index=False)
# Create an instance of the PairGrid class.
grid = sns.PairGrid(data=final_distance_df, vars=['log2FC', 'mean', 'span' ])

# Map a scatter plot to the lower triangle
grid = grid.map_lower(plt.scatter, color = 'darkred')
grid = grid.map_upper(corrfunc)
# Map a histogram to the diagonal
grid = grid.map_diag(plt.hist, bins = 100, color = 'darkred', edgecolor = 'k')

# Map a density plot to the upper triangle
grid = grid.map_upper(sns.kdeplot, cmap = 'Reds')#corrfunc) #sns.kdeplot, cmap = 'Reds')

grid.savefig('grid_pairplot_distance_shrna.png')

#avg_dist_list = []
#for k,v in temp_distance_dict.items():
#	if v == []:
#		avg_dist_list.append(0)
#	else:
#		avg_dist_list.append(mean(v[:-1]))

#print(temp_distance_dict)
#distance_df = pd.DataFrame.from_dict(temp_distance_dict, orient='index')
dist_df_dist_list = []
dist_df_fc_list = []
for k,v in temp_distance_dict.items():
	if len(v) == 2:
		dist_df_dist_list.append(v[0])
		dist_df_fc_list.append(v[1])
	else:
		dist_df_dist_list.append(0)
		dist_df_fc_list.append(0)
#print(dist_df_dist_list)
#print(dist_df_fc_list)
distance_df = pd.DataFrame()
distance_df['distance'] = dist_df_dist_list
distance_df['log2FC'] = dist_df_fc_list
#distance_df = distance_df.dropna(axis=0)
distance_df = distance_df.loc[~(distance_df==0).all(axis=1)] #drops rows with values of 0

#print(len(avg_dist_list))
#mod_bed_df_all['avgerage_distance'] = avg_dist_list

#compare to expression
#def percent_difference(value1, value2):
#	per_dif = (value1 - value2)/((value1 + value2)/2)*100
#	return(per_dif)

#putting experimental sample first into calculation will give positive values for upregulated targets
perc_diff_list = []
for val1,val2 in zip(mod_bed_df_all['Hippo_shRNAcontrol_FPKM'], mod_bed_df_all['Hippo_shRNA_Myt1l_avg_FPKM']):
	try:
		perc_diff_list.append(percent_difference(val2, val1))
	except ZeroDivisionError:
		perc_diff_list.append(0)

mod_bed_df_all['percent_difference'] = perc_diff_list

logFC_list =[]
for v1,v2 in zip(mod_bed_df_all['Hippo_shRNAcontrol_FPKM'], mod_bed_df_all['Hippo_shRNA_Myt1l_avg_FPKM']):
	try:
		logFC_list.append(math.log(v2/v1, 2))  #calculate the LOD score of treatment to control for RNA-seq in log2 space
	except:
		logFC_list.append(0)

mod_bed_df_all['log2FC'] = logFC_list

mod_bed_df_all.to_csv('mod_bed_df_all_perc_logFC_shrna.csv', index=False)



#correlation plots
mod_bed_df_all_2 = pd.DataFrame()
#mod_bed_df_all_2['Gene Name'] = mod_bed_df_all['Gene Name']
mod_bed_df_all_2['log2FC'] = mod_bed_df_all['log2FC']
mod_bed_df_all_2['percent_difference'] = mod_bed_df_all['percent_difference']
mod_bed_df_all_2['motif_count'] = mod_bed_df_all['motif_count']
mod_bed_df_all_2.loc[mod_bed_df_all_2['percent_difference'] == 200, ['percent_difference']] = 0 #this line is specific to this data set where a value of 200 for percent difference should really be ~0
mod_bed_df_all_2.loc[mod_bed_df_all_2['percent_difference'] == -200, ['percent_difference']] = 0
df3 = mod_bed_df_all_2[mod_bed_df_all_2['motif_count'] < 25]
df3 = df3[df3['motif_count'] > 0]
pairplot = sns.pairplot(df3)
pairplot.map_lower(corrfunc)
pairplot.savefig('motif_number_vs_expression_shrna.png')
plt.clf()

pairplot = sns.pairplot(distance_df)
pairplot.map_lower(corrfunc)
pairplot.savefig('motif_distance_vs_expression.png')

# Create an instance of the PairGrid class.
grid = sns.PairGrid(data=df3, vars=['percent_difference', 'motif_count', 'log2FC'])

# Map a scatter plot to the lower triangle
grid = grid.map_lower(plt.scatter, color = 'darkred')
grid = grid.map_upper(corrfunc)
# Map a histogram to the diagonal
grid = grid.map_diag(plt.hist, bins = 100, color = 'darkred', edgecolor = 'k')

# Map a density plot to the upper triangle
grid = grid.map_upper(sns.kdeplot, cmap = 'Reds')#corrfunc) #sns.kdeplot, cmap = 'Reds')

grid.savefig('grid_pairplot_motif_count_shrna.png')