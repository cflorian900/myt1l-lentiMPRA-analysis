#to use these functions in an external python script,
#import the modules per the following example:
#from BCseq import find_bc

import pandas as pd
import numpy as np
import cython


#@cython.wraparound(False)
@cython.boundscheck(False)
@cython.cdivision(False)
@cython.nonecheck(False)
cpdef confirmOreintation(list seq_data, list ref_seqs, str flank1, str flank2): #, reverse = False):
	
	cdef list hits = []
	#if reverse == False:
	for ref in ref_seqs:
		if ref[0] == seq_data[0]:
			searchIdx5 = seq_data[2].find(ref[1][:10])
			testSeq5 = flank1 + seq_data[2][searchIdx5:10] # 5' end
			searchIdx3 = seq_data[2].find(ref[1][-10:])
			testSeq3 = seq_data[2][searchIdx3:searchIdx3+10] + flank2 # 3' end
			if testSeq5 != flank1 + ref[1][:10] and testSeq3 != ref[1][-10:] + flank2:
				hits.append(seq_data)
	# else:
	# 	for ref in ref_seqs:
	# 		if ref[0] == seq_data[0]:
	# 			testSeq5 = flank1 + seq_data[2][:10] # 5' end
	# 			testSeq3 = seq_data[2][-5:] + flank2 # 3' end
	# 			if testSeq5 != flank1 + ref[1][:10] and testSeq3 != ref[1][-5:] + flank2:
	# 				hits.append(seq_data)

	return hits

@cython.boundscheck(False)
@cython.cdivision(False)
@cython.wraparound(False)
@cython.nonecheck(False)
cpdef checkTandemBC(list seq_data, str flank1, str flank2, reverse = False):
	
	cdef list hits = []
	#if reverse == False:
		# if len(seq_data[1]) == 2: # no mismatch; it's a string of a list (i.e. length == 2 == '[]')
		# 	if flank1 in seq_data[2] and flank2 in seq_data[2]:
		# 		flank1_idx = seq_data[2].find(flank1)
		# 		flank2_idx = seq_data[2].find(flank2)
		# 		if len(seq_data[2][flank1_idx+15:flank2_idx]) == 10:
		# 			hits.append([seq_data[0], seq_data[2][flank1_idx+15:flank2_idx]])

	return hits

@cython.boundscheck(False)
@cython.cdivision(False)
@cython.wraparound(False)
@cython.nonecheck(False)
cpdef list find_bc_noMM(list seq_data, str search_seq, str flank1, str flank2):

	cdef list hits = []
	if len(seq_data[1]) == 2 and seq_data[2].count(search_seq) == 1: # no mismatch; it's a string of a list (i.e. length == 2 == '[]')
		if flank1 in seq_data[2] and flank2 in seq_data[2]:
			flank1_idx = seq_data[2].find(flank1)
			flank2_idx = seq_data[2].find(flank2)
			if len(seq_data[2][flank1_idx+12:flank2_idx]) == 15:
				#hits.append([seq_data[0], seq_data[2][flank1_idx+12:flank2_idx]])
				hits.append([seq_data[0], seq_data[1], seq_data[2][flank1_idx+12:flank2_idx], seq_data[2]])

	return hits

@cython.boundscheck(False)
@cython.cdivision(False)
@cython.wraparound(False)
@cython.nonecheck(False)
cpdef list find_bc_MM(list seq_data, str search_seq, str flank1, str flank2):
	
	cdef list hits = []
	if len(seq_data[1]) > 2 and seq_data[2].count(search_seq) == 1: # no mismatch; it's a string of a list (i.e. length > 2 == '[some #s]')
		if flank1 in seq_data[2] and flank2 in seq_data[2]:
			flank1_idx = seq_data[2].find(flank1)
			flank2_idx = seq_data[2].find(flank2)
			if len(seq_data[2][flank1_idx+12:flank2_idx]) == 15:
				#hits.append([seq_data[0], seq_data[2][flank1_idx+12:flank2_idx]])
				hits.append([seq_data[0], seq_data[1], seq_data[2][flank1_idx+12:flank2_idx], seq_data[2]])

	return hits

@cython.cdivision(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)	
def parse_multi(hits):

	results = []
	for i in hits:
		if i:
			results.append(i[0])

	return results

@cython.cdivision(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
cpdef tuple UTRcountFwd(list seq_data, str UTRseq):
	# this will actually work for both forward and reverse alignments
	cdef int multUTR = 0
	cdef int singleUTR = 0
	if seq_data[2].count(UTRseq) > 1:
		multUTR += 1
	elif seq_data[2].count(UTRseq) == 1:
		singleUTR += 1

	return multUTR, singleUTR

# @cython.cdivision(False)
# @cython.boundscheck(False)
# @cython.wraparound(False)
# @cython.nonecheck(False)
# def is_unique(s):
# 	# function that quickly chekcs if all values of a column are identical
# 	a = s.to_numpy() # s.values (pandas<0.24)
# 	return (a[0] == a).all()

@cython.cdivision(False)
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.nonecheck(False)
def findDup(dupCREfwdUnique, dupCREfwd):

	dupCREfwdUnique = dupCREfwd.drop_duplicates()
	dupDf_foReal_fwd = pd.DataFrame(columns = ['ID', 'mismatch', 'seq'])
	dupDf_notReal_fwd = pd.DataFrame(columns = ['ID', 'mismatch', 'seq'])
	@cython.cdivision(False)
	@cython.boundscheck(False)
	@cython.wraparound(False)
	@cython.nonecheck(False)
	def is_unique(s):
		# function that quickly checks if all values of a column are identical
		a = s.to_numpy() # s.values (pandas<0.24)
		return (a[0] == a).all()
	for ID, seq in zip(dupCREfwdUnique.ID, dupCREfwdUnique.seq):
		tmpMatch = dupCREfwd.loc[dupCREfwd.seq == seq,]
		if is_unique(tmpMatch) == False:
			#dupDict.update()
			dupDf_foReal_fwd = pd.concat([dupDf_foReal_fwd, tmpMatch])
		else:
			dupDf_notReal_fwd = pd.concat([dupDf_notReal_fwd, tmpMatch])

	return dupDf_foReal_fwd

@cython.cdivision(False)
@cython.boundscheck(False)
@cython.nonecheck(False)
def genIDmm(list mismatch, list ID, int reverse = False):
	
	cdef list IDmismatch = []
	for i,i1 in zip(mismatch, ID):
		# only put values in this column for sequences with a mismatch
		if len(i) > 2:
			if reverse == False:
				IDmismatch.append(i1 + ':' + '_'.join(str(x) for x in i[1:-1].replace(' ','').split(',')))
			else:
				IDmismatch.append(i1 + '|' + '_'.join(str(593-int(x)) for x in i[1:-1].replace(' ','').split(',')))
		else:
			IDmismatch.append(i1)
			#IDmismatch.append('NA')

	return IDmismatch