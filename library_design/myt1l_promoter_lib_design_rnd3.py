# -*- coding: utf-8 -*-
"""
Created on Mon Apr 10 11:44:28 2023

@author: Colin Florian

usage: myt1l_promoter_lib_design.py <working_directory>
"""

import os
import pandas as pd
import numpy as np
from Bio.Seq import Seq
from Bio import SeqUtils
#from Bio.SeqUtils import GC
from itertools import tee, zip_longest, combinations, permutations, islice, chain
import random
import seaborn as sns
#import warnings
#warnings.filterwarnings("ignore")

#os.chdir(sys.argv[1])

alt_map = {'':''}
complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'} 

def reverse_complement(sequence):    
    for k,v in alt_map.items():
        sequence = sequence.replace(k,v)
    bases = list(sequence)
    bases = reversed([complement.get(base,base) for base in bases])
    bases = ''.join(bases)
    for k,v in alt_map.items():
        bases = bases.replace(v,k)
    return bases

def count_motif(seq_arr, motif):
#this function finds how many motifs are in each sequence of a fasta file
#this needs to be run to make motif counts compatible with using SeqUtils later
#in the script
    motif_count = []
    motif_position = []
    for idx in range(len(seq_arr)):
        seq = Seq(seq_arr[idx])
        res = SeqUtils.nt_search(str.upper(str(seq)),motif) #use masked (lower case) sequences
        #remove search string from list so only positions remain
        res.pop(0)
        motif_count.append(len(res))
        motif_position.append(res)
    return motif_count, motif_position

#function for finding distance between motifs
#SeqUtils.nt_search outputs a list in the following format:
#['search_string', position1_match, position2_match, ...]
def motif_distance(seq_arr):
    
    #can shorten to use "S" instead of G and C
    #then I won't have to do the reverse complement stuff
    motif_fwd=Seq('AAGTT')
    motif_rev=Seq('AACTT')
    distance_list = []
    for seq in seq_arr:
        seq = Seq(seq)
        res1 = SeqUtils.nt_search(str.upper(str(seq)),motif_fwd) #use masked (lower case) sequences
        res2 = SeqUtils.nt_search(str.upper(str(seq)),motif_rev) #use masked (lower case) sequences
        #remove search string from list so only positions remain
        res1.pop(0)
        res2.pop(0)

        d1 = [x for x in res1]
        d2 = [x for x in res2]
        all_dist = d1 + d2

        #only look at sequences with more than one match to the motif
        #i.e., if the list has more than 1 element
        #scratch that idea; need to include instances with one motif
        #and give a distance value of 0
        if len(all_dist) > 1:
            distance_list.append(max(all_dist) - min(all_dist))
        else:
            distance_list.append(0)
            
    return distance_list


def find_motif(seq_arr):
#this function finds how many sequences in a fasta file have the Myt1l motif
#and returns this count along with the index of sequences without the motif
    motif_fwd=Seq('AASTT') #can shorten to use "S" instead of G and C
    count = 0
    seq_index = []
    for idx in range(len(seq_arr)):
        seq = Seq(seq_arr[idx])
        res1 = SeqUtils.nt_search(str.upper(str(seq)),motif_fwd) #use masked (lower case) sequences
        #remove search string from list so only positions remain
        res1.pop(0)
        c1 = [x for x in res1]
        if len(c1) > 0:
            count += 1
            seq_index.append(idx)

    return count, seq_index


#seq_spacing will capture both orientations of the motif but will not 
#differentiate between the two orientations
def seq_spacing(seq, query): #use seq AASTT to capture both G/C in middle position
    position_list = []
    for i in seq:
        seq = Seq(i)
        res = SeqUtils.nt_search(str.upper(str(seq)), Seq(query)) #use masked sequences
        position_list.append(res[1:])
        
    spacing_list = []
    for i in position_list:
        element_length = len(i)
        for c in range(element_length - 1):
            spacing_list.append(i[c+1] - i[c])
    
    return spacing_list

#find distances from first motif to beginning of sequence and last motif
#to end of sequence
#use motif distance to and in combination with distance of first motif to 
#beginning of sequence and last motif to end of sequence to determine
#where to remove sequence content (i.e., from beginning or end of sequence)
#however, I don't think I want to do this with elements with one existing motif
#for now (3/8/23) I'm leaving it as centering the single motif elements on the motif
#as of 4/19/23, since I'm factoring in the strand information, I need that as an
#argument for this function. Otherwise, the modified coordinates are wrong
#actually, since I've already included strand info, don't change anything here

    
'''def change_coordinates(df, fa, query, seq_len):
    
    #get maximum distance between first and last motif occurrence
    #somehow, I need to use this to see how close I can get to the TSS
    first_motif = []
    second_motif = []
    for i in fa:
        res = SeqUtils.nt_search(str.upper(str(i)), Seq('AASTT'))
        if len(res) == 5:
            first_motif.append(res[1])
            second_motif.append(res[4])
    max_spread = max([x-y for x,y in zip(second_motif, first_motif)])
    min_spread = min([x-y for x,y in zip(second_motif, first_motif)])
    
    start = df['Start']
    end = df['End']
    motif_dist = df['motif_distance']
    strand = df['mRNA_strand']
    #dist = df['Distance to TSS']
    gene_start = df['gene_start']
    #gene_end = df['gene_end']
    start_modifier = []
    end_modifier = []
    
    res_list = []
    motif_list = []
    fa_list = []
    
    #get distance of last nucleotide of peak to TSS depending on mRNA strand
    gene_dist = []
    for i1, i2, i3, i4 in zip(start, end, gene_start, strand):
        if i4 == '+':
            gene_dist.append(i3 - i2)
        elif i4 == '-':
            gene_dist.append(i1 - i3)
    print(gene_dist)
    
    for i1, i2, i3, i4, i5, i6 in zip(fa, motif_dist, start, end, strand, gene_dist):
        seq = Seq(i1)
        res = SeqUtils.nt_search(str.upper(str(seq)), Seq(query))
        #if len(res) == 4 or len(res) == 5:
        #only look at ones with 4 motifs and ignore 0 motif sequences
        #print(strand)
        if len(res) == 5:
            #use this one for dynamic length input
            #if int((seq_len-i2)%2) == 1 and i5 == '+':
            ###seq_len should always be an even number for this to work properly
            if i5 == '+':
            #if int((650-i2)%2) == 1:
                    #if i2 is an odd number, there will be a remainder of 1, I need
                    #to subtract 1 since it will round up, and the length would be 1nt too short
                #start_modifier.append(i3 + res[1] - (int((650-i2)/2))-1)
                ###############################################################
                #2/5/24: actually, need to see distance between first and last#
                ##instance of motif and add appropriate flanking sequences to##
                ##meet <seq_len> criteria######################################
                ###############################################################
                #need to incorporate gene_dist (i6) in lines below to see how 
                #much wiggle room there is to shift coordinates
                #top strand peaks will use distance from end of peak to gene_start
                motif_spread = res[4] - res[1]
                #use -45nt distance to TSS to avoid any endogenous minP
                #the coordinates here will keep the same end but have a modified
                #start to adhere to seq_len
                if i6 <= 45:
                    start_modifier.append(i4 - seq_len)
                    end_modifier.append(i4)
                    #start_modifier.append(i3 + )
                    res_list.append(res)
                    motif_list.append(i2)
                    fa_list.append(i1)
                #these next lines are finding ones where the distance between
                #flanking motifs + distance from closest motif to TSS + end of
                #the peak is less than or equal to half of the desired seq_len
                #make these coordinates minP - seq_len
                elif i6 > 45 and (motif_spread + (i4 - i3 - res[4] + (i6 - 45))) < int(seq_len/2):
                    minp_shift = i6 - 45
                    start_modifier.append(i4 + minp_shift - seq_len)
                    end_modifier.append(i4 + minp_shift)
                    #motif_to_minp = i4 - i3 - res[4]
                    #start_modifier.append(i4 - seq_len)
                    res_list.append(res)
                    motif_list.append(i2)
                    fa_list.append(i1)
                #these are for ones where distance to minP is not an issue
                #else:
                elif i6 > 45 and (motif_spread + (i4 - i3 - res[4] + (i6 - 45))) > int(seq_len/2):
                    if int(motif_spread % 2) == 1:
                        motif_start = i3 + res[1]
                        motif_end = i3 + res[4]
                        #start_modifier.append(motif_start - (seq_len - int(motif_spread/2) - 1))
                        #find coordinate in the middle of the motifs and add 0.5*seq_len to each side
                        start_modifier.append(motif_start - int((seq_len - motif_spread)/2) - 1)
                        end_modifier.append(motif_end + int((seq_len - motif_spread)/2))
                        res_list.append(res)
                        motif_list.append(i2)
                        fa_list.append(i1)
                    else:
                        motif_start = i3 + res[1]
                        motif_end = i3 + res[4]
                        start_modifier.append(motif_start - int(motif_spread/2))
                        end_modifier.append(motif_end + int(motif_spread/2))
                        res_list.append(res)
                        motif_list.append(i2)
                        fa_list.append(i1)
            
            #else statement is for (-) strand
            #else:
            elif i5 == '-':
                motif_spread = res[4] - res[1]
                #use -45nt distance to TSS to avoid any endogenous minP
                #the coordinates here will keep the same end but have a modified
                #start to adhere to seq_len
                if i6 <= 45:
                    start_modifier.append(i3)
                    end_modifier.append(i3 + seq_len)
                    #start_modifier.append(i3 + )
                    res_list.append(res)
                    motif_list.append(i2)
                    fa_list.append(i1)
                #these next lines are finding ones where the distance between
                #flanking motifs + distance from closest motif to TSS + end of
                #the peak is less than or equal to half of the desired seq_len
                #make these coordinates minP - seq_len
                elif i6 > 45 and motif_spread + (i3 + res[1] + (i6 + 45)) < int(seq_len/2):
                    minp_shift = i3 - i6 + 45
                    #refer to comment above for -1
                    start_modifier.append(i3 - minp_shift)
                    end_modifier.append(i3 - minp_shift + seq_len)
                    #end_modifier.append(i3 + seq_len)
                    #motif_to_minp = i4 - i3 - res[4]
                    #start_modifier.append(i4 - seq_len)
                    res_list.append(res)
                    motif_list.append(i2)
                    fa_list.append(i1)
                #these are for ones where distance to minP is not an issue
                #and the sequence will be centered on the flanking motifs
                #else:
                elif i6 > 45 and motif_spread + (i3 + res[1] + (i6 + 45)) > int(seq_len/2):
                    if int(motif_spread % 2) == 1:
                        motif_start = i3 + res[1]
                        motif_end = i3 + res[4]
                        start_modifier.append(motif_start - int((seq_len - motif_spread)/2) - 1)
                        end_modifier.append(motif_end - int((seq_len - motif_spread)/2))
                        res_list.append(res)
                        motif_list.append(i2)
                        fa_list.append(i1)
                    else:
                        motif_start = i3 + res[1]
                        motif_end = i3 + res[4]
                        start_modifier.append(motif_start - (seq_len - int(motif_spread/2)))
                        end_modifier.append(motif_end + (seq_len - int(motif_spread/2)))
                        res_list.append(res)
                        motif_list.append(i2)
                        fa_list.append(i1)
                
            #elif int((650-i2)%2) == 0:
                #start_modifier.append(i3 + res[1] - (int((650-i2)/2)))
            #use this one for dynamic length input
            #elif int((seq_len-i2)%2) == 0:
                #start_modifier.append(i3 + res[1] - (int((seq_len-i2)/2)))
                #res_list.append(res)
                #motif_list.append(i2)
                #fa_list.append(i1)
                #start_modifier.append(i3 + res[1] - (int((700-i2)/2)))
                #make new end coordinate by adding the last motif position to the start
                #and adding half of the difference of 650 - motif_distance
            #end_modifier.append(i3 + res[-1] + (int((650-i2)/2)))
            #use this one for dynamic length input
            #end_modifier.append(i3 + res[-1] + (int((seq_len-i2)/2)))
            
            #if len(res) > 5 or len(res) < 5:
            #    print("Check the function dummy!")
        
        else:
            #need to make peaks for random ATAC sequences 650nt as well
            #if i4 - i3 > 650:
            if i4 - i3 > seq_len:
                #identify peak center and move <seq_len> up/downstream for new
                #start and end, respectively
                #start_modifier.append(i3 + int((i4 - i3 )/2) - 325)
                start_modifier.append(i3 + int((i4 - i3 )/2) - int(seq_len/2))
                #end_modifier.append(i3 + int((i4 - i3 )/2) + 325)
                end_modifier.append(i3 + int((i4 - i3 )/2) + int(seq_len/2))
                res_list.append(res)
                motif_list.append(i2)
                fa_list.append(i1)
            #elif i4 - i3 < 650:
            elif i4 - i3 < seq_len:
                #identify peak center and move 350nt up/downstream for new
                #start and end, respectively
                #start_modifier.append(i3 + int((i4 - i3 )/2) - 325)
                start_modifier.append(i3 + int((i4 - i3 )/2) - int(seq_len/2))
                #end_modifier.append(i3 + int((i4 - i3 )/2) + 325)
                end_modifier.append(i3 + int((i4 - i3 )/2) + int(seq_len/2))
                res_list.append(res)
                motif_list.append(i2)
                fa_list.append(i1)
            else:
                start_modifier.append(i3)
                end_modifier.append(i4)
                res_list.append(res)
                motif_list.append(i2)
                fa_list.append(i1)
        
    return start_modifier, end_modifier, res_list, motif_list, fa_list'''

def change_coordinates_v2(df, fa, query, seq_len):
#this version of the function ignores distance to TSS as in the original design
#and differently than the function above
    
    start = df['Start']
    end = df['End']
    motif_dist = df['motif_distance']
    start_modifier = []
    end_modifier = []
    res_list = []
    motif_list = []
    fa_list = []
    
    for i1, i2, i3, i4 in zip(fa, motif_dist, start, end):
        seq = Seq(i1)
        res = SeqUtils.nt_search(str.upper(str(seq)), Seq(query))
        
        if len(res) == 5:
            ###seq_len should always be an even number for this to work properly
            motif_spread = res[4] - res[1]
            if int(motif_spread % 2) == 1:
                motif_start = i3 + res[1]
                motif_end = i3 + res[4]
                start_modifier.append(motif_start - (seq_len - int(i2/2)) - 1)
                #start_modifier.append(motif_start - int((seq_len - motif_spread)/2) - 1)
                end_modifier.append(motif_end + (seq_len - int(i2/2)))
                #end_modifier.append(motif_end + int((seq_len - motif_spread)/2))
                if (motif_end + int((seq_len - i2)/2)) - (motif_start - int((seq_len - i2)/2) - 1) != seq_len:
                    print('1')
                res_list.append(res)
                motif_list.append(i2)
                fa_list.append(i1)
            else:
                motif_start = i3 + res[1]
                motif_end = i3 + res[4]
                start_modifier.append(motif_start - (seq_len - int(i2/2)))
                #start_modifier.append(motif_start - int((seq_len - motif_spread)/2))
                end_modifier.append(motif_end + (seq_len - int(i2/2)))
                #end_modifier.append(motif_end + int((seq_len - motif_spread)/2))
                if (motif_end + int((seq_len - i2)/2)) - (motif_start - int((seq_len - i2)/2)) != seq_len:
                    print('2', (motif_end + int((seq_len - motif_spread)/2)) - (motif_start - int((seq_len - motif_spread)/2)))
                res_list.append(res)
                motif_list.append(i2)
                fa_list.append(i1)
        #else is for random seqs without motif or bound_no_motif
        else:
            if i4 - i3 > seq_len:
                #identify peak center and move <seq_len> up/downstream for new
                #start and end, respectively
                start_modifier.append(i3 + int((i4 - i3)/2) - int(seq_len/2))
                end_modifier.append(i3 + int((i4 - i3)/2) + int(seq_len/2))
                if (i3 + int((i4 - i3)/2) + int(seq_len/2)) - (i3 + int((i4 - i3)/2) - int(seq_len/2)) != seq_len:
                    print('3')
                res_list.append(res)
                motif_list.append(i2)
                fa_list.append(i1)
            elif i4 - i3 < seq_len:
                #identify peak center and move 350nt up/downstream for new
                #start and end, respectively
                start_modifier.append(i3 + int((i4 - i3)/2) - int(seq_len/2))
                end_modifier.append(i3 + int((i4 - i3)/2) + int(seq_len/2))
                if (i3 + int((i4 - i3)/2) + int(seq_len/2)) - (i3 + int((i4 - i3)/2) - int(seq_len/2)) != seq_len:
                    print('4')
                res_list.append(res)
                motif_list.append(i2)
                fa_list.append(i1)
            else:
                start_modifier.append(i3)
                end_modifier.append(i4)
                res_list.append(res)
                motif_list.append(i2)
                fa_list.append(i1)
                    
    
    return start_modifier, end_modifier, res_list, motif_list, fa_list


#use this modified function from earlier
#this function records the length of each sequence and identifies the positions
#for a given motif
#the length of the sequence will be the last value for each dictionary entry
#actually, I don't really think I want/need the length (1/19/23), well maybe I do...
'''def seq_position(data, query): #use seq AASTT to capture both G/C in middle position
    
    one_motif_dict = {}    
    two_motif_dict = {}
    three_motif_dict = {}    
    four_motif_dict = {}
    
    for i in range(len(data)):
        if data[i].startswith('>'):
            pass
        else:
            seq = Seq(data[i])
            res = SeqUtils.nt_search(str.upper(str(seq)), Seq(query)) #use masked sequences
            if len(res) == 2:
                one_motif_dict[data[i-1]] = res[1:]
                one_motif_dict[data[i-1]].append(len(data[i]))
            elif len(res) == 3:
                two_motif_dict[data[i-1]] = res[1:]
                two_motif_dict[data[i-1]].append(len(data[i]))
            elif len(res) == 4:
                three_motif_dict[data[i-1]] = res[1:]
                three_motif_dict[data[i-1]].append(len(data[i]))
            elif len(res) == 5:
                four_motif_dict[data[i-1]] = res[1:]
                four_motif_dict[data[i-1]].append(len(data[i]))
        
    return four_motif_dict'''

def seq_pos(data, query): #use seq AASTT to capture both G/C in middle position
       
    one_motif_dict = {}
    two_motif_dict = {}
    three_motif_dict = {}
    four_motif_dict = {}
    
    for i in range(len(data)):
        if data[i].startswith('>'):
            pass
        else:
            seq = Seq(str.upper(data[i])) #just to doubly make sure here and next line for upper case
            res = SeqUtils.nt_search(str.upper(str(seq)), Seq(query)) #use masked sequences
            if len(res) == 2:
                one_motif_dict[data[i-1]] = res[1:]
                #one_motif_dict[data[i-1]].append(len(data[i]))
            if len(res) == 3:
                two_motif_dict[data[i-1]] = res[1:]
                #two_motif_dict[data[i-1]].append(len(data[i]))
            elif len(res) == 4:
                three_motif_dict[data[i-1]] = res[1:]
                #three_motif_dict[data[i-1]].append(len(data[i]))
            elif len(res) == 5:
                four_motif_dict[data[i-1]] = res[1:]
                #four_motif_dict[data[i-1]].append(len(data[i]))
            #if len(res) == 5:
                #four_motif_dict[data[i-1]] = res[1:]
                #four_motif_dict[data[i-1]].append(len(data[i]))
        
    # return four_motif_dict
    return one_motif_dict, two_motif_dict, three_motif_dict

#function that generates random motif positions
def gen_rand_pos(x, motif_number):
    
    if motif_number == 1:
        pos_arr = sorted([np.random.choice(x, 3,  replace=False)])
    if motif_number == 2:
        pos_arr = sorted([np.random.choice(x, 2,  replace=False)])
    
    return pos_arr

#this function checks if added motifs are at least 7nt away from each other
def check_add_motif(pos_arr):
    res = 1 #1 is true 0 is false
    for i in range(len(pos_arr)-1):
        if pos_arr[i+1] - pos_arr[i] < 7:
            res = 0
    return res


#adding motifs in this arbitrary method below, is what I can probably call
#"maximizing" the motif distance for the sake of a reasonable explanation (pre 3/8/23)
#now (3/8/23) I am using randomized positions for the motif because I feel like
#this will end up being more inclusive of possible positions
#however, the original way potentially adds more "n" to specific spacing
#after my thesis proposal, I'm just using seqs with 3 or 4 motifs and sequentially
#removing the motifs and not adding any
def add_motif_position(seq_dict):
    
    #spacing_dict contains the distance between each neighboring motif
    spacing_dict = {}
    for k,v in seq_dict.items():
        if len(v) == 2:
            spacing_dict[k] = 0
        else:
            #need to do len - 2 because the last element of each value list is the 
            #total length of each sequence, and I need to make sure that spacing_dict
            #contains one less value that positions in seq_dict values - total length
            spacing_dict[k] = [(v[x+1] - v[x]) for x in range(len(v)-2)]
    
    placeholder = {}
    
    for k1 in seq_dict.keys():
        
        ###for 1 motif_dict
        
        if len(seq_dict[k1]) == 2:
            #make an array of values that span the total length of the element
            #but have at least 7nt of spacing between each position
            #might be able to get around this with nested function (see check_add_motif function above)
            #recall that seq_dict[k1][-1] is the length of the element
            #x = np.arange(0, seq_dict[k1][-1]-6, 7)
            x = np.arange(0, seq_dict[k1][-1]-6)
            #https://stackoverflow.com/questions/26633490/omit-values-from-a-range-in-numpy
            #remove +/-7 from the endogenous position from the array if they exist
            x = x[(x < seq_dict[k1][0] - 7) | (x > seq_dict[k1][0] + 7)]
            ###############################################
            ###############################################
            ###############################################
            #this is new as of 3/17/23
            #also remove breakpoints for splitting sequence into smaller elements
            #for ordering (650/4=162.5)
            x = x[(x < int(162.5 - 7)) | (x > int(162.5 - 7))]
            x = x[(x < int(325 - 7)) | (x > int(325 - 7))]
            x = x[(x < int(487.5 - 7)) | (x > int(487.5 - 7))]
            ###############################################
            ###############################################
            ###############################################
            placeholder[k1] = sorted([np.random.choice(x, 3,  replace=False)])
            res = True
            while res:
                iteration_count = 0
                for i in range(len(placeholder[k1])-1):
                    if placeholder[k1][i+1] - placeholder[k1][i] < 7:
                        pass
                        #res = False
                    else:
                        iteration_count += 1
                if iteration_count == 2:
                    res = False
                else:
                    placeholder[k1] = sorted(gen_rand_pos(x, 1)[0])
                    
        ###for 2 motif_dict
        
        if len(seq_dict[k1]) == 3:
            x = np.arange(0, seq_dict[k1][-1]-6, 7)
            #remove 7nt flanking each existing motif
            x = x[(x < seq_dict[k1][0] - 7) | (x > seq_dict[k1][0] + 7)]
            x = x[(x < seq_dict[k1][1] - 7) | (x > seq_dict[k1][1] + 7)]
            ###############################################
            ###############################################
            ###############################################
            #this is new as of 3/17/23
            #also remove breakpoints for splitting sequence into smaller elements
            #for ordering (650/4=162.5)
            x = x[(x < int(162.5 - 7)) | (x > int(162.5 - 7))]
            x= x[(x < int(325 - 7)) | (x > int(325 - 7))]
            x = x[(x < int(487.5 - 7)) | (x > int(487.5 - 7))]###############################################
            ###############################################
            ###############################################
            placeholder[k1] = sorted([np.random.choice(x, 2,  replace=False)])
            res = True
            while res:
                iteration_count = 0
                for i in range(len(placeholder[k1])-1):
                    if placeholder[k1][i+1] - placeholder[k1][i] < 7:
                        pass
                    else:
                        iteration_count += 1
                if iteration_count == 1:
                    res = False
                else:
                    placeholder[k1] = sorted(gen_rand_pos(x, 2)[0])
        
        ###3 motifs
        
        if len(seq_dict[k1]) == 4:
            x = np.arange(0, seq_dict[k1][-1]-6, 7)
            #remove 7nt flanking each existing motif
            x = x[(x < seq_dict[k1][0] - 7) | (x > seq_dict[k1][0] + 7)]
            x = x[(x < seq_dict[k1][1] - 7) | (x > seq_dict[k1][1] + 7)]
            x = x[(x < seq_dict[k1][2] - 7) | (x > seq_dict[k1][2] + 7)]
            ###############################################
            ###############################################
            ###############################################
            #this is new as of 3/17/23
            #also remove breakpoints for splitting sequence into smaller elements
            #for ordering (650/4=162.5)
            x = x[(x < int(162.5 - 7)) | (x > int(162.5 - 7))]
            x= x[(x < int(325 - 7)) | (x > int(325 - 7))]
            x = x[(x < int(487.5 - 7)) | (x > int(487.5 - 7))]
            ###############################################
            ###############################################
            ###############################################
            placeholder[k1] = sorted([np.random.choice(x, 1,  replace=False)[0]])
        
        ###4 motifs
        
        #length of value lists for four motifs is five (i.e., four positions + 
        #total length of sequence)
        if len(seq_dict[k1]) == 5:
            #get new position by adding half the distance between the first two motifs to
            #the first motif
            placeholder[k1] = seq_dict[k1][:4]
        
    return spacing_dict, placeholder

#%%

#os.chdir('C:/Users/cflor/Desktop/Myt1l/MPRA_design')
os.chdir('C:/Users/jdlab/Desktop/myt1l/library_design')
#os.chdir('C:/Users/Colin/Box/MYT1L/mpra_design')
#os.chdir('C:/Users/Colin/Desktop/myt1l/long_oligo_design')

#get sequences from fasta
e14_fa = np.loadtxt('e14_mod_bed.fa', dtype=object)
#e14_fa = np.loadtxt('C:/Users/cflor/Desktop/Jiayang_data/new_cutnrun/e14_mod_bed.fa', dtype=object)
e14_seq = e14_fa[1::2]
adult_fa = np.loadtxt('adult_pfc_bed_df.fa', dtype=object)
#adult_fa = np.loadtxt('C:/Users/cflor/Desktop/Jiayang_data/new_cutnrun/adult_pfc_bed_df.fa', dtype=object)
adult_seq = adult_fa[1::2]
#get sequence identifiers from fasta
e14_id = e14_fa[0::2]
adult_id = adult_fa[0::2]

#load e14 data
embryonic = pd.read_csv('mod_bed_df_logFC_e14.csv')
#embryonic = pd.read_csv('C:/Users/cflor/Desktop/Jiayang_data/new_cutnrun/mod_bed_df_logFC_e14.csv')
#embryonic.shape[0]
embryonic['fasta_id'] = [str('>' + x + ':' + str(y) + '-' + str(z)) for x,y,z in zip(embryonic['Chr'], embryonic['Start'], embryonic['End'])]

#add fasta sequence to e14 dataframe
chrom_add_seq = []
for i1 in embryonic['fasta_id']:
    for i2, i3 in zip(e14_id, e14_seq):
        if i1 == i2:
            chrom_add_seq.append(i3)            
embryonic['seq'] = chrom_add_seq

#load adult PFC data
adult_pfc = pd.read_csv('mod_bed_df_logFC_adult_pfc.csv')
#adult_pfc = pd.read_csv('C:/Users/cflor/Desktop/Jiayang_data/new_cutnrun/mod_bed_df_logFC_adult_pfc.csv')
#adult_pfc.shape[0]
adult_pfc['fasta_id'] = [str('>' + x + ':' + str(y) + '-' + str(z)) for x,y,z in zip(adult_pfc['Chr'], adult_pfc['Start'], adult_pfc['End'])]

#add fasta sequence to adult_pcf dataframe
chrom_add_seq = []
for i1 in adult_pfc['fasta_id']:
    for i2, i3 in zip(adult_id, adult_seq):
        if i1 == i2:
            chrom_add_seq.append(i3)            
adult_pfc['seq'] = chrom_add_seq

#%%

#get number of motifs and spacing for each sequence in the fasta files 
embryonic_motif_count, embryonic_motif_position = count_motif(embryonic['seq'], 'AASTT')
embryonic['motif_count'] = embryonic_motif_count
embryonic['motif_position'] = embryonic_motif_position

adult_motif_count, adult_motif_position = count_motif(adult_pfc['seq'], 'AASTT')
adult_pfc['motif_count'] = adult_motif_count
adult_pfc['motif_position'] = adult_motif_position


#cutoff changed on 4/21/23 to include more targets with 4 motifs
#embryonic_subset = embryonic.loc[embryonic['FDR'] <= 0.75]
#adult_pfc_subset = adult_pfc.loc[adult_pfc['FDR'] <= 0.75]

#combine data frames
#adult_embryonic = pd.concat([embryonic_subset, adult_pfc_subset])
adult_embryonic = pd.concat([embryonic, adult_pfc])
adult_embryonic.shape
#print('Concatenation of the two CUT&RUN datasets after FDR filtering (<= 0.75) results in a \ndata frame with {} rows and 2040 rows were expected.'.format(adult_embryonic.shape[0]))

#%%

#make sure fasta synonymous IDs are present
adult_embryonic['fasta_id'] = [str('>' + x + ':' + str(y) + '-' + str(z)) for x,y,z in zip(adult_embryonic['Chr'], adult_embryonic['Start'], adult_embryonic['End'])]

#keep some of the ones without a core motif along with those with 3 and 4 motifs
#adult_embryonic = adult_embryonic.loc[(adult_embryonic['motif_count'] == 0) | (adult_embryonic['motif_count'] == 3) | (adult_embryonic['motif_count'] == 4)]
#only want 4 now
adult_embryonic = adult_embryonic.loc[(adult_embryonic['motif_count'] == 1) | (adult_embryonic['motif_count'] == 2) | (adult_embryonic['motif_count'] == 3)]

#find CUT&RUN peak ranges
adult_embryonic['peak_range'] = adult_embryonic['End'] - adult_embryonic['Start']

filt_seq_dist = motif_distance(adult_embryonic['seq'])
adult_embryonic['motif_distance'] = filt_seq_dist

#for practical cloning purposes, let's look at targets <651bp
#adult_embryonic = adult_embryonic.loc[adult_embryonic['motif_distance'] < 651]
#print('After filtering for targets that have MYT1L motifs spaced by less than 651nt, there are {} targets remaining.'.format(adult_embryonic.shape[0]))
#for long oligo synthesis (360nt), let's look at targets <= 590bp, which would
#make a 400nt oligo with 30nt overlap, cut sites, my primers, and Twist primers
adult_embryonic = adult_embryonic.loc[adult_embryonic['motif_distance'] <= 594]
print(adult_embryonic.shape[0])


#what is the length distribution of targets without a motif?
zero_motif = adult_embryonic.loc[adult_embryonic['motif_count'] == 0]

#filter out targets without a motif
adult_embryonic = adult_embryonic.loc[adult_embryonic['motif_count'] > 0]

#need to add 'type' columns for bar plot below
#not included in this script
zero_motif['type'] = 'bound_no_motif'
adult_embryonic['type'] = 'bound_motif'

#filter targets without a motif based on peak length
#zero_motif = zero_motif.loc[zero_motif['peak_range'] <= 651]
zero_motif = zero_motif.loc[zero_motif['peak_range'] <= 594]
print("After filtering for targets that DON'T have MYT1L motifs, and the C&R peak is than 651nt, there are {} targets without a motif remaining.".format(zero_motif.shape[0]))

#add zero_motif with filter length back to main data frame the length should be 252
#based on filtering thus far (1/5/23)
adult_embryonic = pd.concat([adult_embryonic, zero_motif])
#print("Now there should be {} total targets, and there are {} targets being used.".format(290, adult_embryonic.shape[0]))
print("Now there should be {} total targets".format(adult_embryonic.shape[0]))
#%%

#read in annotated file
open_chrom_select_ann = pd.read_csv('open_chrom_select_annotated.txt', sep='\t')
#change some column names
open_chrom_select_ann = open_chrom_select_ann.rename(columns = {'PeakID (cmd=annotatePeaks.pl open_chrom_select.bed mm10)': 'PeakID', 'Nearest Ensembl': 'ensemble_gene_id'})

#should add sequence of these annotated open chromatin promoters that are unbound by MYT1L
#first need to generate fasta from open_chrom_select_annotated.txt by using:
    #cut -f2-4 open_chrom_select_annotated.txt | awk 'NR != 1' - | bedtools getfasta -fi ~/tobias/mm10.fa -bed - -fo open_chrom_select_annotated.fa
#first need to get sequence identifiers from fasta
#actually, I think this was done before doing the HOMER annotations above (open_chrom_select.fa)
#well maybe not, just run the 'cut' line above and genereate another fasta
open_chrom_select_ann_fa = np.loadtxt('open_chrom_select_annotated.fa', dtype=object)
#open_chrom_select_ann_fa = np.loadtxt('open_chrom_select.fa', dtype=object)
open_chrom_select_ann_id = open_chrom_select_ann_fa[0::2]
open_chrom_select_ann_seq = open_chrom_select_ann_fa[1::2]
open_chrom_select_ann['fasta_id'] = [str('>' + x + ':' + str(y) + '-' + str(z)) for x,y,z in zip(open_chrom_select_ann['Chr'], open_chrom_select_ann['Start'], open_chrom_select_ann['End'])]

#add open chromatin fasta sequences to data frame
chrom_add_seq = []
for i1 in open_chrom_select_ann['fasta_id']:
    for i2, i3 in zip(open_chrom_select_ann_id, open_chrom_select_ann_seq):
        if i1 == i2:
            chrom_add_seq.append(i3)            
open_chrom_select_ann['seq'] = chrom_add_seq


#need to add motif count column to open_chrom_select_ann before concatenting with adult_embryonic
open_chrom_select_ann['motif_count'] = 0
open_chrom_select_ann['type'] = 'unbound_no_motif'
#%%
#there would be 244? (or something like that) targets in the data frame, but some of these are targets 
#without a motif that were bound in the CUT&RUN data -> subset 50 of them randomly
#before concatenating so they don't get mixed up with the 50 unbound targets
zero_motif = adult_embryonic.loc[adult_embryonic['motif_count'] == 0]
target_select_zero = np.random.choice(zero_motif.shape[0], 50,  replace=False)
zero_motif = zero_motif.iloc[target_select_zero]
adult_embryonic = adult_embryonic.loc[adult_embryonic['motif_count'] > 0]
adult_embryonic = pd.concat([adult_embryonic, zero_motif])

#concatenate this with the CUT&RUN selected targets
adult_embryonic = pd.concat([adult_embryonic, open_chrom_select_ann])
adult_embryonic['peak_range'] = adult_embryonic['End'] - adult_embryonic['Start']

#get motif spacing for sequences with 3 and 4 motifs
#only concerned about 4 now (4/21/23)
#three_motifs = adult_embryonic.loc[adult_embryonic['motif_count'] == 3]
four_motifs = adult_embryonic.loc[adult_embryonic['motif_count'] == 4]

#three_motif_spacing = seq_spacing(three_motifs['seq'], 'AASTT')
four_motif_spacing = seq_spacing(four_motifs['seq'], 'AASTT')

#read in the filtered gene annotation file to get the coding sequence strand info
ccds = pd.read_csv('ccdsGene_annotated.txt', sep='\t')
ccds = ccds.rename(columns = {'Nearest Ensembl':'ensembl_gene_id', 'Strand':'mRNA_strand'})
#2/5/24: use stat and end to get info on where transcription actually starts
ccds = ccds[['Start', 'End', 'mRNA_strand', 'Gene Name', 'ensembl_gene_id']]
ccds = ccds.rename(columns = {'Start': 'gene_start', 'End': 'gene_end'})
ccds = ccds.drop_duplicates()

#upon merging, it looks like some of the sequences without a motif get dropped
#haven't looked into why that is yet (4/10/23)
#adult_embryonic_strand_script = pd.merge(adult_embryonic, ccds, on='Gene Name')
adult_embryonic_strand = pd.merge(adult_embryonic, ccds, on='Gene Name')
#columns = adult_embryonic_strand_script.columns
columns = adult_embryonic_strand.columns
#print(columns)

#I think this is the bed file for the original design (1/31/24)
#adult_embryonic_strand = pd.read_csv('adult_embryonic_strand_og.bed', sep = '\t', names = columns)
#print(adult_embryonic_strand['motif_count'].value_counts()[-1])

print('There is now this many elements with 4 and zero motifs.')
#print(adult_embryonic_strand_script['motif_count'].value_counts())
print(adult_embryonic_strand['motif_count'].value_counts())

#%%

#change directory depending on with which design I'm working
#os.chdir('594nt')

#print("There should be 89 targets that don't have a motif (from CUT&RUN and random open chromatin) and 62 targets with 4 motifs, \nand there are currently {} targets without a motif and {} targets with 4 motifs being used.".format(adult_embryonic_strand['motif_count'].value_counts()[0], adult_embryonic_strand['motif_count'].value_counts()[1]))

#if anything above is changed (i.e. the element length on 2/23/23),
#I need to generate a new adult_embryonic_strand_fa file
#will also need to put in mRNA_strand to have the correct orientation of everything
#which should be the 6th column, so just add blank columns at positions 4 and 5
#adult_embryonic_strand = adult_embryonic_strand_script
adult_embryonic_strand_for_bed = adult_embryonic_strand[['Chr', 'Start', 'End']]
adult_embryonic_strand_for_bed[4] = ''
adult_embryonic_strand_for_bed[5] = ''
adult_embryonic_strand_for_bed['Strand'] = adult_embryonic_strand['mRNA_strand']
#embryonic_strand.to_csv('adult_embryonic_strand.bed', sep = '\t', columns = ['Chr', 'Start', 'End'], header = False, index = False)
adult_embryonic_strand_for_bed.to_csv('adult_embryonic_strand_594.bed', sep = '\t', header = False, index = False)
#add -s option for strandedness
#actually don't want to use strand yet because weird stuff happens later
#2/2/24: not sure what I meant by "weird stuff" because it seems to be okay
#with -s flag later on...
#in linux: bedtools getfasta -fi ~/adult_pfc_tobias/mm10.fa -bed adult_embryonic_strand_630.bed -fo adult_embryonic_strand_630.fa -s
# bedtools getfasta -fi mm10.fa -bed adult_embryonic_strand_594.bed -fo adult_embryonic_strand_594.fa -s
#%%
#adult_embryonic_strand_fa = np.loadtxt('adult_embryonic_strand_rnd2.fa', dtype=object)
#adult_embryonic_strand_fa = np.loadtxt('adult_embryonic_strand_041923.fa', dtype=object)
#adult_embryonic_strand_fa = np.loadtxt('adult_embryonic_strand.fa', dtype=object)
adult_embryonic_strand_fa = np.loadtxt('adult_embryonic_strand_594.fa', dtype=object)

#the fasta id now has either (+) or (-) to denote strand, but I need to remove
#this so I don't have to modify anything else in the script
for i in range(0, len(adult_embryonic_strand_fa), 2):
    adult_embryonic_strand_fa[i] = adult_embryonic_strand_fa[i][:-3]

#need to change NaN to 0 in 'motif_distance' column for random ATAC sequences
#before running change_coordinates
adult_embryonic_strand['motif_distance'] = adult_embryonic_strand['motif_distance'].fillna(0)
#start_modifier, end_modifier, res_list, motif_list, fa_list = change_coordinates(adult_embryonic_strand, adult_embryonic_strand_fa[1::2], 'AASTT', 630)
start_modifier, end_modifier, res_list, motif_list, fa_list = change_coordinates_v2(adult_embryonic_strand, adult_embryonic_strand_fa[1::2], 'AASTT', 594)
adult_embryonic_strand['mod_start'] = start_modifier
adult_embryonic_strand['mod_end'] = end_modifier

#I think I need to do this here so that duplicates aren't put into the mod_coord_fa file
#mod_adult_embryonic_strand_rnd2 = adult_embryonic_strand.drop_duplicates(subset = 'PeakID')
mod_adult_embryonic_strand = adult_embryonic_strand.drop_duplicates(subset = 'PeakID')
mod_adult_embryonic_strand.to_csv('mod_adult_embryonic_strand_594.csv')

#start here is looking into design to read on metadata from previous runs
#check that working directory is correct first
#os.getcwd()
#mod_adult_embryonic_strand = pd.read_csv('mod_adult_embryonic_strand.csv')
#mod_adult_embryonic_strand = pd.read_csv('mod_adult_embryonic_strand_rnd2.csv')
#mod_adult_embryonic_strand = pd.read_csv('mod_adult_embryonic_strand_630.csv')

#need to generate sequences that match the new start and ends, but also need to
#include mRNA_strand (4/19/23)
#mod_adult_embryonic_strand_for_bed = mod_adult_embryonic_strand_rnd2[['Chr', 'mod_start', 'mod_end']]
mod_adult_embryonic_strand_for_bed = mod_adult_embryonic_strand[['Chr', 'mod_start', 'mod_end']]
mod_adult_embryonic_strand_for_bed[4] = ''
mod_adult_embryonic_strand_for_bed[5] = ''
mod_adult_embryonic_strand_for_bed['Strand'] = mod_adult_embryonic_strand['mRNA_strand']
mod_adult_embryonic_strand_for_bed.to_csv('adult_embryonic_strand_mod_coord_594.bed', sep = '\t', index = False, header = False)
#mod_adult_embryonic_strand_for_bed.to_csv('adult_embryonic_strand_mod_coord_rnd2.bed', sep = '\t', index = False, header = False)
#mod_adult_embryonic_strand.to_csv('adult_embryonic_strand_mod_coord.bed', sep = '\t', columns = ['Chr', 'mod_start', 'mod_end'], index = False, header = False)
#%%
#in linux: bedtools getfasta -fi ~/adult_pfc_tobias/mm10.fa -bed adult_embryonic_strand_mod_coord_630.bed -fo adult_embryonic_strand_mod_coord_630.fa -s
#(4/19/23) in linux: bedtools getfasta -fi ~/tobias/mm10.fa -bed adult_embryonic_strand_mod_coord.bed -fo adult_embryonic_strand_mod_coord_041923.fa -s
#mod_coord_fa = np.loadtxt('adult_embryonic_strand_mod_coord_041923.fa', dtype = object)
#mod_coord_fa = np.loadtxt('adult_embryonic_strand_mod_coord_rnd2.fa', dtype = object)
mod_coord_fa = np.loadtxt('adult_embryonic_strand_mod_coord_594.fa', dtype = object)
#adult_embryonic_strand_mod_coord = pd.read_csv('mod_adult_embryonic_strand_rnd2.csv')

#%%
#somehow I'm losing sequences with motifs
#len(seq_pos(mod_coord_fa, 'AASTT'))
#trying to figure it out here
count = 0
for i1, i2, i3, i4, i5, i6 in zip(mod_adult_embryonic_strand['fasta_id'], mod_adult_embryonic_strand['mod_start'], mod_adult_embryonic_strand['mod_end'], mod_adult_embryonic_strand['seq'], mod_adult_embryonic_strand['coord_shift_seq'], mod_adult_embryonic_strand['motif_position']):
    og_seq = Seq(str.upper(i4))
    shift_seq = Seq(str.upper(i5))
    res1 = SeqUtils.nt_search(str.upper(str(og_seq)), Seq('AASTT'))
    res2 = SeqUtils.nt_search(str.upper(str(shift_seq)), Seq('AASTT'))
    if len(res1) != len(res2):
        print(i1, i2, i3, i6)
        count += 1
count
#%%

#again, the fasta id now has either (+) or (-) to denote strand, but I need to remove
#this so I don't have to modify anything else in the script
for i in range(0, len(mod_coord_fa), 2):
    mod_coord_fa[i] = mod_coord_fa[i][:-3]
    
#need add these seqs to meta data
mod_adult_embryonic_strand['coord_shift_seq'] = 'NA'
for i in range(0, len(mod_coord_fa), 2):
    coord_split = mod_coord_fa[i].split(':')[-1]
    start_end = coord_split.split('-')
    #print(coord_split)
    #print(start_end)
    #print(adult_embryonic_strand.loc[(adult_embryonic_strand['mod_start'] == int(start_end[0])) & (adult_embryonic_strand['mod_end'] == int(start_end[1])), mod_coord_fa[i+1]])
    #break
    mod_adult_embryonic_strand.loc[(mod_adult_embryonic_strand['mod_start'] == int(start_end[0])) & (mod_adult_embryonic_strand['mod_end'] == int(start_end[1])), 'coord_shift_seq'] = mod_coord_fa[i+1]
    
#mod_adult_embryonic_strand.to_csv('adult_embryonic_mod_coord_seq.bed', sep = '\t', index = False)

##########################################################################
#I think I need to remove duplicate entries here because it screws up the#
#perturbation function later    (2/21/23)                                #
##########################################################################
#https://stackoverflow.com/questions/12926898/numpy-unique-without-sort
#drop duplicates in fasta object
indexes = np.unique(mod_coord_fa, return_index=True)[1]
mod_coord_fa = [mod_coord_fa[index] for index in sorted(indexes)]

#print('After filtering for duplicate sequences in the fasta file, there should be 145 sequences, \nand there are {0} in the current set. Therefore, the metadata should have {0} targets, and there are {1}.'.format(int(len(mod_coord_fa)/2), mod_adult_embryonic_strand.shape[0]))
mod_adult_embryonic_strand.shape[0]
mod_adult_embryonic_strand['motif_count'].value_counts()

#%%
# subset to 1, 2, or 3 motifs for new design (9/12/25)
#mod_adult_embryonic_strand = mod_adult_embryonic_strand.loc[(mod_adult_embryonic_strand['motif_count'] == 1) | (adult_embryonic['motif_count'] == 2) | (adult_embryonic['motif_count'] == 3),]
# mod_adult_embryonic_strand = pd.concat([mod_adult_embryonic_strand.loc[mod_adult_embryonic_strand['motif_count'] == 1,],
#                                         mod_adult_embryonic_strand.loc[mod_adult_embryonic_strand['motif_count'] == 2,],
#                                         mod_adult_embryonic_strand.loc[mod_adult_embryonic_strand['motif_count'] == 3,]])
mod_adult_embryonic_strand_1 = mod_adult_embryonic_strand.loc[mod_adult_embryonic_strand['motif_count'] == 1,]
mod_adult_embryonic_strand_2 = mod_adult_embryonic_strand.loc[mod_adult_embryonic_strand['motif_count'] == 2,]
mod_adult_embryonic_strand_3 = mod_adult_embryonic_strand.loc[mod_adult_embryonic_strand['motif_count'] == 3,]
#%%
# cutoffs for 1, 2, and 3 motifs for scrambled design 9/16/25
mod_adult_embryonic_strand_filtered_1 = mod_adult_embryonic_strand_1.loc[(mod_adult_embryonic_strand_1['logFC_genotypeHet'] >= 0.3) | (mod_adult_embryonic_strand_1['logFC_genotypeHet'] <= -0.3) | (mod_adult_embryonic_strand_1['logFC'] >= 0.35) | (mod_adult_embryonic_strand_1['logFC'] <= -0.35)]
mod_adult_embryonic_strand_filtered_2 = mod_adult_embryonic_strand_2.loc[(mod_adult_embryonic_strand_2['logFC_genotypeHet'] >= 0.15) | (mod_adult_embryonic_strand_2['logFC_genotypeHet'] <= -0.15) | (mod_adult_embryonic_strand_2['logFC'] >= 0.35) | (mod_adult_embryonic_strand_2['logFC'] <= -0.35)]
mod_adult_embryonic_strand_filtered_3 = mod_adult_embryonic_strand_3.loc[(mod_adult_embryonic_strand_3['logFC_genotypeHet'] >= 0.3) | (mod_adult_embryonic_strand_3['logFC_genotypeHet'] <= 0.2) | (mod_adult_embryonic_strand_3['logFC'] >= 0.35) | (mod_adult_embryonic_strand_3['logFC'] <= -0.35)]
print(f'1-motif filtered DF row count:{mod_adult_embryonic_strand_filtered_1.shape[0]}')
print(f'2-motif filtered DF row count:{mod_adult_embryonic_strand_filtered_2.shape[0]}')
print(f'3-motif filtered DF row count:{mod_adult_embryonic_strand_filtered_3.shape[0]}')
#%%
# combine filtered 1, 2, and 3 motif DFs
filtered_123 = pd.concat([mod_adult_embryonic_strand_filtered_1, mod_adult_embryonic_strand_filtered_2, mod_adult_embryonic_strand_filtered_3])
#%%
#somehow, >chr7:64873108-64873910 isn't being removed earlier and is being 
#duplicated in perturb_3 with a sequence as the fasta_id (4/19/23)
#I think this is fixed now (4/20/23)

#drop duplicate rows in metadata dataframe
#probably should have done this before now, but I don't really think it matters
#well, I think it does matter so I'm moving this earlier; before making the
#mod_coord_fa file
#mod_adult_embryonic_strand = adult_embryonic_strand.drop_duplicates(subset = 'PeakID')


###############################
###############################
###############################
#this still needs work (3/10/23)
#completed on 4/21/23
#generate shuffled sequences before generating all perturbed sequences
#picked_seqs = [list(x) for x in mod_adult_embryonic_strand['seq']]
#need to use coord_shift_seq so that everything is 650nt
# picked_seqs = [list(x) for x in mod_adult_embryonic_strand['coord_shift_seq']]
picked_seqs = [list(x) for x in filtered_123['coord_shift_seq']]
seq_names = ['>' + str(chrom) + ':' + str(start) + '-' + str(end) for chrom,start,end in zip(filtered_123.Chr, filtered_123.mod_start, filtered_123.mod_end)] # filtered_123['fasta_id']
#shuffled = [''.join(random.sample(x, len(x))) for x in picked_seqs]
#count_motif(shuffled, 'AASTT')[1]
check_count = 0
all_shuffled = [] 
shuf_name = []
while check_count < len(picked_seqs):
    #picked_seqs = mod_adult_embryonic_strand['seq']
    #picked_seqs = mod_adult_embryonic_strand['coord_shift_seq']
    #seq_names = mod_adult_embryonic_strand['fasta_id']
    for i1, i2 in zip(picked_seqs, seq_names):
        motif_check = True
        while motif_check:
            shuffled = ''.join(random.sample(i1, len(i1)))
            if sum(count_motif(shuffled, 'AASTT')[0]) == 0:
                motif_check = False
                check_count += 1
                all_shuffled.append(shuffled)
                shuf_name.append(i2 + '_shuffled')
len(all_shuffled)
len(shuf_name)
shuffled = pd.DataFrame({'fasta_id': shuf_name, 'shuffled_seq': all_shuffled})

print('Shuffling these sequences generates {} new sequences, which should be the same number.'.format(shuffled.shape[0]))
#%%

###############################
###############################
###############################

#three_motif_dict, four_motif_dict = seq_position(mod_coord_fa, 'AASTT')
#only using 4 motifs now (4/21/23)
#four_motif_dict = seq_position(mod_coord_fa, 'AASTT')
#four_motif_dict = seq_pos(mod_coord_fa, 'AASTT')

# To use the methodology that I've already written for the 1, 2, and 3 motif elements
# I'll need to generate lists that resemble mod_coord_fa (i.e. alternate coordinate and sequence in a list)

def gen_mod_coord_fa_list(names, seqs):
    mod_coord_list = []
    for name,seq in zip(names, seqs):
        mod_coord_list.append(name)
        mod_coord_list.append(seq)
    return mod_coord_list
mod_coord_fa_test = gen_mod_coord_fa_list(seq_names, filtered_123['coord_shift_seq'])
#mod_coord_fa_2 = []
#mod_coord_fa_3 = []
#%%
for i in range(1, len(mod_coord_fa_test), 2):
    if len(mod_coord_fa_test[i]) != 594:
        print(mod_coord_fa_test[i-1])
#%%
motif1_dict, motif2_dict, motif3_dict = seq_pos(mod_coord_fa_test, 'AASTT')
#motif2_dict = seq_pos(mod_coord_fa_2, 'AASTT')
#motif3_dict = seq_pos(mod_coord_fa_3, 'AASTT')
#%%
# load in the unperturbed sequences from the original design that have motif
# positions annotated in column intactMotifs and add them to respective dictionaries
# intactMotifs is currently in the form (320_387_512) and needs to be changed
# to a list of integers for values of dictionary
# ID column will be the dictionary keys
ogSeqs = pd.read_csv('ref_seqs_v2_excerpt.txt', sep = '\t')
motif6_dict = {}
motif5_dict = {}
motif4_dict = {}
motif0_dict = {} # this will have ID:sequence key,values since it won't go through perturbation scheme
for seqID, seq, position in zip(ogSeqs.ID, ogSeqs.seq, ogSeqs.intactMotifs):
    modPosition = position[1:-1]
    if modPosition == '':
        motif0_dict[seqID] = seq
    else:
        # there are none with 1 motif in OG design and 6 is the most
        if len(modPosition.split('_')) == 2 and seqID not in motif2_dict.keys():
            motif2_dict[seqID] = [int(x) for x in modPosition.split('_')]
        elif len(modPosition.split('_')) == 3 and seqID not in motif3_dict.keys():
            motif3_dict[seqID] = [int(x) for x in modPosition.split('_')]
        elif len(modPosition.split('_')) == 4 and seqID not in motif4_dict.keys():
            motif4_dict[seqID] = [int(x) for x in modPosition.split('_')]
        elif len(modPosition.split('_')) == 5 and seqID not in motif5_dict.keys():
            motif5_dict[seqID] = [int(x) for x in modPosition.split('_')]
        elif len(modPosition.split('_')) == 6 and seqID not in motif6_dict.keys():
            motif6_dict[seqID] = [int(x) for x in modPosition.split('_')]

#%%
#check where SP1 motif are before adding MYT1L motifs
#after inserting MYT1L motifs, check against this to see if any SP1 motfs were lost
#sp1_motifs_counts, sp1_motif_positions = count_motif(mod_coord_fa, 'CMCGCCY')

#placeholder dicts store positions to insert MYT1L motifs
#don't need to run 'add_motif_position()' anymore since I'm not adding motifs (4/10/23)
#spacing_dict_3, placeholder_3 = add_motif_position(three_motif_dict)
#spacing_dict_4, placeholder_4 = add_motif_position(four_motif_dict)

#look at motif position distribution
#all_placeholders = {} 
#all_placeholders.update(placeholder_3)
#all_placeholders.update(placeholder_4)

#all_positions = []
#for x in all_placeholders.values():
#    all_positions += x

#sns.distplot(a=all_positions, kde=False, hist=True, bins=50, color='purple', hist_kws={"edgecolor": 'black'})
#sns.distplot(a=all_positions, kde=True, hist=False, bins=50, color='purple', hist_kws={"edgecolor": 'white'})

#n_bins = 200
#all_positions = [[y for y in all_placeholders[x]] for x in all_placeholders.keys()]
#n, bins, patches = plt.hist(all_positions, n_bins, facecolor='blue', alpha=.8, label=('Motif position distribution'))
#plt.xlabel('Distance (bp)') 
#plt.ylabel('Count')  
#plt.title('Motif position distribution') 

#%%
# need to generate fasta-like lists for perturbations() function for each dictionary
def genSplitMotifFasta(dictionary, fa):
    faReturn = []
    for key in dictionary.keys():
        for idx in range(0,len(fa),2):
            if key == fa[idx]:
                faReturn.append(fa[idx])
                faReturn.append(fa[idx+1])
    return faReturn
#%%
# make OG fasta-like list
OGfasta = gen_mod_coord_fa_list(ogSeqs.ID, ogSeqs.seq)
#%%
# then make concatenated fasta-like list to use for everything since some of
# the OG sequences went into dictionaries other than motif4_dict
fullFasta = mod_coord_fa_test + OGfasta
#%%
for i in range(1, len(fullFasta), 2):
    if len(fullFasta[i]) != 594:
        print(fullFasta[i-1])

#%%
motif1_fa = genSplitMotifFasta(motif1_dict, fullFasta)
motif2_fa = genSplitMotifFasta(motif2_dict, fullFasta)
motif3_fa = genSplitMotifFasta(motif3_dict, fullFasta)
motif4_fa = genSplitMotifFasta(motif4_dict, fullFasta)
motif5_fa = genSplitMotifFasta(motif5_dict, fullFasta)
motif6_fa = genSplitMotifFasta(motif6_dict, fullFasta)
#%%
def checkSeqLen(seqList):
    for i in range(1, len(seqList), 2):
        if len(seqList[i]) != 594:
            print(seqList[i-1])
#%%
checkSeqLen(motif1_fa)
checkSeqLen(motif2_fa)
checkSeqLen(motif3_fa)
checkSeqLen(motif4_fa)
checkSeqLen(motif5_fa)
checkSeqLen(motif6_fa)
#%%
# fasta lists should be 2x length of dictionaries
def assertLen(fa, dictionary, name):
    assert int(len(fa)/2) != int(len(dictionary)), f'Length mismatch in {name}'
    
#%%

#%%

#after my thesis proposal meeting, it was suggested that I just modify one
#nucleotide in the motif so that overlapping motifs aren't disrupted, which
#makes sense since these will still exist when MYT1L concentrations are lower
#in vivo, and when binding is reduced in het lof, the effect will be (hopefully)
#recapitulated if the overlapping motifs are retained
#therefore, I'll use AAGTT -> ACGTT or reverse complement AACTT -> AACGT (4/6/23)

def perturbations(positions, fa):
    
    """
    Fixed version that preserves original logic with correct sequence lengths
    """
    new_seqs = {}  # keys are coordinates, and values are sequences with perturbed motifs
    
    for k, v in positions.items():
        for seq in range(len(fa)):
            # keys are fasta IDs; match this in fasta file then use sequence 
            # from next line (+1 to index)
            if k == fa[seq]:
                original_seq = fa[seq+1]
                
                # need to add index 0 to beginning of each list of indexes 
                v_with_zero = [0] + v
                
                # CRITICAL FIX: The original code uses zip_longest which creates one extra None
                # We need to handle this properly without adding the sequence end
                start, end = tee(v_with_zero)
                next(end)
                
                # seq_split is a list of the sequence portions split by the 
                # indexes in the values of the dictionary
                seq_split = []
                for i, j in zip_longest(start, end):
                    if j is None:
                        # This handles the final segment from the last position to the end
                        fragment = str.upper(original_seq[i:])
                    else:
                        fragment = str.upper(original_seq[i:j])
                    seq_split.append(fragment)
                
                # Verify reconstruction works
                test_reconstruction = ''.join(seq_split)
                if len(test_reconstruction) != len(original_seq):
                    print(f"ERROR: Length mismatch for {k}: expected {len(original_seq)}, got {len(test_reconstruction)}")
                    continue
                
                # generate sequences without any motifs (scrambled version -> GTATT)
                new_seqs[k + ';' + str(0)] = seq_split[0] + ''.join(['GTATT' + x[5:] if len(x) >= 5 and x[:5] == 'AAGTT' else 'AATAC' + x[5:] if len(x) >= 5 and x[:5] == 'AACTT' else x for x in islice(seq_split, 1, None)])
                
                # Get the actual motif positions (excluding the added 0 and the implicit end)
                motif_positions = v  # These are the original positions
                
                # Generate all combination sizes from 1 to the number of motifs
                for combo_size in range(1, len(motif_positions) + 1):
                    motif_combos = list(combinations(motif_positions, combo_size))
                    
                    # Create the decision dictionary for this combination size
                    combo_dict = {}
                    for combo in motif_combos:
                        combo_dict[combo] = []
                        for pos in motif_positions:
                            if pos in combo:
                                combo_dict[combo].append('yes')
                            else:
                                combo_dict[combo].append('no')
                    
                    # Generate sequences for each combination
                    for combo, decisions in combo_dict.items():
                        # Build the sequence using the original logic
                        # The decisions list corresponds to motif_positions in order
                        # seq_split[1:] corresponds to the fragments starting from each motif position
                        
                        result_parts = [seq_split[0]]  # Start with the first fragment
                        
                        # Process each motif-containing fragment
                        motif_fragments = list(islice(seq_split, 1, None))
                        
                        for fragment, decision in zip(motif_fragments, decisions):
                            if len(fragment) >= 5:
                                if decision == 'yes':
                                    # Keep the original motif
                                    if fragment[:5] == 'AAGTT' or fragment[:5] == 'AACTT':
                                        result_parts.append(fragment)
                                    else:
                                        result_parts.append(fragment)
                                else:
                                    # Scramble the motif
                                    if fragment[:5] == 'AAGTT':
                                        result_parts.append('GTATT' + fragment[5:])
                                    elif fragment[:5] == 'AACTT':
                                        result_parts.append('AATAC' + fragment[5:])
                                    else:
                                        result_parts.append(fragment)
                            else:
                                result_parts.append(fragment)
                        
                        # Create the sequence ID - use the combo tuple as the identifier
                        new_seqs[k + ';' + str(combo)] = ''.join(result_parts)
    
    return new_seqs
#%%             
#perturb_1 = perturbations(motif1_dict, fullFasta)
perturb_1 = perturbations(motif1_dict, motif1_fa)
#perturb_2 = perturbations(motif2_dict, fullFasta)
perturb_2 = perturbations(motif2_dict, motif2_fa)
#perturb_3 = perturbations(motif3_dict, fullFasta)
perturb_3 = perturbations(motif3_dict, motif3_fa)
#perturb_4 = perturbations(motif4_dict, fullFasta)
perturb_4 = perturbations(motif4_dict, motif4_fa)
#perturb_5 = perturbations(motif5_dict, fullFasta)
perturb_5 = perturbations(motif5_dict, motif5_fa)
#perturb_6 = perturbations(motif6_dict, fullFasta)
perturb_6 = perturbations(motif6_dict, motif6_fa)

#print('{0} perturbed sequences were generated from {1} genomic sequences, \nand 780 and 52 were expected, respectively.'.format(len(perturb_4), len(four_motif_dict)))
print('{0} perturbed sequences were generated from {1} genomic sequences.'.format(len(perturb_1), len(motif1_dict)))
print('{0} perturbed sequences were generated from {1} genomic sequences.'.format(len(perturb_2), len(motif2_dict)))
print('{0} perturbed sequences were generated from {1} genomic sequences.'.format(len(perturb_3), len(motif3_dict)))
print('{0} perturbed sequences were generated from {1} genomic sequences.'.format(len(perturb_4), len(motif4_dict)))
print('{0} perturbed sequences were generated from {1} genomic sequences.'.format(len(perturb_5), len(motif5_dict)))
print('{0} perturbed sequences were generated from {1} genomic sequences.'.format(len(perturb_6), len(motif6_dict)))
#as of 4/21/23, there are 780 "designed" elements and 52 genomic elements
#%%
def checkLen(dictionary):
    for key in dictionary.keys():
        if len(dictionary[key]) != 594:
            print(key)
#%%
checkLen(perturb_1)
checkLen(perturb_2)
checkLen(perturb_3)
checkLen(perturb_4)
checkLen(perturb_5)
checkLen(perturb_6)
#%%
# load OG shuffled and open chromatin controls to get total number of elements thus far
#openChrom = pd.read_csv('openChrom.txt', sep = '\t') # just IDs
#actually want to read in as a list
openChromID = []
with open('openChrom.txt', 'r') as f:
    for line in f:
        line = line.rstrip()
        openChromID.append(line)
# full refSeqs file from OG design needed to get old shuffled ID/seqs as well
# as the open chromatin sequences
ogFull = pd.read_csv('ref_seqs_v4.txt', sep = '\t')
OGshuffled = ogFull.loc[ogFull['ID'].str.contains('shuffled')]
print(f'There are {len(perturb_1)+len(perturb_2)+len(perturb_3)+len(perturb_4)+len(perturb_5)+len(perturb_6)+len(motif0_dict)+shuffled.shape[0]+OGshuffled.shape[0]+len(openChromID)} total sequences: intact + perturbed + 0-motif controls + shuffled')
#%%
# make dictionaries for open chromatin and OG shuffled
OGshuf = {k:v for k,v in zip(OGshuffled.ID, OGshuffled.seq)}
openChrom = {}
for ID in openChromID:
    for fullID, seq in zip(ogFull.ID, ogFull.seq):
        if ID == fullID:
            openChrom[ID] = seq
#%%
# make shuffled dictionary (new design)
shufDict = {x:y for x,y in zip(shuffled.fasta_id, shuffled.shuffled_seq)}
#%%
# control sequence perturbations were made in an alternative script
# load it here
controls = pd.read_csv('controls.txt', sep = '\t')
controlDict = {x:y for x,y in zip(controls.ID, controls.seq)}
#%%
# make dictionaries for unperturbed sequences
def unperturbedDictGenerator(fa):
    unpertDict = {}
    for idx in range(0, len(fa), 2):
        unpertDict[fa[idx]] = fa[idx+1]
    return unpertDict
#%%
motif1_dict_fa = unperturbedDictGenerator(motif1_fa)
motif2_dict_fa = unperturbedDictGenerator(motif2_fa)
motif3_dict_fa = unperturbedDictGenerator(motif3_fa)
motif4_dict_fa = unperturbedDictGenerator(motif4_fa)
motif5_dict_fa = unperturbedDictGenerator(motif5_fa)
motif6_dict_fa = unperturbedDictGenerator(motif6_fa)
#%%
# combine all dictionaries
# allSeqs_wo_synthetic = {**motif0_dict, **motif1_dict_fa, **motif2_dict_fa, **motif3_dict_fa,
#                         **motif4_dict_fa, **motif5_dict_fa, **motif6_dict_fa, **perturb_1, 
#                         **perturb_2, **perturb_3, **perturb_4, **perturb_5, 
#                         **perturb_6, **shufDict, **OGshuf, **openChrom, **controlDict}
allSeqs_wo_synthetic = {**motif0_dict, **motif5_dict_fa, **motif6_dict_fa, 
                        **perturb_1, **perturb_2, **perturb_3, **perturb_4, 
                        **shufDict, **OGshuf, **openChrom, **controlDict}
print(f'There are {len(allSeqs_wo_synthetic)} sequences without synthetic design.')
# when splitting sequences for ordering, I'll need to separate the 7xMotif 
# sequences from the longer fragments since I am planning to order them 
# as tandem elements along with the other synthetic elements
#%%
# lines 1268 and 1305 are not equal because most of the open chromatin sequences
# exist in the motif0_dict
count = 0
allSeqs_wo_synthetic_check = {**motif0_dict, **motif1_dict, **motif2_dict, **motif3_dict, 
                        **motif4_dict, **motif5_dict, **motif6_dict, **perturb_1, 
                        **perturb_2, **perturb_3, **perturb_4, **perturb_5, 
                        **perturb_6, **shufDict, **OGshuf}
for key in openChrom.keys():
    if key in allSeqs_wo_synthetic_check.keys():
        count += 1
count
#%%
# check for known motif enrichment as a starting point for designing synthetic sequences
with open('seqs_for_meme.txt', 'w') as f:
    for i in fullFasta:
        f.write(i + '\n')
#%%
# modified version of the 7xMotif scrambled v1 with 5 scrammbled motifs -> AGTATTA
# with 9nt spacing between all (CTACAGCTG) flanked 5' and 3' with GAGAATTCAGATCTGG
# total length is 103nt
# synthBase = ['>syntheticBase', 'GAGAATTCAGATCTGGAGTATTACTACAGCTGAGTATTACTACAGCTGAGTATTACTACAGCTGAGTATTACTACAGCTGAGTATTAGAGAATTCAGATCTGG']
# MYT1Lmotif = 'AAAGTTT'
# SPmotif = 'GGGCGGG' 
# DLX2motif = 'ATAATTA'
# JUNBmotif = 'TGACTCA'
# NEUROD1 = 'CAGATGG'
# #%%
# # annotate scrammbled motif positions in synthetic base element
# synthBasePos = seq_pos(synthBase, 'AGTATTA')

############################################
## synthetic design is now its own script ##
############################################


#%%
#manual checking for a single sequence
#for k in perturb_4.keys():
#    if '>chr16:30064805-3006545' in k:
#        print(k, perturb_4[k])
        

#as of 3/17/23, it looks like the perturbations functions is redundantly adding
#sequences. The function below checks that.
def check_duplicates(item):
    test_final = []
    redundant = []
    for i in item:
    #for k,v in item.items():
        #print(v)
        #break
        if i not in test_final:
            test_final.append(i)
        else:
            redundant.append(i)
    return test_final, redundant

#unique3, redundant3 = check_duplicates(perturb_3.values())
#print(len(unique3), len(redundant3))
#len(perturb_3)
#unique4, redundant4 = check_duplicates(perturb_4.values())
unique4, redundant4 = check_duplicates(allSeqs_wo_synthetic.values())
if len(unique4) == len(unique4):
    print('All perturbed sequences are unique, and there are no redundancies.')
#len(unique4), len(redundant4))

#%%
# check that all unperturbed seqs are present
def checkUnpert(motifDict, allDict):
    for i in motifDict.keys():
        keySplit = [x.split(';')[0] for x in allDict.keys()]
        if i in keySplit:
            pass
        else:
            print(i)
#%%
checkUnpert(motif0_dict, allSeqs_wo_synthetic)
checkUnpert(motif1_dict, allSeqs_wo_synthetic)
checkUnpert(motif2_dict, allSeqs_wo_synthetic)
checkUnpert(motif3_dict, allSeqs_wo_synthetic)
checkUnpert(motif4_dict, allSeqs_wo_synthetic)
checkUnpert(motif5_dict, allSeqs_wo_synthetic)
checkUnpert(motif6_dict, allSeqs_wo_synthetic)

#%%

#okay, I think the outputs are correct now after adding the np.unique stuff
#around line 500, but probably more so because dropping duplicates in data frame
#before generating the .fa file being used for generating perturbations

#now I need to add the endogenous sequences to all of the perturbed sequences
#and generate a metadata file
#i.e. add perturb_1-4 to adult_embryonic_strand
#adult_embryonic_strand had the duplicate sequences removed just after the fasta
#object did, so it should be fine to just add everything together

#convert dictionaries to dataframes
#after resetting index, I'm renaming former index column to 'fasta_id' so these
#can be concatenated with main metadata
#perturb_3_df = pd.DataFrame.from_dict(perturb_3, orient = 'index').reset_index().rename(columns = {'index': 'fasta_id', 0: 'seq'})
#perturb_4_df = pd.DataFrame.from_dict(perturb_4, orient = 'index').reset_index().rename(columns = {'index': 'fasta_id', 0: 'seq'})
allSeqs_wo_syntheticDF = pd.DataFrame.from_dict(allSeqs_wo_synthetic, orient = 'index').reset_index().rename(columns = {'index': 'fasta_id', 0: 'seq'})
allSeqs_wo_syntheticDF.to_csv('Lib2_refseqs.txt', sep = '\t', index = False)
#first, let's fill in Chr, Start, and End (use str.split() on fasta_id column)
#probably also need PeakID to run through HOMER annotation
def gen_chr_start_end(df, ids, name):
        
    #peak_id = [str(name)+str(x) for x in range(ids)]
    peak_id = [str(name)+'-'+str(x) for x in range(ids)]
    fasta_id_chr = []
    fasta_id_start = []
    fasta_id_end = []
    for i in df['fasta_id']:
        i = i.split(';')[0]
        chrom = i.split(':')[0]
        start_end = i.split(':')[1]
        fasta_id_chr.append(chrom[1:])
        fasta_id_start.append(start_end.split('-')[0])
        fasta_id_end.append(start_end.split('-')[1])
        
    return peak_id, fasta_id_chr, fasta_id_start, fasta_id_end

#the 4x commented lines were commented out on 2/1/24 because I made csv files
#to read in for these objects so things don't get changed around

#perturb_3_df['PeakID'], perturb_3_df['Chr'], perturb_3_df['Start'], perturb_3_df['End'] = gen_chr_start_end(perturb_3_df, perturb_3_df.shape[0], 'perturb_3')
perturb_4_df['PeakID'], perturb_4_df['Chr'], perturb_4_df['Start'], perturb_4_df['End'] = gen_chr_start_end(perturb_4_df, perturb_4_df.shape[0], 'perturb_4')

#also need strand for annotatePeaks.pl
#arbitrarily use '+' strand
#perturb_3_df['Strand'] = '+'
perturb_4_df['Strand'] = '+'
#perturb_4_df['Strand'] = 'NA'
#perturb_4_df_strand = []
#for i1, i2, i3, i4 in zip(mod_adult_embryonic_strand['Chr'], mod_adult_embryonic_strand['mod_start'], mod_adult_embryonic_strand['mod_end'], mod_adult_embryonic_strand['mRNA_strand']):
#    for i5, i6, i7 in zip(perturb_4_df['Chr'], perturb_4_df['Start'], perturb_4_df['End']):
#        if i1 == i5 and i2 == i6 and i3 == i7:
#            perturb_4_df_strand.append()

#actually, I think I need to run each perturb df through HOMER separately to 
#generate all columns first then read them back in and concatenate everything
#perturb_3_df.to_csv('perturb_3_df.txt', sep = '\t', columns = ['PeakID', 'Chr', 'Start', 'End', 'Strand'], header = False, index = False)
perturb_4_df.to_csv('perturb_4_df_rnd2.txt', sep = '\t', columns = ['PeakID', 'Chr', 'Start', 'End', 'Strand'], header = False, index = False)
#in linux: annotatePeaks.pl perturb_4_df_rnd2.txt mm10 > perturb_4_df_annotated_rnd2.txt

#perturb_3_df_annotated = pd.read_csv('perturb_3_df_annotated.txt', sep = '\t')
#perturb_3_df_annotated = perturb_3_df_annotated.rename(columns = {perturb_3_df_annotated.columns[0]: 'PeakID', 'Nearest Ensembl': 'ensemble_gene_id'})
#perturb_3_df = pd.merge(perturb_3_df_annotated, perturb_3_df, on = 'PeakID')

perturb_4_df = pd.read_csv('perturb_4_df_rnd2.txt', sep = '\t', names = ['PeakID', 'Chr', 'Start', 'End', 'Strand'])

perturb_4_df_annotated = pd.read_csv('perturb_4_df_annotated_rnd2.txt', sep = '\t')
perturb_4_df_annotated = perturb_4_df_annotated.rename(columns = {perturb_4_df_annotated.columns[0]: 'PeakID', 'Nearest Ensembl': 'ensemble_gene_id'})
perturb_4_df = pd.merge(perturb_4_df_annotated, perturb_4_df, on = 'PeakID')

#all_seqs = pd.concat([mod_adult_embryonic_strand, perturb_3_df, perturb_4_df])
all_seqs = pd.concat([mod_adult_embryonic_strand, perturb_4_df])
#size of the dataframe now should be...
#print('Combining the genomic loci with the perturbed sequences yeilds {} total sequences, \nand we expected 925.'.format(all_seqs.shape[0]))
print('Combining the genomic loci with the perturbed sequences yeilds {} total sequences.'.format(all_seqs.shape[0]))
#all_seqs.shape[0] #got 924 (4/21/23)

#save the dataframe as a csv to check it out
#all_seqs.to_csv('metadata_rnd2.csv', index = False)

#%%

#fill empty (i.e na values) coord_shift_seq with seqs and make sure they are all 650nt
#https://stackoverflow.com/questions/62429594/pandas-if-column-value-is-empty-then-insert-value-from-another-column-in-the-sa
all_seqs['mod_seqs'] = '' #need to create the empty column first for line
#below to work properly
all_seqs['mod_seqs'] = all_seqs['coord_shift_seq'].fillna(all_seqs['seq'])

#actually want this column in output for metadata
#all_seqs.to_csv('metadata_rnd2.csv', index = False)

#looks like some indexes appear multiple times -> reindex
#use drop=True to avoid old index column becoming a new column
#all_seqs = all_seqs.reset_index(drop = True)
#need to make all values in PeakID same dtype (str) to be able to sort
#currently (as of 4/21/23), the perturb seqs start at index 144
##############################################
#for round 2 design, they start at index ...##
##############################################
#find last index of targets from CUT&RUN (they should be first in data frame)
#they should all have the word 'peak' in it
#peak_index = all_seqs[all_seqs['PeakID'].str.contains('peak')].index[-1]
#that doesn't work yet, so I'll just manually look for now: 2/6/24

#for x in range(145, len(all_seqs['PeakID'])):
#sort by motif count first in descending order
all_seqs = all_seqs.sort_values(by = ['motif_count', 'PeakID'], ascending = [False, False])
#and reindex... again
all_seqs = all_seqs.reset_index(drop = True)

'''new_ids = []
for x in range(150, len(all_seqs['PeakID'])):
    tmp = all_seqs['PeakID'][x].split('_')[1]
    pert = all_seqs['PeakID'][x].split('_')[0]
    pert_plus = pert + '_' + tmp.split('-')[0] + '-'
    if len(tmp.split('-')[1]) == 1:
        tmp2 = '000' + tmp.split('-')[1]
        final_name = pert_plus + tmp2
        new_ids.append([all_seqs['PeakID'][x], final_name])
    elif len(tmp.split('-')[1]) == 2:
        tmp2 = '00' + tmp.split('-')[1]
        final_name = pert_plus + tmp2
        new_ids.append([all_seqs['PeakID'][x], final_name])
    elif len(tmp.split('-')[1]) == 3:
        tmp2 = '0' + tmp.split('-')[1]
        final_name = pert_plus + tmp2
        new_ids.append([all_seqs['PeakID'][x], final_name])'''
    
#len(new_ids)
#len(all_seqs['PeakID'][144:])

#type(all_seqs.at[144, 'PeakID'])
#use new_ids to rename peak ids for more coherent sorting of the data frame
#for i1,i2 in zip(range(145, len(all_seqs['PeakID'])), new_ids):
'''for i1,i2 in zip(range(190, len(all_seqs['PeakID'])), new_ids): #2/1/24
    if all_seqs.at[i1, 'PeakID'] == i2[0]:
        all_seqs.at[i1, 'PeakID'] = i2[1]'''
    
#all_seqs_unmod_cr = all_seqs[:104].sort_values(by = 'PeakID')
#all_seqs_unmod_cr = all_seqs[:105].sort_values(by = 'PeakID') #4/25/23

#all_seqs_unmod_cr = all_seqs[:174].sort_values(by = 'PeakID') #2/1/24
#all_seqs_atac = all_seqs[104:144].sort_values(by = 'PeakID')
#all_seqs_atac = all_seqs[105:145].sort_values(by = 'PeakID') #4/25/23
#all_seqs_atac = all_seqs[174:213].sort_values(by = 'PeakID') #2/1/24
#all_seqs_pert = all_seqs[144:].sort_values(by = 'PeakID')
#all_seqs_pert = all_seqs[145:].sort_values(by = 'PeakID') #4/25/23
#all_seqs_pert = all_seqs[213:].sort_values(by = 'PeakID') #2/1/24
#the indexing in the three lines above is specific to currently selected targets
#as of 4/21/23 (known by physically inspecting metadata.csv)
#there is definitely a better way to do this, but I just want to get this finished
#all_seqs = pd.concat([all_seqs_unmod_cr, all_seqs_atac, all_seqs_pert])
#all_seqs.to_csv('metadata.csv', index = False)

#seq_len = []
#for i in all_seqs['mod_seqs']:
#    seq_len.append(len(i))
#max(seq_len)
#pd.Series(seq_len).value_counts() 

#%%
#need to add shuffled sequences to data frame
#first need to change column 'shuffled_seq' to mod_seqs so that all sequences
#to be parsed and ordered are in the same column
shuffled = shuffled.rename(columns = {'shuffled_seq': 'mod_seqs'})
all_seqs = pd.concat([all_seqs, shuffled])
#print('Concatenating shuffled, genomic, and perturbed sequences should yeild 1070 sequences, \nand there are {} total sequences in our data frame.'.format(all_seqs.shape[0]))
print('Concatenating shuffled, genomic, and perturbed sequences yeilds {} sequences in our data frame.'.format(all_seqs.shape[0]))

#run here to include shuffled sequences in metadata
all_seqs.to_csv('metadata.csv', index = False)

#add positive controls to dataframe
#LRIG3
#lrig3 = 'TGGAATTGAAAAGTTTCCTGAAAACACTGCTAATTAAACTTTACTTCCCTGAAGTTCTCCTAAATACCTCCAACTCCGAGAACTAGCCCAGTATTTGCTCACTTCCTTTTGCCTTTCAACTCCATTTGATATATGTTTCCCACGACGTAGTGGAGACTTCTGGCTGGAGAGGCTGGAAAATATAACTCTGAATTTCCTACAATCTCAGCTCCACTTTCTCCCGCGCGTAGGCCCCCGGCTGGAGCGGTGTTATTGTCACGTGGCCACGGGGACGCCCGCAGCCGAGTCGGCCAATGGGCGCGCGTCGGCCTCTACCCGCCCGCCTTGCTACTCCGCCGCGCGGGGACTTGGCGCAGTGCCGCGGGGTGGAGGCGAAAAAGTTTCTTTTGCAGACAAGAAGGGGCTTCGGCGAGCCGACGCTGCTCAAGCTGCAACTCTGTTGCAGTTGGCAGTTCTTTTCGGTTTCCCTCCTGCTGTTTGGGGGCATGAAAGGGCTTCGCCGCCGGGAGTAAAAGAAGGAATTGACCGGGCAGCGCGAGGGAGGAGCGCGCACGCGACCGCGAGGGCGGGCGTGCACCCTCGGCTGGAAGTTTGTGCCGGGCCCCGAGCGCGCGCCGGCTGGGAGCTTCGGGTAGAGACCTAGGCCGCTG'
lrig3 = 'AAAGTTTCCTGAAAACACTGCTAATTAAACTTTACTTCCCTGAAGTTCTCCTAAATACCTCCAACTCCGAGAACTAGCCCAGTATTTGCTCACTTCCTTTTGCCTTTCAACTCCATTTGATATATGTTTCCCACGACGTAGTGGAGACTTCTGGCTGGAGAGGCTGGAAAATATAACTCTGAATTTCCTACAATCTCAGCTCCACTTTCTCCCGCGCGTAGGCCCCCGGCTGGAGCGGTGTTATTGTCACGTGGCCACGGGGACGCCCGCAGCCGAGTCGGCCAATGGGCGCGCGTCGGCCTCTACCCGCCCGCCTTGCTACTCCGCCGCGCGGGGACTTGGCGCAGTGCCGCGGGGTGGAGGCGAAAAAGTTTCTTTTGCAGACAAGAAGGGGCTTCGGCGAGCCGACGCTGCTCAAGCTGCAACTCTGTTGCAGTTGGCAGTTCTTTTCGGTTTCCCTCCTGCTGTTTGGGGGCATGAAAGGGCTTCGCCGCCGGGAGTAAAAGAAGGAATTGACCGGGCAGCGCGAGGGAGGAGCGCGCACGCGACCGCGAGGGCGGGCGTGCACCCTCGGCTGGAAGTTTGTGCCGGGCC'
#RARB
#rarb = 'tttttcaaagtaaatgaatctcgaaagctggattgcagagcaaacgagtgcagtcaattcagccaggggcttgcaagagggagaaagagaaaaagactgtggaatggaaagtttcccaacccaagcctttcccaaggggtagccattctctgttctacagtttagggcttgcatgtgctttttctggagtggaaaaatacataagttataaggaatttaacagacagaaaggcgcacagaggaatttaaagtgtgggctggggggcgaggcggtgggcgggaggcgagcgggcgcaggcggaacaccgttttccaagctaagccgccgcaaataaaaaggcgtaaagggagagaagttggtgctcaacgtgagccaggagcagcgtcccggctcctcccctgctcattttaaaagcacttcttgtattgtttttaaggtgagaaataggaaagaaaacgccggcttgtgcgctcgctgcctgcctctctggctgtctgcttttgcagggctgctgggagtttttaagctctgtgagaatcctgggagttggtgatgtcagactagttgggtcatttgaaggttagcagcccgggtagggttcaccgaaagttcactcgcatatattaggcaattcaatctttcattctgt'
rarb = 'tctcgaaagctggattgcagagcaaacgagtgcagtcaattcagccaggggcttgcaagagggagaaagagaaaaagactgtggaatggaaagtttcccaacccaagcctttcccaaggggtagccattctctgttctacagtttagggcttgcatgtgctttttctggagtggaaaaatacataagttataaggaatttaacagacagaaaggcgcacagaggaatttaaagtgtgggctggggggcgaggcggtgggcgggaggcgagcgggcgcaggcggaacaccgttttccaagctaagccgccgcaaataaaaaggcgtaaagggagagaagttggtgctcaacgtgagccaggagcagcgtcccggctcctcccctgctcattttaaaagcacttcttgtattgtttttaaggtgagaaataggaaagaaaacgccggcttgtgcgctcgctgcctgcctctctggctgtctgcttttgcagggctgctgggagtttttaagctctgtgagaatcctgggagttggtgatgtcagactagttgggtcatttgaaggttagcagcccgggtagggttcaccgaaagtt'
#CFH
#cfh = 'TGGTTTCACAGGTATCTTTACCTTCTCAATATCCAGCATATGATTTATGTTTTCCTTATACATATTACACTACAATACAAAGTTTTAAAAATCAGCATTTCAATTTGTTGATTTTTGGATTATTAAACCTATTTACGTCAAATGAGAGTGAGCCAGTTGCTTCATACACATATACAAAAAGTATTTAGAAAACTAATTTCATAAATTGCTAGAAAAGCAGACCCCCAAATTCATCAAGCACTGCATTCTTGGCAAAGTTTGTACACATTGTCTGGGTGCTGATTGTGAAAACATtGCCTAAACCAAAGTTTTGTATGTGATTTCTTTTAAAGTTTCTCTTATTTCCTGTTCTGAGGTTTATACACAATAGACCCGAATAGAGTTTGAATAATTGAAGGGTTTATGAAATCCAGAGGATATCACCAGCTGCTGATTTGCACATACCAAGAACATGAAcATTTTCCAACGGAGAATTTCCCTAGCTTAaTAAGAAAAAGTCCAAGAGCCGGTCACAGCATTAACATTTAGTGGGAGTGCAGTGAGAATTGGGTTTAACTTCTGGCATTTCTGGGCTTGTGGCTTGTGGTTGATTTTTTATTTACTTTGCAAAAGTTTCTGATAGGCGGAGCATCTAGTTTCAACTTCCTTTT'
cfh = 'TTTCCTTATACATATTACACTACAATACAAAGTTTTAAAAATCAGCATTTCAATTTGTTGATTTTTGGATTATTAAACCTATTTACGTCAAATGAGAGTGAGCCAGTTGCTTCATACACATATACAAAAAGTATTTAGAAAACTAATTTCATAAATTGCTAGAAAAGCAGACCCCCAAATTCATCAAGCACTGCATTCTTGGCAAAGTTTGTACACATTGTCTGGGTGCTGATTGTGAAAACATtGCCTAAACCAAAGTTTTGTATGTGATTTCTTTTAAAGTTTCTCTTATTTCCTGTTCTGAGGTTTATACACAATAGACCCGAATAGAGTTTGAATAATTGAAGGGTTTATGAAATCCAGAGGATATCACCAGCTGCTGATTTGCACATACCAAGAACATGAAcATTTTCCAACGGAGAATTTCCCTAGCTTAaTAAGAAAAAGTCCAAGAGCCGGTCACAGCATTAACATTTAGTGGGAGTGCAGTGAGAATTGGGTTTAACTTCTGGCATTTCTGGGCTTGTGGCTTGTGGTTGATTTTTTATTTACTTTGCAAAAGTTTCTGATAGGCGGAGCATCTAGTTTCAACTT'
#Pou1f1 (Rhodes et al., 1993) they used about half of the context though
#pou1f1 = 'caatgctttcctaagtgtcaacttaaacatgtattgctttaaaaatggattccatgagtttgtgtgtgtgtgtgtgtgtgtgtgtgtgtgatgtgtatgcatgagcttacatgccataacatgcatgttgaaggcacaggacaactttgaggagttagttctcccctttgacctttacatggttactcaggccgtcaggctatgaggacagcaccttgaccactgagacacctcacaggcttttcagtaagccatttcttaaaatcaacttgtatgcatttccctaccttatcctactttggatagtatttaaggagctagcaaaatggaaaacatctcatatttaaaacttgtcttatattagcccaaaagacacctcttttcattgccacttcattactctgagaaacacgtcttgattcttccacaaagttatcatttattgaagatgccaaataaagtttctgtctttgcctgctcctcactttgtacgtcataaccaggcttctccttgggcacagacagtatttgggtaagtaagacagttcgagttgacaaagcaacactcctgtggggaaaaaaaaactattaacatgtataaatggatttcctcacagtataaatactagcctgcaccctccgggtgcctc'
pou1f1 = 'aacttaaacatgtattgctttaaaaatggattccatgagtttgtgtgtgtgtgtgtgtgtgtgtgtgtgtgatgtgtatgcatgagcttacatgccataacatgcatgttgaaggcacaggacaactttgaggagttagttctcccctttgacctttacatggttactcaggccgtcaggctatgaggacagcaccttgaccactgagacacctcacaggcttttcagtaagccatttcttaaaatcaacttgtatgcatttccctaccttatcctactttggatagtatttaaggagctagcaaaatggaaaacatctcatatttaaaacttgtcttatattagcccaaaagacacctcttttcattgccacttcattactctgagaaacacgtcttgattcttccacaaagttatcatttattgaagatgccaaataaagtttctgtctttgcctgctcctcactttgtacgtcataaccaggcttctccttgggcacagacagtatttgggtaagtaagacagttcgagttgacaaagcaacactcctgtggggaaaaaaaaactattaacatgtataaatggatttcctc'

'''def split_seq(seq_list):
    #these should contain ~30nt of overlap
    #equal fragment length is 185nt
    split_seq_list = []
    for c in seq_list:
        split_seq_list.append(c[:185])
        split_seq_list.append(c[155:340])
        split_seq_list.append(c[310:495])
        split_seq_list.append(c[465:])
            
    return split_seq_list'''

#final_seq_list = [x for x in all_seqs['mod_seqs']]

final_seq_list = [x for x in  allSeqs_wo_synthetic.values()]

#add positive controls to list
#might need to just manually add these to the metadata
final_seq_list.append(lrig3)
final_seq_list.append(rarb)
final_seq_list.append(cfh)
final_seq_list.append(pou1f1)
#%%
atac_index = []
for i in final_seq_list:
    if len(i) != 594:
        print(len(i))
    #if type(i) != type('i'):
    #    print(i)
    #try:
    #    if len(i) != 626:
    #        print(len(i))
        #atac_index.append()
    #except TypeError:
    #    print(i)
#%%
'''mod_adult_embryonic_strand_tmp = pd.read_csv('metadata.csv')
mod_adult_embryonic_strand_tmp = mod_adult_embryonic_strand_tmp[~mod_adult_embryonic_strand_tmp['fasta_id'].str.contains('shuffled')]
mod_adult_embryonic_strand_tmp = mod_adult_embryonic_strand_tmp[~mod_adult_embryonic_strand_tmp['PeakID'].str.contains('perturb')]
picked_seqs = [list(x) for x in mod_adult_embryonic_strand_tmp['coord_shift_seq']]
#shuffled = [''.join(random.sample(x, len(x))) for x in picked_seqs]
#count_motif(shuffled, 'AASTT')[1]
check_count = 0
all_shuffled_tmp = [] 
shuf_name_tmp = []
while check_count < len(picked_seqs):
    #picked_seqs = mod_adult_embryonic_strand['seq']
    picked_seqs = mod_adult_embryonic_strand_tmp['coord_shift_seq']
    seq_names = mod_adult_embryonic_strand_tmp['fasta_id']
    for i1, i2 in zip(picked_seqs, seq_names):
        motif_check = True
        while motif_check:
            shuffled = ''.join(random.sample(i1, len(i1)))
            if sum(count_motif(shuffled, 'AASTT')[0]) == 0:
                motif_check = False
                check_count += 1
                all_shuffled_tmp.append(shuffled)
                shuf_name_tmp.append(i2 + '_shuffled')
len(all_shuffled_tmp)
len(shuf_name_tmp)
shuffled_tmp = pd.DataFrame({'fasta_id': shuf_name_tmp, 'shuffled_seq': all_shuffled_tmp})'''


#%%
#for some reason, only 528 of the original sequences are in this iteration 
#of the design
#read in the original design metadata.csv, remove the open chromatin controls
#from this iteration, and remove the no motif CUT&RUN from this iteration
#need to think more about filtering the shuffled so that each orginal peak
#has a shuffled control

'''og_metadata = pd.read_csv('metadata.csv')
og_metadata_mod = og_metadata
#replace original shuffled seqs since the names are incorrect
#this was generated with the commented out block above this one
og_metadata_mod = og_metadata_mod.loc[~og_metadata_mod['fasta_id'].str.contains('shuffled')]
shuffled_tmp = shuffled_tmp.rename(columns = {'shuffled_seq': 'mod_seqs'})
og_metadata_mod['version'] = 'rnd1'
og_metadata_mod = pd.concat([og_metadata_mod, shuffled_tmp])

#filter out open chromatin controls and no motif CUT&RUN from rnd2
#actually, don't think I really want to do that
#all_seqs_mod = all_seqs.loc[(all_seqs['type'] != 'bound_no_motif') & (all_seqs['type'] != 'unbound_no_motif')]
#all_seqs_mod = all_seqs
all_seqs_mod = pd.read_csv('metadata_rnd2_2.csv')
all_seqs_mod['version'] = 'rnd2'

rnd1_rnd2 = pd.concat([og_metadata_mod, all_seqs_mod]).drop_duplicates(subset = 'mod_seqs')
rnd1_rnd2 = pd.concat([og_metadata_mod, all_seqs_mod]).drop_duplicates(subset = 'fasta_id')
#rnd1_rnd2 = rnd1_rnd2.drop_duplicates('coord_shift')
rnd1_rnd2.shape
all_seqs_mod.shape[0] + og_metadata_mod.shape[0]
all_seqs_mod.shape[0] + og_metadata_mod.shape[0] - 528
all_seqs_mod.shape[0] + og_metadata_mod.shape[0] - rnd1_rnd2.shape[0]

final_seq_list = [x for x in rnd1_rnd2['mod_seqs']]

#add positive controls to list
#might need to just manually add these to the metadata
final_seq_list.append(lrig3)
final_seq_list.append(rarb)
final_seq_list.append(cfh)
final_seq_list.append(pou1f1)

rnd1_rnd2.to_csv('metadata_rnd1_rnd2.csv')'''

#%%
#run this after combining first and second round of design and dropping duplicates
#final_seq_list = [x for x in rnd1_rnd2['mod_seqs']]
# final_seq_list = [x for x in all_seqs['mod_seqs']]

# for round 3 design, remove 7xMotif sequences and make it's own object
motif7x = {}
final_seq_dict = {}
for k,v in allSeqs_wo_synthetic.items():
    if k.startswith('>7xMotif'):
        motif7x[k] = v
    else:
        final_seq_dict[k] = v
print(f'7xMotif dictionary has a length of {len(motif7x)}')
print(f'final_seq_dict  has a length of {len(final_seq_dict)}')
#%%
for key in final_seq_dict.keys():
    if len(final_seq_dict[key]) != 594:
        print(key)
#%%
final_seq_list = [x for x in  final_seq_dict.values()]
# this time around, I think I want to shuffle the order of the sequences to reduce
# the amount of overlapping sequences within subpools
random.shuffle(final_seq_list)
#%%
# final_seq_list = [x for x in  final_seq_dict.values()]

def split_seq(seq_list):
    #these should contain ~30nt of overlap
    #equal fragment length is 185nt
    split_seq_list = []
    for c in seq_list:
        split_seq_list.append(c[:311])
        split_seq_list.append(c[281:])
        #split_seq_list.append(c[310:495])
        #split_seq_list.append(c[465:])
            
    return split_seq_list

split_seq_list = split_seq(final_seq_list)
len(split_seq_list) #4288

#%%

#to parse sequences for adding primers, I first need to group by 'Gene Name' and
#then by PeakID within Gene Name
#maybe just gene name for now
#grouped_df = all_seqs.groupby(['Gene Name', 'PeakID'])
#grouped_df = all_seqs.groupby(['Gene Name'])

# Print the first value in each group
#grouped_df.first()

# extract keys from groups
#keys = grouped_df.groups.keys()
#len(keys) 

#oligo lists contain the 4 fragments of each full length sequence
#these should contain ~30nt of overlap
#equal fragment length is 185nt
#2/7/24: only need to lists for long oligo synthesis
oligo_list1 = []
oligo_list2 = []
#oligo_list3 = []
#oligo_list4 = []
#oligo_list4_2 = []
#The loop below was modified on 2/1/24 to include equimolar amounts of each oligo
for c1 in final_seq_list: #all_seqs['mod_seqs']:
    oligo_list1.append(c1[:311])
    oligo_list2.append(c1[281:])
    #oligo_list1.append(c1[:185])
    #oligo_list2.append(c1[155:340])
    #oligo_list3.append(c1[310:495])
    #oligo_list4.append(c1[465:])
    #oligo_list4_2.append(c1[465:])
    #check if sequence partition already exists in list and add if not
    #if c1[:185] not in oligo_list1:
    #    oligo_list1.append(c1[:185])
    #if c1[155:340] not in oligo_list2:
    #    oligo_list2.append(c1[155:340])
    #if c1[310:495] not in oligo_list3:
    #    oligo_list3.append(c1[310:495])
    #if c1[465:] not in oligo_list4:
    #    oligo_list4.append(c1[465:])
#for i in keys:
    #x = grouped_df.get_group(i)
    #need to have an identifier in here too, maybe... it's kind of weird now
    #for c1, c2 in zip(x['mod_seqs'], x['PeakID']):
    #for c1 in x['mod_seqs']:
        #check if sequence partition already exists in list and add if not
        #if c1[:162] not in oligo_list1:
            #oligo_list1.append([c1[:162], c2])
            #oligo_list1.append(c1[:162])
        #if c1[162:324] not in oligo_list2:
            #oligo_list2.append([c1[162:324], c2])
            #oligo_list2.append(c1[162:324])
        #if c1[324:487] not in oligo_list3:
            #oligo_list3.append([c1[324:487], c2])
            #oligo_list3.append(c1[324:487])
        #if c1[487:] not in oligo_list4:
            #oligo_list4.append([c1[487:], c2])
            #oligo_list4.append(c1[487:])

#oligo_list1
print('len(oligo_list1):', len(oligo_list1))
#len(oligo_list1[0]) #162
#print('minimum seq length in oligo_list1:', min([len(x) for x in oligo_list1]))
#print('maximum seq length in oligo_list1:', max([len(x) for x in oligo_list1]))
#oligo_list2
print('len(oligo_list2):', len(oligo_list2))
#len(oligo_list2[0]) #162
#print('minimum seq length in oligo_list2:', min([len(x) for x in oligo_list2]))
#print('maximum seq length in oligo_list2:', max([len(x) for x in oligo_list2]))
#oligo_list3
#print('len(oligo_list3):', len(oligo_list3))
#len(oligo_list3[0]) #163
#print('minimum seq length in oligo_list3:', min([len(x) for x in oligo_list3]))
#print('maximum seq length in oligo_list3:', max([len(x) for x in oligo_list3]))
#oligo_list4
#print('len(oligo_list4):', len(oligo_list4))
#len(oligo_list4[0]) #163
#print('minimum seq length in oligo_list4:', min([len(x) for x in oligo_list4]))
#print('maximum seq length in oligo_list4:', max([len(x) for x in oligo_list4]))
#print('len(oligo_list4):', len(oligo_list4_2))

#len(oligo_list1) + len(oligo_list2) + len(oligo_list3) + len(oligo_list4)

#also, need to have a check that all pieces in the lists can make up the original
#full length sequences; split_seq_list has all (duplicate) sequences; check against that
seq_count_confirm = 0
#for i1, i2, i3, i4, i5 in zip(split_seq_list, oligo_list1, oligo_list2, oligo_list3, oligo_list4):
    #if i1 == i2 or i1 == i3 or i1 == i4 or i1 == i5:
for i in split_seq_list:
    if i in oligo_list1 or i in oligo_list2:
    #if i in oligo_list1 or i in oligo_list2 or i in oligo_list3 or i in oligo_list4:
        seq_count_confirm += 1
    else:
        print(i)
        break
#seq_count_confirm should equal len(split_seq_list) 
seq_count_confirm
if len(split_seq_list) == seq_count_confirm:
    print("Wu-Tang Clan ain't nuthing ta fuck wit!")
#%%
# make separate files to see if I can reproduce the full sequences
with open('oligo_list1.txt', 'w') as f:
    for i1 in oligo_list1:
        f.write(i1 + '\n')
with open('oligo_list2.txt', 'w') as f:
    for i2 in oligo_list2:
        f.write(i2 + '\n')
#%%
with open('seqs.txt', 'w') as f:
    for i1, i2 in zip(oligo_list1, oligo_list2):
        f.write(i1 + '\n' + i2 + '\n')

#%%

#######################
#######################
#add primers and cut sites (MluI: ACGCGT and EcoRI: GAATTC)
#check sequences for cut sites

def check_cut_sites(oligo_list, cut_site):

    cut_count = 0

    for i in oligo_list:
        for c in range(len(oligo_list)):
            if str.upper(i[c:c+len(cut_site)]) == cut_site:
                cut_count +=1

    return cut_count

print('MluI:', check_cut_sites(oligo_list1, 'ACGCGT') + check_cut_sites(oligo_list2, 'ACGCGT'))# + check_cut_sites(oligo_list3, 'ACGCGT') + check_cut_sites(oligo_list4, 'ACGCGT'))
print('EcoRI:', check_cut_sites(oligo_list1, 'GAATTC') + check_cut_sites(oligo_list2, 'GAATTC'))# + check_cut_sites(oligo_list3, 'GAATTC') + check_cut_sites(oligo_list4, 'GAATTC'))
print('MfeI:', check_cut_sites(oligo_list1, 'CAATTG') + check_cut_sites(oligo_list2, 'CAATTG'))# + check_cut_sites(oligo_list3, 'CAATTG') + check_cut_sites(oligo_list4, 'CAATTG'))
print('XhoI:', check_cut_sites(oligo_list1, 'CTCGAG') + check_cut_sites(oligo_list2, 'CTCGAG'))# + check_cut_sites(oligo_list3, 'CTCGAG') + check_cut_sites(oligo_list4, 'CTCGAG'))
print('AflII:', check_cut_sites(oligo_list1, 'CTTAAG') + check_cut_sites(oligo_list2, 'CTTAAG'))# + check_cut_sites(oligo_list3, 'CTTAAG') + check_cut_sites(oligo_list4, 'CTTAAG'))
print('AscI:', check_cut_sites(oligo_list1, 'GGCGCGCC') + check_cut_sites(oligo_list2, 'GGCGCGCC'))# + check_cut_sites(oligo_list3, 'GGCGCGCC') + check_cut_sites(oligo_list4, 'GGCGCGCC'))
print('PspOMI:', check_cut_sites(oligo_list1, 'GGGCCC') + check_cut_sites(oligo_list2, 'GGGCCC'))# + check_cut_sites(oligo_list3, 'GGGCCC') + check_cut_sites(oligo_list4, 'GGGCCC'))
print('SalI:', check_cut_sites(oligo_list1, 'GTCGAC') + check_cut_sites(oligo_list2, 'GTCGAC'))# + check_cut_sites(oligo_list3, 'GTCGAC') + check_cut_sites(oligo_list4, 'GTCGAC'))
print('NdeI:', check_cut_sites(oligo_list1, 'CATATG') + check_cut_sites(oligo_list2, 'CATATG'))# + check_cut_sites(oligo_list3, 'CATATG') + check_cut_sites(oligo_list4, 'CATATG'))
print('XbaI:', check_cut_sites(oligo_list1, 'TCTAGA') + check_cut_sites(oligo_list2, 'TCTAGA'))# + check_cut_sites(oligo_list3, 'TCTAGA') + check_cut_sites(oligo_list4, 'TCTAGA'))
print('ClaI:', check_cut_sites(oligo_list1, 'ATCGAT') + check_cut_sites(oligo_list2, 'ATCGAT'))# + check_cut_sites(oligo_list3, 'ATCGAT') + check_cut_sites(oligo_list4, 'ATCGAT'))

mlui_count = 0
ecori_count = 0
mfei_count = 0
xhoi_count = 0
aflii_count = 0
asci_count = 0
pspomi_count = 0
sali_count = 0
ndei_count = 0
xbai_count = 0
TATA_box_count = 0
#for i in final_seq_list:
for i1, i2 in zip(oligo_list1, oligo_list2):
#for i1, i2, i3, i4 in zip(oligo_list1, oligo_list2, oligo_list3, oligo_list4):
    if 'ACGCGT' in str.upper(i1) or 'ACGCGT' in str.upper(i2):# or 'ACGCGT' in str.upper(i3) or 'ACGCGT' in str.upper(i4):
        #print('MluI:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        mlui_count += 1
    if 'GAATTC' in str.upper(i1) or 'GAATTC' in str.upper(i2):# or 'GAATTC' in str.upper(i3) or 'GAATTC' in str.upper(i4):
        #print('EcoRI:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        ecori_count += 1
    if 'CAATTG' in str.upper(i1) or 'CAATTG' in str.upper(i2):# or 'CAATTG' in str.upper(i3) or 'CAATTG' in str.upper(i4):
        #print('MfeI:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        mfei_count += 1
    if 'CTCGAG' in str.upper(i1) or 'CTCGAG' in str.upper(i2):# or 'CTCGAG' in str.upper(i3) or 'CTCGAG' in str.upper(i4):
        #print('XhoI:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        xhoi_count += 1
    if 'CTTAAG' in str.upper(i1) or 'CTTAAG' in str.upper(i2):# or 'CTTAAG' in str.upper(i3) or 'CTTAAG' in str.upper(i4):
        #print('AflII:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        aflii_count += 1
    if 'GGCGCGCC' in str.upper(i1) or 'GGCGCGCC' in str.upper(i2):# or 'GGCGCGCC' in str.upper(i3) or 'GGCGCGCC' in str.upper(i4):
        #print('AscI:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        asci_count += 1
    if 'GGGCCC' in str.upper(i1) or 'GGGCCC' in str.upper(i2):# or 'GGGCCC' in str.upper(i3) or 'GGGCCC' in str.upper(i4):
        #print('PspOMI:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        pspomi_count += 1
    if 'GTCGAC' in str.upper(i1) or 'GTCGAC' in str.upper(i2):# or 'GTCGAC' in str.upper(i3) or 'GTCGAC' in str.upper(i4):
        #print('SalI:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        sali_count += 1
    if 'CATATG' in str.upper(i1) or 'CATATG' in str.upper(i2):# or 'CATATG' in str.upper(i3) or 'CATATG' in str.upper(i4):
        #print('NdeI:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        ndei_count += 1
    if 'TCTAGA' in str.upper(i1) or 'TCTAGA' in str.upper(i2):# or 'TCTAGA' in str.upper(i3) or 'TCTAGA' in str.upper(i4):
        #print('XbaI:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        xbai_count += 1
    if 'TATATAA' in str.upper(i1) or 'TATATAA' in str.upper(i2):# or 'TATATAA' in str.upper(i3) or 'TATATAA' in str.upper(i4):
        #print('XbaI:' + i1 + '\n' + i2 + '\n' + i3 + '\n' + i4)
        TATA_box_count += 1

print('MluI:', mlui_count, '\nEcoRI:', ecori_count, '\nMfeI:', mfei_count, 
      '\nXhoI:', xhoi_count, '\nAflII:', aflii_count, '\nAscI:', asci_count,
      '\nPspOMI:', pspomi_count, '\nSalI:', sali_count, '\nNdeI:', ndei_count,
      '\nXbaI:', xbai_count, '\nTATA box:', TATA_box_count)
print("I checked a bunch of different restriction sites, and according to the lines printed above,\nI'm planning to use SalI and AscI.")
#as of now (4/24/23), I'm planning to use MfeI ('CAATTG') and AscI ('GGCGCGCC')

##############################################################################
#as of now (5/3/23), I'm planning to use SalI ('GTCGAC') and AscI ('GGCGCGCC')
##############################################################################

#%%

#read in dU_oligos file
column_names = ['oligo_name', 'du_sequence', 'oligo_sequence', 'User']
du_oligos = pd.read_csv('dU_oligos.csv', names = column_names)
# subset the ones available to me since Tony is using some
du_oligos = du_oligos.loc[du_oligos.User == 'Colin',]
du_oligos_dna = {}
for x,y in zip(du_oligos['oligo_sequence'], du_oligos['oligo_name']):
    du_oligos_dna[y] = ''
    if 'F_PU' in y:
        du_oligos_dna[y] = (''.join(y if y == 'A' or y == 'T' or y == 'G' or y == 'C' else 'T' for y in x))
    else:
        tmp_oligo = ''.join(y if y == 'A' or y == 'T' or y == 'G' or y == 'C' else 'T' for y in x)
        du_oligos_dna[y] = (str(Seq(tmp_oligo).reverse_complement()))

# finding duplicate values
# from dictionary using set
rev_dict = {}
for key, value in du_oligos_dna.items():
    rev_dict.setdefault(value, set()).add(key)

result = set(chain.from_iterable(values for key, values in rev_dict.items() if len(values) > 1))
 
# printing result
print("resultant key", str(result))

#DO_8F_PU and DO_11F_PU would have the same synthesis tag sequence, but DO_8F_PU
#has more uracils and would likely work better
#Therefore, don't use DO_11F_PU
#%%
for i in du_oligos.oligo_sequence:
    print(i, len(i))

#%%
#sequences from oligo_list1 and 2 need 1 additional nucleotide added to be the 
#same length as oligo_list3 and 4; add to 5' end of forward primers

#original HSS_ATGC (forward primer from HMPA) is 5′-TCTAGAGCATGCACCGGATGC-3′
#original HSS_R (reverse primer from HMPA) is 5′-CTTATCATGTCTGCTCGAAGC-3′
#need to put MfeI at 3' end of forard and AscI at 3' of reverse -> NO!
#myt1l_promoter_lib_F: 5' TCTAGAGCATGCACCCAATTG 3' - this primer is to be added
#to the 5' end of oligo_list1 sequences -----> NO!

############################################################################################
############################################################################################
#USING SalI AT 3' END OF FORWARD PRIMER ----> myt1l_promoter_lib_F: 5′-TCTAGAGCATGCACCGTCGAC-3
############################################################################################
############################################################################################

#myt1l_promoter_lib_R: 5' CTTATCATGTCTGGGCGCGCC 3' - this is the primer sequence
#REVERSE COMPLEMENT OF myt1l_promoter_lib_R for synthesis tag sequence: GGCGCGCCCAGACATGATAAG
#but the reverse complement (?) is to be added to the 3' end of oligo_list1 sequences
#reverse complement of R primer: 5' GGCGCGCCCAGACATGATA 3'
#frag_a 3' tag: DO_15R_Adapter 5' CCATGTTGCCCGTAAGCTT 3'
#frag_a 3' tag: DO_15R_Adapter 5' AAGCTTACGGGCAACATGG 3' REVERSE COMPLEMENT 
#frag_b 5' tag: DO_1F_Adapter 5' GCGACTAGGGGTATGCTTT 3'
#frag_b 3' tag: DO_31R_Adapter 5' CCATGACCCTTACTGGGTT 3'
#frag_b 3' tag: DO_31R_Adapter 5' AACCCAGTAAGGGTCATGG 3' REVERSE COMPLEMENT
#frag_c 5' tag: DO_8F_Adapter 5' GCGACGTCATGCTGTTGTT 3'
#frag_c 3' tag: DO_15R_Adapter 5' CCATGTTGCCCGTAAGCTT 3'
#frag_d 5' tag: DO_1F_Adapter 5' GCGACTAGGGGTATGCTTT 3' 
#frag_d primer 2: 5' tag: DO_9F_Adapter 5' GCGAGTGGCATGGCAACTT 3' GCGAGUGGCAUGGCAACUU

#if I don't want to reuse tags/primers can switch frag_d 5' with 
#DO_18F_PU: 5' GCGAGGCTGACTCATGCTT 3'
#and could switch frag_c 3' to DO_17R_PU 5' CCATGGAAGGCTCTACTTT 3'-> REVERSE COMPLEMENT: AAAGTAGAGCCTTCCATGG

#will need to print out sequences with tags and manually check if the orientation
#of the reverse primer tags are correct or if they need to be in the reverse complement

#def add_tag(oligo_list, tag1, tag2):
    
#    appended_oligos = []
#    for i in oligo_list:
#        appended_oligos.append(tag1 + i + tag2)
    
#    return appended_oligos

def add_tag(oligo_list, cut_site, twist_tag1, twist_tag2, my_tag1, my_tag2, list_name):
    
    appended_oligos = []
    for i in oligo_list:
        #if oligos are for fragment A
        #these need an additional 2nt to be the same length as fragment B
        if list_name == 1:
            if len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 397:
                #appended_oligos.append(twist_tag1 + 'AT' + my_tag1 + cut_site + i + my_tag2 + twist_tag2)
                appended_oligos.append('AT' + cut_site + my_tag1 + i + my_tag2)
            elif len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 398:
                #appended_oligos.append(twist_tag1 + 'A' + my_tag1 + cut_site + i + my_tag2 + twist_tag2)
                appended_oligos.append('A' + cut_site + my_tag1 + i + my_tag2)
            elif len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 399:
                #appended_oligos.append(twist_tag1 + my_tag1 + cut_site + i + my_tag2 + twist_tag2)
                appended_oligos.append(cut_site + my_tag1 + i + my_tag2)
            fragLen = len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2)
            if fragLen != 397 and fragLen != 398 and fragLen != 399:
                print('fragment A:', fragLen)
        #if oligos are for fragment B
        elif list_name == 2:
            if len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 397:
                #appended_oligos.append(twist_tag1 + my_tag1 + i + cut_site + my_tag2 + 'AT' + twist_tag2)
                appended_oligos.append(my_tag1 + i + my_tag2 + cut_site + 'AT')
            elif len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 398:
                #appended_oligos.append(twist_tag1 + my_tag1 + i + cut_site + my_tag2 + 'A' + twist_tag2)
                appended_oligos.append(my_tag1 + i + my_tag2 + cut_site + 'A')
            elif len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 399:
                #appended_oligos.append(twist_tag1 + my_tag1 + i + cut_site + my_tag2 + twist_tag2)
                appended_oligos.append(my_tag1 + i + my_tag2 + cut_site)
            fragLen = len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2)
            if fragLen != 397 and fragLen != 398 and fragLen != 399:
                print('fragment B:', fragLen)
    
    return appended_oligos

#%%
#frag_a_tag1 = 'TCTAGAGCATGCACCCAATTG' #this has MfeI in it -> don't use

###2/6/24: have restriction sites cloned into each element (14nt total for SalI/AscI)
#then tack on primers
#fragA forward from paper: 5' TCTAGAGCATGCACCGGATGC 3'
#fragD reverse from paper: 5' CTTATCATGTCTGCTCGAAGC 3'
frag_a_tag1 = 'TCTAGAGCATGCACCGGATGC'
#frag_a_tag2_1 = 'AAGCTTACGGGCAACATGG' #DO_15R: REVERSE COMPLEMENT of primer
#frag_b_tag1_1 = 'GCGACTAGGGGTATGCTTT' #DO_1F
#frag_a_tag2_2 = 'AACCCAGTAAGGGTCATGG' #DO_31R: REVERSE COMPLEMENT of primer
#frag_b_tag1_2 = 'GCGACGTCATGCTGTTGTT' #DO_8F
#frag_a_tag2_3 = 'AAAGTAGAGCCTTCCATGG' #DO_17R: REVERSE COMPLEMENT of primer
#frag_b_tag1_3 = 'GCGAGGCTGACTCATGCTT' #DO_18F
#frag_b_tag2 = 'GCTTCGAGCAGACATGATA' #REVERSE COMPLEMENT of primer with 2nt removed from the 3' END OF THE ORIGINAL PRIMER

frag_b_tag2 = str(Seq('CTTATCATGTCTGCTCGAAGC').reverse_complement()) # full sequence since I'm not using restriction cloning
#I can add the first nucleotide of the AscI cut site to the primer when I order it to increase Tm
# I'm now (9/17/25) using the restriction sites like padding since I'm not restriction cloning
a_cut = 'GTCGAC'
b_cut = 'GCGCGC'
#%%
#use EGFP primers for Twist amplification primers
#egfp_f = 'CTACCCCGACCACATGAAGC'
#egpf_r = 'TCTCGTTGGGGTCTTTGCTC'
#however, I need the reverse complement of egfp_r to tack onto the oligo
#egfp_r_rev = str(Seq('TCTCGTTGGGGTCTTTGCTC').reverse_complement())

#### NO!!!
#use validated primers that Tony used in his library amplification
#column names are Fwd_Primer and Rev_Primer, and they are 21nt
#primers_tony = pd.read_csv('Library2PrimerPairs.csv') 
twist_prim_f = 'AGTCGCCAGAAGACGTGTTC' #primers_tony['Fwd_Primer'][2][1:]
twist_prim_r = 'AGGTGGTAGTTACGGTCGGA' #str(Seq(primers_tony['Rev_Primer'][2][1:]).reverse_complement())

#%%

# full_lib1_A = add_tag(oligo_list1, a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_15R_PU'], 1)
# full_lib1_B = add_tag(oligo_list2, b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_1F_PU'], frag_b_tag2, 2)
# full_lib2_A = add_tag(oligo_list1, a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_4R_PU'], 1)
# full_lib2_B = add_tag(oligo_list2, b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_17F_PU'], frag_b_tag2, 2)
# full_lib3_A = add_tag(oligo_list1, a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_3R_PU'], 1)
# full_lib3_B = add_tag(oligo_list2, b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_16F_PU'], frag_b_tag2, 2)
# full_lib4_A = add_tag(oligo_list1, a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_2R_PU'], 1)
# full_lib4_B = add_tag(oligo_list2, b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_4F_PU'], frag_b_tag2, 2)

#there are 1322 elements in each oligo list, so there will be 6 subpools that 
#have 189 elements and 1 subpool that has 188 elements
### ^ is from old library

# new design (9/17/25) has 2577 in each oligo list
# 7 subpools with 322 and last one with 323
oligo_list1_1 = add_tag(oligo_list1[:322], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_31R_PU'], 1)
oligo_list1_2 = add_tag(oligo_list1[322:644], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_17R_PU'], 1)
oligo_list1_3 = add_tag(oligo_list1[644:966], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_32R_PU'], 1)
oligo_list1_4 = add_tag(oligo_list1[966:1288], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_79R_PU'], 1)
oligo_list1_5 = add_tag(oligo_list1[1288:1610], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_94R_PU'], 1)
oligo_list1_6 = add_tag(oligo_list1[1610:1932], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_49R_PU'], 1)
oligo_list1_7 = add_tag(oligo_list1[1932:2254], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_5R_PU'], 1)
oligo_list1_8 = add_tag(oligo_list1[2254:], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_3R_PU'], 1)

oligo_list2_1 = add_tag(oligo_list2[:322], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_8F_PU'], frag_b_tag2, 2)
oligo_list2_2 = add_tag(oligo_list2[322:644], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_18F_PU'], frag_b_tag2, 2)
oligo_list2_3 = add_tag(oligo_list2[644:966], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_9F_PU'], frag_b_tag2, 2)
oligo_list2_4 = add_tag(oligo_list2[966:1288], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_10F_PU'], frag_b_tag2, 2)
oligo_list2_5 = add_tag(oligo_list2[1288:1610], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_12F_PU'], frag_b_tag2, 2)
oligo_list2_6 = add_tag(oligo_list2[1610:1932], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_5F_PU'], frag_b_tag2, 2)
oligo_list2_7 = add_tag(oligo_list2[1932:2254], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_2F_PU'], frag_b_tag2, 2)
oligo_list2_8 = add_tag(oligo_list2[2254:], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_16F_PU'], frag_b_tag2, 2)


# oligo_list1_1 = add_tag(oligo_list1[:189], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_31R_PU'], 1)
# oligo_list1_2 = add_tag(oligo_list1[189:378], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_17R_PU'], 1)
# oligo_list1_3 = add_tag(oligo_list1[378:567], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_32R_PU'], 1)
# oligo_list1_4 = add_tag(oligo_list1[567:756], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_79R_PU'], 1)
# oligo_list1_5 = add_tag(oligo_list1[756:945], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_94R_PU'], 1)
# oligo_list1_6 = add_tag(oligo_list1[945:1134], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_49R_PU'], 1)
# oligo_list1_7 = add_tag(oligo_list1[1134:], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_5R_PU'], 1)
# oligo_list1_8 = add_tag(oligo_list1, a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_3R_PU'], 1)

# oligo_list2_1 = add_tag(oligo_list2[:189], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_8F_PU'], frag_b_tag2, 2)
# oligo_list2_2 = add_tag(oligo_list2[189:378], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_18F_PU'], frag_b_tag2, 2)
# oligo_list2_3 = add_tag(oligo_list2[378:567], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_9F_PU'], frag_b_tag2, 2)
# oligo_list2_4 = add_tag(oligo_list2[567:756], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_10F_PU'], frag_b_tag2, 2)
# oligo_list2_5 = add_tag(oligo_list2[756:945], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_12F_PU'], frag_b_tag2, 2)
# oligo_list2_6 = add_tag(oligo_list2[945:1134], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_5F_PU'], frag_b_tag2, 2)
# oligo_list2_7 = add_tag(oligo_list2[1134:], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_2F_PU'], frag_b_tag2, 2)
# oligo_list2_8 = add_tag(oligo_list2, b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_16F_PU'], frag_b_tag2, 2)


# full_len = len(full_lib1_A) + len(full_lib1_B) + len(full_lib2_A) +len(full_lib2_B) + len(full_lib3_A) + len(full_lib3_B) + len(full_lib4_A) + len(full_lib4_B)
# sub_len = len(oligo_list1_1)*12 + len(oligo_list1_7)*2
# full_len + sub_len
#%%
#lists_of_oligos = [full_lib1_A, full_lib1_B, full_lib2_A, full_lib2_B, full_lib3_A, full_lib3_B, full_lib4_A, full_lib4_B, oligo_list1_1, oligo_list1_2, oligo_list1_3, oligo_list1_4, oligo_list1_5, oligo_list1_6, oligo_list1_7, oligo_list2_1, oligo_list2_2, oligo_list2_3, oligo_list2_4, oligo_list2_5, oligo_list2_6, oligo_list2_7]
#lists_of_oligos = [full_lib1_A, full_lib1_B, full_lib2_A, full_lib2_B, full_lib3_A, full_lib3_B, oligo_list1_1, oligo_list1_2, oligo_list1_3, oligo_list1_4, oligo_list1_5, oligo_list1_6, oligo_list1_7, oligo_list2_1, oligo_list2_2, oligo_list2_3, oligo_list2_4, oligo_list2_5, oligo_list2_6, oligo_list2_7]
lists_of_oligos = [oligo_list1_1, oligo_list1_2, oligo_list1_3, oligo_list1_4, oligo_list1_5, 
                   oligo_list1_6, oligo_list1_7, oligo_list1_8, oligo_list2_1, oligo_list2_2, 
                   oligo_list2_3, oligo_list2_4, oligo_list2_5, oligo_list2_6, oligo_list2_7, oligo_list2_8]

# for i in lists_of_oligos:
#     print(len(i[0]))

#%%
with open('oligos.txt', 'w') as f:
    for i in lists_of_oligos:
        for c in i:
            #if len(c) != 399:
            if len(c) != 359:
                print(len(c))
            f.write(c + '\n')

#%%

def twist_oligos(oligo_list, cut_site, twist_tag1, twist_tag2, my_tag1, my_tag2, list_name):
    
    appended_oligos = []
    for i in oligo_list:
        #if oligos are for fragment A
        #these need an additional 2nt to be the same length as fragment B
        if list_name == 1:
            if len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 397:
                appended_oligos.append('AT' + my_tag1 + cut_site + i + my_tag2)
            elif len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 398:
                appended_oligos.append('A' + my_tag1 + cut_site + i + my_tag2)
            elif len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 399:
                appended_oligos.append(my_tag1 + cut_site + i + my_tag2)
        #if oligos are for fragment B
        elif list_name == 2:
            if len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 397:
                appended_oligos.append(my_tag1 + i + cut_site + my_tag2 + 'AT')
            elif len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 398:
                appended_oligos.append(my_tag1 + i + cut_site + my_tag2 + 'A')
            elif len(twist_tag1) + len(my_tag1) + len(cut_site) + len(i) + len(my_tag2) + len(twist_tag2) == 399:
                appended_oligos.append(my_tag1 + i + cut_site + my_tag2)
    
    return appended_oligos

full_lib1_A = add_tag(oligo_list1, a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_15R_PU'], 1)
full_lib1_B = add_tag(oligo_list2, b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_1F_PU'], frag_b_tag2, 2)
full_lib2_A = add_tag(oligo_list1, a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_4R_PU'], 1)
full_lib2_B = add_tag(oligo_list2, b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_17F_PU'], frag_b_tag2, 2)
full_lib3_A = add_tag(oligo_list1, a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_3R_PU'], 1)
full_lib3_B = add_tag(oligo_list2, b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_16F_PU'], frag_b_tag2, 2)
#full_lib4_A = add_tag(oligo_list1, a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_2R_PU'], 1)
#full_lib4_B = add_tag(oligo_list2, b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_4F_PU'], frag_b_tag2, 2)

#there are 1322 elements in each oligo list, so there will be 6 subpools that 
#have 189 elements and 1 subpool that has 188 elements
oligo_list1_1 = add_tag(oligo_list1[:189], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_31R_PU'], 1)
oligo_list1_2 = add_tag(oligo_list1[189:378], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_17R_PU'], 1)
oligo_list1_3 = add_tag(oligo_list1[378:567], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_32R_PU'], 1)
oligo_list1_4 = add_tag(oligo_list1[567:756], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_79R_PU'], 1)
oligo_list1_5 = add_tag(oligo_list1[756:945], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_94R_PU'], 1)
oligo_list1_6 = add_tag(oligo_list1[945:1134], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_49R_PU'], 1)
oligo_list1_7 = add_tag(oligo_list1[1134:], a_cut, twist_prim_f, twist_prim_r, frag_a_tag1, du_oligos_dna['DO_5R_PU'], 1)

oligo_list2_1 = add_tag(oligo_list2[:189], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_8F_PU'], frag_b_tag2, 2)
oligo_list2_2 = add_tag(oligo_list2[189:378], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_18F_PU'], frag_b_tag2, 2)
oligo_list2_3 = add_tag(oligo_list2[378:567], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_9F_PU'], frag_b_tag2, 2)
oligo_list2_4 = add_tag(oligo_list2[567:756], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_10F_PU'], frag_b_tag2, 2)
oligo_list2_5 = add_tag(oligo_list2[756:945], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_12F_PU'], frag_b_tag2, 2)
oligo_list2_6 = add_tag(oligo_list2[945:1134], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_5F_PU'], frag_b_tag2, 2)
oligo_list2_7 = add_tag(oligo_list2[1134:], b_cut, twist_prim_f, twist_prim_r, du_oligos_dna['DO_2F_PU'], frag_b_tag2, 2)

full_len = len(full_lib1_A) + len(full_lib1_B) + len(full_lib2_A) +len(full_lib2_B) + len(full_lib3_A) + len(full_lib3_B)
sub_len = len(oligo_list1_1)*12 + len(oligo_list1_7)*2
full_len + sub_len
#%%
#lists_of_oligos = [full_lib1_A, full_lib1_B, full_lib2_A, full_lib2_B, full_lib3_A, full_lib3_B, full_lib4_A, full_lib4_B, oligo_list1_1, oligo_list1_2, oligo_list1_3, oligo_list1_4, oligo_list1_5, oligo_list1_6, oligo_list1_7, oligo_list2_1, oligo_list2_2, oligo_list2_3, oligo_list2_4, oligo_list2_5, oligo_list2_6, oligo_list2_7]
lists_of_oligos = [full_lib1_A, full_lib1_B, full_lib2_A, full_lib2_B, full_lib3_A, full_lib3_B, oligo_list1_1, oligo_list1_2, oligo_list1_3, oligo_list1_4, oligo_list1_5, oligo_list1_6, oligo_list1_7, oligo_list2_1, oligo_list2_2, oligo_list2_3, oligo_list2_4, oligo_list2_5, oligo_list2_6, oligo_list2_7]

for i in lists_of_oligos:
    print(len(i[0]))

#%%
with open('oligos.txt', 'w') as f:
    for i in lists_of_oligos:
        for c in i:
            if len(c) != 399:
                print(len(c))
            f.write(c + '\n')


#%%
#oligo_list1_tagged = []
#for i in oligo_list1:
    #need to add 2nt since AscI is 2nt longer than SalI
#    oligo_list1_tagged.append(egfp_f + 'AT' + frag_a_tag1 + a_cut + i + frag_a_tag2)

#oligo_list2_tagged = []
#for i in oligo_list2:
#    oligo_list2_tagged.append(frag_b_tag1 + i + b_cut + frag_d_tag2 + egfp_r_rev)


#%%
with open('oligo_list1_test.txt', 'w') as f:
    for i in oligo_list1_tagged:
        f.write(i + '\n')

with open('oligo_list2_test.txt', 'w') as f:
    for i in oligo_list2_tagged:
        f.write(i + '\n')
#%%
#frag_a_tag1 = 'TCTAGAGCATGCACCGTCGAC' #this has SalI in it
#frag_a_tag2 = 'AAGCTTACGGGCAACATGGAC' #AC added to 3' end
#frag_b_tag1 = 'TAGCGACTAGGGGTATGCTTT' #TA added to 5' end
#frag_b_tag2 = 'AACCCAGTAAGGGTCATGGAC' #AC added to 3' end
#frag_c_tag1 = 'TAGCGACGTCATGCTGTTGTT' #TA added to 5' end
#frag_c_tag2 = 'AAAGTAGAGCCTTCCATGGAC' #AC added to 3' end
#frag_d_tag1 = 'TAGCGAGGCTGACTCATGCTT' #TA added to 5' end
#frag_d_tag1_2 = 'TAGCGAGTGGCATGGCAACTT' #TA added to 5' end
#frag_d_tag2 = 'GGCGCGCCCAGACATGATAAG'

#oligo_list1 = add_tag(oligo_list1, frag_a_tag1, frag_a_tag2)
#oligo_list2 = add_tag(oligo_list2, frag_b_tag1, frag_b_tag2)
#oligo_list3 = add_tag(oligo_list3, frag_c_tag1, frag_c_tag2)
#oligo_list4 = add_tag(oligo_list4, frag_d_tag1, frag_d_tag2)
#oligo_list4_2 = add_tag(oligo_list4_2, fr6ag_d_tag1_2, frag_d_tag2)

#the following lines generate a reference file to be compatible with the tiling mpra counter
#convert seq lists into dictionaries
def Convert(frag, lst):
    res_dct = {frag + '_' + str(i): lst[i] for i in range(len(lst))}
    return res_dct

fragA_dict = Convert('fragmentA', oligo_list1)
fragB_dict = Convert('fragmentB', oligo_list2)
fragC_dict = Convert('fragmentC', oligo_list3)
fragD_dict = Convert('fragmentD', oligo_list4)
fragD_dict_2 = Convert('fragmentD2', oligo_list4_2)

#concatenate dictionaries (** unpacks each dictionary first before remaking one dictionary)
ref_seq_dict = {**fragA_dict, **fragB_dict, **fragC_dict, **fragD_dict, **fragD_dict_2}

#convert dictionary to dataframe and save
ref_seq_df = pd.DataFrame.from_dict(ref_seq_dict, orient = 'index')
ref_seq_df.to_csv('ref_seqs_rnd2.txt', sep = '\t', index = False, header = False)

for k,v in fragA_dict.items():
    print(k,v)
    break
#THIS IS WRONG!!!
#It leaves out some sequences because lists are different lengths
#with open('seqs.txt', 'w') as f:
    #for i1, i2, i3, i4 in zip(oligo_list1, oligo_list2, oligo_list3, oligo_list4):
    #for i1, i2, i3, i4, i5 in zip(oligo_list1, oligo_list2, oligo_list3, oligo_list4, range(len(oligo_list4))):
        #f.write('fragA_' + str(i5) + '\t' + reverse_complement(i1)[2:-2] + '\n' + 'fragB_' + str(i5) + '\t' + reverse_complement(i2)[2:-2] + '\n' + 'fragC_' + str(i5) + '\t' + reverse_complement(i3)[2:-2] + '\n' + 'fragD_' + str(i5) + '\t' + reverse_complement(i4)[2:-2] + '\n')
        #f.write('fragA_' + str(i5) + '\t' + i1 + '\n' + 'fragB_' + str(i5) + '\t' + i2 + '\n' + 'fragC_' + str(i5) + '\t' + i3 + '\n' + 'fragD_' + str(i5) + '\t' + i4 + '\n')

#should have done this (write df without the index):
#I now put it above (2/1/24)
#ref_seq_df.to_csv('new_seqs.txt', sep = '\t', index = False, header = False)

#ref_seq_df = ref_seq_df.reset_index()
#ref_seq_df.columns = ['ID', 'sequence']
#print(GC(ref_seq_df['sequence'][0]))

def gc_content(lst):
    gc_content_list = [GC(x) for x in lst]
    return np.mean(gc_content_list), gc_content_list

print(gc_content(oligo_list1)[0])
print(gc_content(oligo_list2)[0])
print(gc_content(oligo_list3)[0])
print(gc_content(oligo_list4)[0])

gc_1 = gc_content(oligo_list1)[1]
plot = sns.distplot(a=gc_1, kde=False, hist=True, bins=50, color='grey', hist_kws={"edgecolor": 'black'})
fig = plot.get_figure()
fig.savefig('gc_content_fragA.png')

gc_2 = gc_content(oligo_list2)[1]
plot = sns.distplot(a=gc_2, kde=False, hist=True, bins=50, color='blue', hist_kws={"edgecolor": 'black'})
fig = plot.get_figure()
fig.savefig('gc_content_fragB.png')

gc_3 = gc_content(oligo_list3)[1]
plot = sns.distplot(a=gc_3, kde=False, hist=True, bins=50, color='green', hist_kws={"edgecolor": 'black'})
fig = plot.get_figure()
fig.savefig('gc_content_fragC.png')

gc_4 = gc_content(oligo_list4)[1]
plot = sns.distplot(a=gc_4, kde=False, hist=True, bins=50, color='red', hist_kws={"edgecolor": 'black'})
fig = plot.get_figure()
fig.savefig('gc_content_fragD.png')

plot2 = sns.distplot(a=gc_1, kde=False, hist=True, bins=100, color='purple', hist_kws={"edgecolor": 'black'})
plot2 = sns.distplot(a=gc_2, kde=False, hist=True, bins=100, color='blue', hist_kws={"edgecolor": 'black'})
plot2 = sns.distplot(a=gc_3, kde=False, hist=True, bins=100, color='green', hist_kws={"edgecolor": 'black'})
plot2 = sns.distplot(a=gc_4, kde=False, hist=True, bins=100, color='red', hist_kws={"edgecolor": 'black'})
fig2 = plot2.get_figure()
fig2.savefig('gc_content_overlay.png')
#all_seqs.to_csv('metadata.csv', index = False)

#with open('seqs_OG.txt', 'w') as f:
    #for i1, i2, i3, i4 in zip(oligo_list1, oligo_list2, oligo_list3, oligo_list4):
#    for i1, i2, i3, i4, i5, gc1, gc2, gc3, gc4 in zip(oligo_list1, oligo_list2, oligo_list3, oligo_list4, range(len(oligo_list4)), gc_1, gc_2, gc_3, gc_4):
#        f.write('fragA_' + str(i5) + '\t' + reverse_complement(i1)[2:-2] + str(gc1) + '\n' + 'fragB_' + str(i5) + '\t' + reverse_complement(i2)[2:-2] + str(gc2) + '\n' + 'fragC_' + str(i5) + '\t' + reverse_complement(i3)[2:-2] + str(gc3) + '\n' + 'fragD_' + str(i5) + '\t' + reverse_complement(i4)[2:-2] + str(gc4) + '\n')


#%%
############################################
#make a function that accepts split_seq_<x>_motif(s) as the argument
#it puts pairs together to check if a motif is formed at the junction
#of the two fragments. If so, it parses these fragments to a new list
#becuase they'll need to processed differently than the "binary" fragments.
#then I'll need to check how many fragments are the "same" because they'll
#need different primer sets.
def motif_break(seq_list, motif):
    broken = []
    unbroken = []
    count = 0
    part_check = 0
    #for seq in range(0, len(seq_list), 4):
    for c in seq_list:
        for seq in range(len(c)):
            count += 1
            #first check individual sequences for motif
            #print((c[seq]))
            try:
                seqA = Seq(c[seq])
                resA = SeqUtils.nt_search(str.upper(str(seqA)), motif) 
                resA.pop(0)
                seqB = Seq(c[seq+1])
                resB = SeqUtils.nt_search(str.upper(str(seqB)), motif) 
                resB.pop(0)
                cat_seq = Seq(''.join([str(seqA), str(seqB)]))
                res_cat = SeqUtils.nt_search(str.upper(str(cat_seq)), motif)
                res_cat.pop(0)
                #print(resA, resB, res_cat)
                if len(res_cat) > len(resA) + len(resB):
                    if c[seq] not in broken:
                        broken.append(c[seq])
                        part_check += 1
                    if c[seq+1] not in broken:
                        broken.append(c[seq+1])
                        part_check += 1
                else:
                    unbroken.append(c[seq])
                    part_check += 1
            except IndexError:
                pass
            #break
        #break
            #need this last if statement to place the final sequence in one of the
            #returned lists
    if seq_list[-1][-1] not in unbroken:
        unbroken.append(seq_list[-1][-1])
    else:
        broken.append(seq_list[-1][-1])
    print(count)
    print(part_check)
    return broken, unbroken

#motif_broken, motif_unbroken = motif_break(split_seq_list, 'AASTT')
#print(len(motif_broken))
#print(len(motif_unbroken))

############################################
#%%
# make 7xMotif oligos
# use gfp primers for amplification
egfp_f = 'CTACCCCGACCACATGAAGC'
egfp_r = 'TCTCGTTGGGGTCTTTGCTC'
egpf_revComp = str(Seq(egfp_r).reverse_complement())
acsI = 'GGCGCGCC'
# twist + gfp primers (2x each) + 4x ascI sites = 112nt + 117*2 for inserts = 346nt
# need 13 more nt of context for synthesis
# just using a random part of the library 3'UTR because I'm tired of thinking
# and the GC content is alright
fillerSeq = str.upper('tagctggtttgtg')
sevenX_seqs = []
motif7x_list = []
for k,v in motif7x.items():
    motif7x_list.append([k,v])
for idx in range(0, len(motif7x_list), 2):
    # print(motif7x_list[idx][1])
    # print(motif7x_list[idx+1][1])
    # break
    sevenX_seqs.append(egfp_f + acsI + motif7x_list[idx][1] + acsI + 
                       egpf_revComp + fillerSeq + egfp_f + acsI + 
                       motif7x_list[idx+1][1] + acsI + egpf_revComp)
#%%
len(sevenX_seqs)
for i in sevenX_seqs:
    if len(i) != 359:
        print('sequnce is not 359nt')
#%%
with open('7xMotif_359nt.txt', 'w') as f:
    for i in sevenX_seqs:
        f.write(i + '\n')


