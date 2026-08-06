from collections import Counter
import pandas as pd

# ==========================================
# DATA PREPARATION
# ==========================================
with open("corpus.txt", "r") as file:
    corpus = file.read().split()

# Create bigrams and count frequencies
attested_bigrams = [tuple(corpus[i:i+2]) for i in range(len(corpus) - 1)]
unicounts = Counter(corpus)
bicounts = Counter(attested_bigrams)

vocabulary = set(corpus)
V = len(vocabulary)
all_bigrams = [(i, j) for i in vocabulary for j in vocabulary]


# ==========================================
# TASK 1: MLE Bigram Probabilities
# ==========================================
rows_1 = []
# Loop over keys (unique bigrams) instead of attested_bigrams to avoid duplicates
for bigram in bicounts.keys(): 
    mle_prob = bicounts[bigram] / unicounts[bigram[0]]
    rows_1.append([bigram, mle_prob])

table_1 = pd.DataFrame(rows_1, columns=["bigram", "probability"])


# ==========================================
# TASK 2: Laplace Smoothing
# ==========================================
rows_2 = []
for bigram in all_bigrams:
    # (Count + 1) / (Unigram Count + V)
    laplace_prob = (bicounts[bigram] + 1) / (unicounts[bigram[0]] + V)
    rows_2.append([bigram, laplace_prob])

table_2 = pd.DataFrame(rows_2, columns=["bigram", "smoothed probability"])


# ==========================================
# TASK 3: Count-of-Counts
# ==========================================
counts_of_counts = Counter(bicounts.values())

# Calculate N_0 (the number of unseen bigrams) and add it to the Counter
counts_of_counts[0] = len(all_bigrams) - len(bicounts)

# Sort by the count (0, 1, 2...) for a prettier table
rows_3 = [[count, frequency] for count, frequency in sorted(counts_of_counts.items())]
table_3 = pd.DataFrame(rows_3, columns=["count", "count of counts"])


# ==========================================
# TASK 4: Good-Turing Discounting
# ==========================================
# N is strictly the total number of observed bigram tokens
N = sum(bicounts.values()) 
rows_4 = []

for bigram in all_bigrams:
    c = bicounts[bigram]
    
    # Add-one smoothing applied to the count-of-counts
    Nc_smoothed = counts_of_counts[c] + 1
    Nc_next_smoothed = counts_of_counts[c + 1] + 1
    
    # Calculate the adjusted count (c*)
    c_star = (c + 1) * (Nc_next_smoothed / Nc_smoothed)
    
    # Calculate final probability
    gt_prob = c_star / N
    rows_4.append([bigram, gt_prob])

table_4 = pd.DataFrame(rows_4, columns=["bigram", "Good-Turing probability"])


# ==========================================
# TASK 5: Missing Bigram Probability
# ==========================================
# The probability of ONE specific unseen bigram
p_missing_bigram = counts_of_counts[1] / (N * counts_of_counts[0])


# ==========================================
# TASK 6: Why smooth the count-of-counts?
# ==========================================
"""
Smoothing the count-of-counts eliminates gaps (zeros) in the frequency table 
obtained from the corpus. Because a finite corpus cannot capture every valid 
utterance, leaving these gaps untouched would cause the Good-Turing formula 
to output zero probabilities or division-by-zero errors. Smoothing these values 
keeps the math stable and creates a more realistic language model, acknowledging 
that while the occurrence of an unseen utterance is highly unlikely, it is never zero.
"""

# PRINT TABLE
# table_print = table_1.sort_values(by="probability", ascending=False)
# print(table_print)