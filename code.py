from collections import Counter
from pandas import DataFrame, concat

corpus = []
with open("corpus.txt", "r") as file:
    corpus = file.read().split()

attested_bigrams = [tuple(corpus[i:i+2]) for i in range(len(corpus) - 1)]

unicounts = Counter(corpus)
bicounts = Counter(attested_bigrams)

# TASK 1
rows = []

for bigram in bicounts.keys():
    rows.append([bigram, bicounts[bigram] / unicounts[bigram[0]]])

table_1 = DataFrame(rows, columns=["bigram", "probability"])

# TASK 2
vocabulary = set(corpus)
V = len(vocabulary)
all_bigrams = [(i, j) for i in vocabulary for j in vocabulary]

rows = []

for bigram in all_bigrams:
    rows.append([bigram, (bicounts[bigram] + 1) / (unicounts[bigram[0]] + V)])

table_2 = DataFrame(rows, columns=["bigram", "smoothed probability"])

# TASK 3
counts_of_counts = Counter(bicounts.values())

rows = [[count, frequency] for count, frequency in counts_of_counts.items()]

table_3 = DataFrame(rows, columns=["count", "count of counts"])

# TASK 4

N = len(all_bigrams) + sum(bicounts.values())

rows = []

for bigram in all_bigrams:
    rows.append([bigram, (bicounts[bigram] + 1) * (counts_of_counts[bicounts[bigram] + 1] + 1) / ((counts_of_counts[bicounts[bigram]] + 1) * N)])

table_4 = DataFrame(rows, columns=["bigram", "Good-Turing Discounted probability"])

# TASK 5

p_missing_bigram = (counts_of_counts[1]/sum(bicounts.values()))

# TASK 6

"""
Smoothing the count of counts eliminates the gaps in the raw frequency table obtained from the corpus.
This is necessary to make estimates be more realistic to real natural language, where the occurrance of any utterance is highly unlikely but never zero.
Thus, a finite corpus can not completely accurately give valid probabilities for all utterances (if the universe were to be defined by the corpus, the creativity / productivity of language would fall apart).
"""

