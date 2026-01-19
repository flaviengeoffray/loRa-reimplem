import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import warnings

warnings.filterwarnings("ignore")

DATASET_ID = "mteb/banking77"
sns.set_theme(style="whitegrid")

print(f"--- 1. Loading {DATASET_ID} ---")
dataset = load_dataset(DATASET_ID, trust_remote_code=True)
df = dataset['train'].to_pandas()

if hasattr(dataset["train"].features["label"], "names"):
    label_names = dataset["train"].features["label"].names
    df['label_name'] = df['label'].apply(lambda x: label_names[x])
else:
    df['label_name'] = df['label'].astype(str)

# Calculate simple metrics
df['word_count'] = df['text'].apply(lambda x: len(x.split()))
print(f"Total Samples: {len(df)}")
print(f"Unique Intents: {df['label_name'].nunique()}")
print(f"Duplicates found: {df.duplicated(subset=['text']).sum()}")

# -------------------------------------------------------
# PLOT 1: Structural Analysis (Length by Intent)
# -------------------------------------------------------
print("Generating Plot 1: Length Distribution by Intent...")
# We only plot the Top 20 most frequent intents to keep the chart readable
top_20_intents = df['label_name'].value_counts().nlargest(20).index
subset_df = df[df['label_name'].isin(top_20_intents)]

plt.figure(figsize=(12, 8))
sns.boxplot(x='word_count', y='label_name', data=subset_df, palette="viridis")
plt.title("Word Count Distribution for Top 20 Intents")
plt.xlabel("Number of Words")
plt.ylabel("Intent")
plt.tight_layout()
plt.savefig("eda_1_length_boxplot.png")
print("Saved eda_1_length_boxplot.png")

# -------------------------------------------------------
# PLOT 2: Vocabulary Analysis (Top Bigrams)
# -------------------------------------------------------
print("Generating Plot 2: Top Bigrams...")
def get_top_ngrams(corpus, n=None, n_gram=2):
    vec = CountVectorizer(ngram_range=(n_gram, n_gram), stop_words='english').fit(corpus)
    bag_of_words = vec.transform(corpus)
    sum_words = bag_of_words.sum(axis=0) 
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)
    return words_freq[:n]

top_bigrams = get_top_ngrams(df['text'], n=15, n_gram=2)
x, y = map(list, zip(*top_bigrams))

plt.figure(figsize=(10, 6))
sns.barplot(x=y, y=x, palette="rocket")
plt.title("Top 15 Most Common Phrases (Bigrams)")
plt.xlabel("Frequency")
plt.tight_layout()
plt.savefig("eda_2_top_bigrams.png")
print("Saved eda_2_top_bigrams.png")

# -------------------------------------------------------
# PLOT 3: Word Cloud
# -------------------------------------------------------
print("Generating Plot 3: Word Cloud...")
text_combined = " ".join(review for review in df.text)
wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='magma').generate(text_combined)

plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title("Banking77 Vocabulary Cloud")
plt.tight_layout()
plt.savefig("eda_3_wordcloud.png")
print("Saved eda_3_wordcloud.png")

# -------------------------------------------------------
# PLOT 4: Semantic Projection (2D Map of Dataset)
# -------------------------------------------------------
# This helps see if classes are separable or overlapping.
# We use TF-IDF + SVD (Latent Semantic Analysis) as a lightweight approximation of embeddings.
print("Generating Plot 4: Semantic Projection (LSA)...")

tfidf = TfidfVectorizer(max_features=2000, stop_words='english')
X_tfidf = tfidf.fit_transform(df['text'])

svd = TruncatedSVD(n_components=2, random_state=42)
X_2d = svd.fit_transform(X_tfidf)
df['x_2d'] = X_2d[:, 0]
df['y_2d'] = X_2d[:, 1]

plt.figure(figsize=(12, 10))
sns.scatterplot(x='x_2d', y='y_2d', data=df, color='lightgrey', s=10, alpha=0.5, label='Other')

# Highlight top 5 distinct intents to show clustering
top_5_intents = df['label_name'].value_counts().nlargest(5).index
for intent in top_5_intents:
    subset = df[df['label_name'] == intent]
    sns.scatterplot(x='x_2d', y='y_2d', data=subset, s=20, label=intent, alpha=0.8)

plt.title("Semantic Projection of Banking Queries (TF-IDF + SVD)")
plt.legend(title="Top 5 Intents")
plt.tight_layout()
plt.savefig("eda_4_semantic_projection.png")
print("Saved eda_4_semantic_projection.png")

print("\n--- Advanced EDA Complete ---")
