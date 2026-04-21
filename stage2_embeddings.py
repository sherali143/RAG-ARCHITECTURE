"""
=============================================================================
STAGE 2: TEXT EMBEDDINGS — How Text Becomes Numbers
=============================================================================

WHAT THIS STAGE DOES:
    - Takes each document and converts it into a vector (list of numbers)
    - Shows you EXACTLY what an embedding looks like
    - Explains WHY we need embeddings

WHY THIS STAGE IS NEEDED:
    Computers can't understand text directly. To compare "how similar" 
    two texts are, we need to represent them as numbers.
    
    An EMBEDDING is a list of numbers (a vector) that captures the 
    MEANING of a text. Similar texts will have similar numbers.
    
    Example:
        "cat" → [0.2, 0.8, -0.1, ...]
        "dog" → [0.3, 0.7, -0.2, ...]   ← similar to cat (both animals)
        "car" → [-0.5, 0.1, 0.9, ...]   ← very different from cat

HOW EMBEDDINGS WORK (simplified):
    1. A neural network reads the text
    2. It compresses the meaning into a fixed-size vector
    3. Words/sentences with similar meanings get similar vectors
    4. The vector size (dimension) depends on the model used

WE USE TWO APPROACHES:
    A) TF-IDF (simple, no neural network — for understanding the concept)
    B) Sentence Transformers (real embeddings — for production quality)

=============================================================================
"""

import sys
import numpy as np
from stage1_dataset import knowledge_base

# ─────────────────────────────────────────────
# APPROACH A: TF-IDF Embeddings (Simple, Pure Python-ish)
# ─────────────────────────────────────────────
# TF-IDF = Term Frequency × Inverse Document Frequency
# It measures how important a word is in a document relative to all documents.
#
# TF  = How often a word appears in THIS document
# IDF = How rare a word is across ALL documents
# TF-IDF = TF × IDF → common words get low scores, unique words get high scores

from sklearn.feature_extraction.text import TfidfVectorizer

def create_tfidf_embeddings(documents):
    """
    Convert documents to TF-IDF vectors.
    This is the SIMPLEST form of text → numbers conversion.
    """
    texts = [doc["text"] for doc in documents]
    
    # TfidfVectorizer does:
    # 1. Tokenize text into words
    # 2. Count word frequencies (TF)
    # 3. Calculate how rare each word is (IDF)
    # 4. Multiply TF × IDF for each word
    vectorizer = TfidfVectorizer(
        stop_words='english',  # Remove common words like "the", "is", "a"
        max_features=50        # Keep only top 50 words (for readability)
    )
    
    # Fit and transform: learn vocabulary + create vectors
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    return vectorizer, tfidf_matrix


# ─────────────────────────────────────────────
# APPROACH B: Sentence Transformer Embeddings (Real, Neural)
# ─────────────────────────────────────────────
# These capture SEMANTIC meaning, not just word overlap.
# "claim denied" and "rejection of submission" would be similar
# even though they share NO words.

from sentence_transformers import SentenceTransformer

def create_sentence_embeddings(documents, model_name='all-MiniLM-L6-v2'):
    """
    Convert documents to dense semantic vectors using a pre-trained model.
    
    Model: all-MiniLM-L6-v2
        - Small and fast (80MB)
        - 384-dimensional vectors
        - Good quality for learning purposes
    """
    print(f"\n  Loading model: {model_name}")
    print(f"  (This downloads ~80MB on first run)\n")
    
    model = SentenceTransformer(model_name)
    
    texts = [doc["text"] for doc in documents]
    
    # This is where the magic happens:
    # Each text → 384-dimensional vector
    embeddings = model.encode(texts, show_progress_bar=True)
    
    return model, embeddings


# ─────────────────────────────────────────────
# INSPECTION FUNCTIONS: See what's inside
# ─────────────────────────────────────────────

def inspect_tfidf(vectorizer, tfidf_matrix, documents):
    """Show exactly what TF-IDF produces."""
    print("\n" + "=" * 70)
    print("  APPROACH A: TF-IDF EMBEDDINGS")
    print("=" * 70)
    
    feature_names = vectorizer.get_feature_names_out()
    print(f"\n  Vocabulary size: {len(feature_names)} words")
    print(f"  Vector dimension: {tfidf_matrix.shape[1]}")
    print(f"  Number of documents: {tfidf_matrix.shape[0]}")
    
    # Show vocabulary
    print(f"\n  Top words in vocabulary:")
    print(f"  {list(feature_names[:20])}")
    
    # Show first document's vector
    print(f"\n  --- Document 1 vector (TF-IDF) ---")
    print(f"  Text: \"{documents[0]['text'][:60]}...\"")
    
    vec = tfidf_matrix[0].toarray()[0]
    print(f"  Vector shape: {vec.shape}")
    print(f"  Vector (first 10 values): {np.round(vec[:10], 4)}")
    print(f"  Non-zero values: {np.count_nonzero(vec)} out of {len(vec)}")
    
    # Show which words have high TF-IDF scores
    print(f"\n  Words with highest TF-IDF scores in Doc 1:")
    top_indices = vec.argsort()[-5:][::-1]
    for idx in top_indices:
        if vec[idx] > 0:
            print(f"    '{feature_names[idx]}': {vec[idx]:.4f}")


def inspect_sentence_embeddings(embeddings, documents):
    """Show exactly what sentence embeddings produce."""
    print("\n" + "=" * 70)
    print("  APPROACH B: SENTENCE TRANSFORMER EMBEDDINGS")
    print("=" * 70)
    
    print(f"\n  Embedding shape: {embeddings.shape}")
    print(f"  → {embeddings.shape[0]} documents, each is a {embeddings.shape[1]}-dimensional vector")
    
    # Show first document's embedding
    print(f"\n  --- Document 1 embedding ---")
    print(f"  Text: \"{documents[0]['text'][:60]}...\"")
    print(f"  Vector (first 20 of {embeddings.shape[1]} dimensions):")
    print(f"  {np.round(embeddings[0][:20], 4)}")
    
    print(f"\n  Statistics:")
    print(f"    Min value:  {embeddings[0].min():.4f}")
    print(f"    Max value:  {embeddings[0].max():.4f}")
    print(f"    Mean value: {embeddings[0].mean():.4f}")
    print(f"    Std dev:    {embeddings[0].std():.4f}")
    
    # Show that all vectors have the same dimension
    print(f"\n  All {embeddings.shape[0]} documents are now {embeddings.shape[1]}-dimensional vectors.")
    print(f"  This means we can mathematically compare ANY two documents!")


def compare_approaches(tfidf_matrix, sentence_embeddings):
    """Compare TF-IDF vs Sentence Transformer side by side."""
    print("\n" + "=" * 70)
    print("  COMPARISON: TF-IDF vs Sentence Transformers")
    print("=" * 70)
    
    print(f"""
  ┌─────────────────────┬──────────────────┬──────────────────────┐
  │ Property            │ TF-IDF           │ Sentence Transformer │
  ├─────────────────────┼──────────────────┼──────────────────────┤
  │ Vector dimension    │ {tfidf_matrix.shape[1]:<16} │ {sentence_embeddings.shape[1]:<20} │
  │ Sparse/Dense        │ Sparse           │ Dense                │
  │ Captures semantics  │ No (word overlap) │ Yes (meaning)        │
  │ Speed               │ Very fast        │ Slower               │
  │ Quality             │ Basic            │ High                 │
  └─────────────────────┴──────────────────┴──────────────────────┘
  
  KEY INSIGHT:
    TF-IDF: "claim denied" and "rejected submission" = NO match (no common words)
    Sentence Transformer: "claim denied" and "rejected submission" = MATCH (same meaning)
    
    → For RAG, we want SEMANTIC similarity, so we'll use Sentence Transformers
      going forward. But TF-IDF helps you understand the concept.
    """)


# ─────────────────────────────────────────────
# MAIN: Run Stage 2
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  STAGE 2: Converting Text → Vectors (Embeddings)")
    print("=" * 70)
    
    # A) TF-IDF
    print("\n  Creating TF-IDF embeddings...")
    vectorizer, tfidf_matrix = create_tfidf_embeddings(knowledge_base)
    inspect_tfidf(vectorizer, tfidf_matrix, knowledge_base)
    
    # B) Sentence Transformers
    print("\n  Creating Sentence Transformer embeddings...")
    model, sentence_embeddings = create_sentence_embeddings(knowledge_base)
    inspect_sentence_embeddings(sentence_embeddings, knowledge_base)
    
    # Compare
    compare_approaches(tfidf_matrix, sentence_embeddings)
    
    # Save embeddings for next stage
    np.save("embeddings.npy", sentence_embeddings)
    print("  Saved sentence embeddings to 'embeddings.npy'")
    
    print("\n" + "=" * 70)
    print("  STAGE 2 COMPLETE")
    print("=" * 70)
    print("""
  WHAT WE HAVE NOW:
    ✓ Each document is now a vector (list of 384 numbers)
    ✓ These vectors capture the MEANING of the text
    ✓ Similar texts have similar vectors
    
  WHAT'S NEXT (Stage 3):
    Now that text is numbers, we can MEASURE similarity!
    We'll use cosine similarity to find which documents
    are most similar to a user's question.
    """)
