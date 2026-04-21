"""
=============================================================================
STAGE 3: SIMILARITY SEARCH — How We Find Relevant Documents
=============================================================================

WHAT THIS STAGE DOES:
    - Takes a query and computes its embedding
    - Compares the query vector against ALL document vectors
    - Uses COSINE SIMILARITY to measure how close they are
    - Shows the full similarity matrix

WHY THIS STAGE IS NEEDED:
    This is the CORE of RAG retrieval. We need to find which documents
    in our knowledge base are most relevant to the user's question.
    
    We do this by measuring the "angle" between vectors:
    - If two vectors point in the same direction → similar meaning
    - If two vectors point in different directions → different meaning

HOW COSINE SIMILARITY WORKS:
    
    cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
    
    Where:
        A · B     = dot product (multiply corresponding elements, sum them)
        ||A||     = magnitude of A (square root of sum of squares)
    
    Result range: -1 to 1
        1.0  = identical direction (same meaning)
        0.0  = perpendicular (unrelated)
       -1.0  = opposite direction (opposite meaning)

    In practice, sentence embeddings are usually between 0 and 1.

=============================================================================
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from stage1_dataset import knowledge_base


# ─────────────────────────────────────────────
# STEP 1: Implement cosine similarity FROM SCRATCH
# ─────────────────────────────────────────────
# We implement it manually first so you see exactly what happens.

def cosine_similarity_manual(vec_a, vec_b):
    """
    Calculate cosine similarity between two vectors — MANUALLY.
    
    This shows you exactly what's computed:
    1. Dot product: multiply element-wise, sum up
    2. Magnitudes: sqrt of sum of squares
    3. Divide dot product by product of magnitudes
    """
    # Step 1: Dot product
    dot_product = np.sum(vec_a * vec_b)
    
    # Step 2: Magnitudes
    magnitude_a = np.sqrt(np.sum(vec_a ** 2))
    magnitude_b = np.sqrt(np.sum(vec_b ** 2))
    
    # Step 3: Cosine similarity
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0
    
    similarity = dot_product / (magnitude_a * magnitude_b)
    return similarity


def show_cosine_math(vec_a, vec_b, label_a="A", label_b="B"):
    """Show the step-by-step math of cosine similarity."""
    # Use only first 5 dimensions for readability
    a_short = vec_a[:5]
    b_short = vec_b[:5]
    
    print(f"\n  Step-by-step cosine similarity ({label_a} vs {label_b}):")
    print(f"  Using first 5 of {len(vec_a)} dimensions for clarity:\n")
    
    print(f"  {label_a}[:5] = {np.round(a_short, 4)}")
    print(f"  {label_b}[:5] = {np.round(b_short, 4)}")
    
    # Element-wise multiplication
    products = a_short * b_short
    print(f"\n  Element-wise multiply: {np.round(products, 4)}")
    print(f"  Sum (partial dot product): {np.round(np.sum(products), 4)}")
    
    # Full calculation
    full_dot = np.sum(vec_a * vec_b)
    mag_a = np.sqrt(np.sum(vec_a ** 2))
    mag_b = np.sqrt(np.sum(vec_b ** 2))
    similarity = full_dot / (mag_a * mag_b)
    
    print(f"\n  Full calculation (all {len(vec_a)} dimensions):")
    print(f"  Dot product:    {full_dot:.4f}")
    print(f"  Magnitude of {label_a}: {mag_a:.4f}")
    print(f"  Magnitude of {label_b}: {mag_b:.4f}")
    print(f"  Cosine sim:     {full_dot:.4f} / ({mag_a:.4f} × {mag_b:.4f}) = {similarity:.4f}")
    
    return similarity


# ─────────────────────────────────────────────
# STEP 2: Compare a query against all documents
# ─────────────────────────────────────────────

def compute_all_similarities(query_text, query_embedding, doc_embeddings, documents):
    """
    Compute similarity between query and EVERY document.
    Returns sorted results.
    """
    results = []
    
    for i, (doc, doc_emb) in enumerate(zip(documents, doc_embeddings)):
        sim = cosine_similarity_manual(query_embedding, doc_emb)
        results.append({
            "doc_id": doc["id"],
            "topic": doc["topic"],
            "text": doc["text"],
            "similarity": sim
        })
    
    # Sort by similarity (highest first)
    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results


def display_similarity_results(query, results):
    """Display all documents ranked by similarity to the query."""
    print(f"\n  Query: \"{query}\"")
    print(f"  {'─' * 60}")
    print(f"  {'Rank':<6} {'Doc ID':<8} {'Topic':<18} {'Similarity':<12} {'Match?'}")
    print(f"  {'─' * 60}")
    
    for rank, r in enumerate(results, 1):
        # Visual indicator of similarity strength
        if r["similarity"] > 0.5:
            match = "★★★ HIGH"
        elif r["similarity"] > 0.3:
            match = "★★  MEDIUM"
        elif r["similarity"] > 0.15:
            match = "★   LOW"
        else:
            match = "·   NONE"
        
        print(f"  {rank:<6} {r['doc_id']:<8} {r['topic']:<18} {r['similarity']:<12.4f} {match}")
    
    # Show text of top match
    top = results[0]
    print(f"\n  BEST MATCH (Doc {top['doc_id']}, similarity={top['similarity']:.4f}):")
    print(f"  \"{top['text']}\"")


# ─────────────────────────────────────────────
# STEP 3: Visualize the similarity distribution
# ─────────────────────────────────────────────

def visualize_similarities(results):
    """Simple ASCII bar chart of similarities."""
    print(f"\n  Similarity Distribution:")
    print(f"  {'─' * 50}")
    
    for r in results:
        bar_length = int(r["similarity"] * 40)
        bar = "█" * bar_length + "░" * (40 - bar_length)
        print(f"  Doc {r['doc_id']:>2} │{bar}│ {r['similarity']:.4f}")


# ─────────────────────────────────────────────
# MAIN: Run Stage 3
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  STAGE 3: Similarity Search — Finding Relevant Documents")
    print("=" * 70)
    
    # Load model and create document embeddings
    print("\n  Loading sentence transformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    texts = [doc["text"] for doc in knowledge_base]
    print("  Creating document embeddings...")
    doc_embeddings = model.encode(texts, show_progress_bar=True)
    print(f"  Created {len(doc_embeddings)} document embeddings of dimension {doc_embeddings.shape[1]}")
    
    # ── Test with multiple queries ──
    test_queries = [
        "What does denial code CO-16 mean?",
        "How do I appeal a denied claim?",
        "What is prior authorization?",
        "What is HIPAA?",
    ]
    
    for query in test_queries:
        print("\n" + "=" * 70)
        
        # Embed the query
        query_embedding = model.encode([query])[0]
        print(f"\n  Query embedding shape: {query_embedding.shape}")
        print(f"  Query embedding (first 10): {np.round(query_embedding[:10], 4)}")
        
        # Compute similarities
        results = compute_all_similarities(query, query_embedding, doc_embeddings, knowledge_base)
        
        # Display ranked results
        display_similarity_results(query, results)
        
        # Visualize
        visualize_similarities(results)
    
    # ── Show the math for one example ──
    print("\n" + "=" * 70)
    print("  DEEP DIVE: Cosine Similarity Math")
    print("=" * 70)
    
    query = "What does denial code CO-16 mean?"
    query_emb = model.encode([query])[0]
    
    # Compare query vs best match (Doc 1 — about CO-16)
    doc1_emb = doc_embeddings[0]
    show_cosine_math(query_emb, doc1_emb, "Query", "Doc1(CO-16)")
    
    # Compare query vs worst match
    worst_idx = 9  # HIPAA doc — least related to CO-16
    doc10_emb = doc_embeddings[worst_idx]
    show_cosine_math(query_emb, doc10_emb, "Query", "Doc10(HIPAA)")
    
    print("\n" + "=" * 70)
    print("  STAGE 3 COMPLETE")
    print("=" * 70)
    print("""
  WHAT WE LEARNED:
    ✓ Cosine similarity measures angle between vectors
    ✓ Higher similarity = more relevant document
    ✓ The model understands semantics (CO-16 query matches CO-16 doc)
    ✓ We can rank ALL documents by relevance
    
  WHAT CAN GO WRONG:
    ⚠ Short queries may match multiple docs with similar scores
    ⚠ Very generic queries don't discriminate well
    ⚠ If the answer isn't in the knowledge base, top results
      will still be returned (but with low scores)
    
  NEXT STEP (Stage 4):
    Select only the TOP-K most relevant documents.
    We don't want to send ALL documents to the LLM — 
    just the best matches.
    """)
