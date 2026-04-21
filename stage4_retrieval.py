"""
=============================================================================
STAGE 4: TOP-K RETRIEVAL — Selecting the Best Documents
=============================================================================

WHAT THIS STAGE DOES:
    - Takes the similarity scores from Stage 3
    - Selects only the TOP-K most relevant documents
    - Shows how K affects what the LLM will see
    - Introduces a simple retriever class

WHY THIS STAGE IS NEEDED:
    We can't send ALL documents to the LLM because:
    1. LLMs have a context window limit (max tokens they can read)
    2. Irrelevant documents add noise and confuse the LLM
    3. More tokens = more cost (API pricing is per token)
    4. Less relevant context = better focused answers

    Top-K retrieval is the filter: "Give me only the K best matches."

HOW TO CHOOSE K:
    K=1: Very focused, might miss context
    K=3: Good balance (most common default)
    K=5: More context, but may include noise
    K=10: Too much — likely includes irrelevant docs

=============================================================================
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from stage1_dataset import knowledge_base


class SimpleRetriever:
    """
    A simple retrieval engine that:
    1. Embeds all documents once
    2. For each query, embeds the query
    3. Computes cosine similarity
    4. Returns Top-K results
    
    This is the CORE component of RAG.
    """
    
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        print(f"  Initializing retriever with model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None
    
    def index_documents(self, documents):
        """
        Index documents = compute and store their embeddings.
        
        In production, this is done ONCE and stored in a vector database.
        """
        self.documents = documents
        texts = [doc["text"] for doc in documents]
        self.embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"  Indexed {len(documents)} documents")
        print(f"  Embedding matrix shape: {self.embeddings.shape}")
    
    def retrieve(self, query, top_k=3, min_score=0.0):
        """
        Retrieve the Top-K most relevant documents for a query.
        
        Parameters:
            query: The user's question (string)
            top_k: Number of documents to return
            min_score: Minimum similarity threshold (ignore below this)
        
        Returns:
            List of (document, similarity_score) tuples
        """
        # Step 1: Embed the query
        query_embedding = self.model.encode([query])[0]
        
        # Step 2: Compute cosine similarity with all documents
        similarities = []
        for i, doc_emb in enumerate(self.embeddings):
            # Cosine similarity formula
            dot_product = np.dot(query_embedding, doc_emb)
            norm_q = np.linalg.norm(query_embedding)
            norm_d = np.linalg.norm(doc_emb)
            sim = dot_product / (norm_q * norm_d)
            similarities.append(sim)
        
        similarities = np.array(similarities)
        
        # Step 3: Get Top-K indices (sorted by similarity, descending)
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Step 4: Filter by minimum score and build results
        results = []
        for idx in top_indices:
            if similarities[idx] >= min_score:
                results.append({
                    "rank": len(results) + 1,
                    "doc_id": self.documents[idx]["id"],
                    "topic": self.documents[idx]["topic"],
                    "text": self.documents[idx]["text"],
                    "similarity": float(similarities[idx])
                })
        
        return results, query_embedding, similarities


def display_retrieval(query, results, all_similarities):
    """Display retrieval results with full transparency."""
    print(f"\n  ┌{'─' * 66}┐")
    print(f"  │ Query: {query:<57} │")
    print(f"  └{'─' * 66}┘")
    
    # Show all similarity scores
    print(f"\n  All similarity scores (showing why these docs were chosen):")
    sorted_indices = np.argsort(all_similarities)[::-1]
    for idx in sorted_indices:
        score = all_similarities[idx]
        selected = "  ◄── SELECTED" if any(r["doc_id"] == idx + 1 for r in results) else ""
        bar = "█" * int(score * 30)
        print(f"    Doc {idx+1:>2}: {score:.4f} {bar}{selected}")
    
    # Show selected documents
    print(f"\n  Retrieved {len(results)} documents (Top-K):")
    print(f"  {'─' * 66}")
    
    for r in results:
        print(f"\n  [Rank {r['rank']}] Doc {r['doc_id']} | Topic: {r['topic']} | Score: {r['similarity']:.4f}")
        print(f"  Text: {r['text']}")
    
    print(f"\n  {'─' * 66}")


def demonstrate_k_impact(retriever, query):
    """Show how different values of K affect retrieval."""
    print(f"\n  {'=' * 66}")
    print(f"  EXPERIMENT: How does K affect what the LLM sees?")
    print(f"  Query: \"{query}\"")
    print(f"  {'=' * 66}")
    
    for k in [1, 3, 5]:
        results, _, _ = retriever.retrieve(query, top_k=k)
        print(f"\n  ── K={k} → {len(results)} document(s) retrieved ──")
        for r in results:
            print(f"    Doc {r['doc_id']} (score={r['similarity']:.4f}): {r['text'][:70]}...")
        
        # Analysis
        if results:
            scores = [r['similarity'] for r in results]
            print(f"    Score range: {min(scores):.4f} to {max(scores):.4f}")
            print(f"    Score gap (best - worst): {max(scores) - min(scores):.4f}")
    
    print(f"""
  INSIGHT:
    K=1 → Very focused, but might miss supporting context
    K=3 → Good balance — gets the main answer + related info  
    K=5 → More context but includes less relevant docs
    
    The "right" K depends on your use case.
    For most RAG applications, K=3 is a solid default.
    """)


def demonstrate_min_score(retriever, query):
    """Show how minimum score threshold filters noisy results."""
    print(f"\n  {'=' * 66}")
    print(f"  EXPERIMENT: Minimum Score Threshold")
    print(f"  Query: \"{query}\"")
    print(f"  {'=' * 66}")
    
    for min_score in [0.0, 0.2, 0.4]:
        results, _, _ = retriever.retrieve(query, top_k=5, min_score=min_score)
        print(f"\n  ── min_score={min_score} → {len(results)} document(s) pass filter ──")
        for r in results:
            marker = "✓" if r['similarity'] > 0.3 else "?"
            print(f"    {marker} Doc {r['doc_id']} (score={r['similarity']:.4f}): {r['text'][:60]}...")
    
    print(f"""
  INSIGHT:
    min_score=0.0 → Returns K results no matter how bad they are
    min_score=0.2 → Filters out clearly irrelevant documents  
    min_score=0.4 → Only very strong matches pass through
    
    Use min_score to avoid returning garbage when the knowledge
    base doesn't contain the answer.
    """)


# ─────────────────────────────────────────────
# MAIN: Run Stage 4
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  STAGE 4: Top-K Retrieval — Selecting Best Documents")
    print("=" * 70)
    
    # Initialize retriever
    retriever = SimpleRetriever()
    retriever.index_documents(knowledge_base)
    
    # ── Test retrieval with multiple queries ──
    test_queries = [
        "What does denial code CO-16 mean?",
        "How do I appeal a denied claim?",
        "What is prior authorization?",
        "What are coordination of benefits rules?",
    ]
    
    for query in test_queries:
        results, query_emb, all_sims = retriever.retrieve(query, top_k=3)
        display_retrieval(query, results, all_sims)
    
    # ── Show impact of K ──
    demonstrate_k_impact(retriever, "How do I handle denial code CO-16?")
    
    # ── Show impact of min_score ──
    demonstrate_min_score(retriever, "What is quantum computing?")  # Not in KB!
    
    print("\n" + "=" * 70)
    print("  STAGE 4 COMPLETE")
    print("=" * 70)
    print("""
  WHAT WE BUILT:
    ✓ A SimpleRetriever class that indexes and searches documents
    ✓ Top-K selection to limit context sent to LLM
    ✓ Minimum score filtering to avoid returning garbage
    
  KEY INSIGHTS:
    • Top-K controls quantity of context
    • Min-score controls quality of context
    • The retriever is the MOST IMPORTANT part of RAG
    • Bad retrieval = bad answers (garbage in, garbage out)
    
  WHAT CAN GO WRONG:
    ⚠ K too small → misses important context
    ⚠ K too large → dilutes answer with noise
    ⚠ Query not in knowledge base → low scores but still returns results
    ⚠ Need min_score threshold to handle "out of scope" queries
    
  NEXT STEP (Stage 5):
    Build the PROMPT that will be sent to the LLM.
    This is where we combine the query + retrieved documents
    into a structured instruction for the AI to answer.
    """)
