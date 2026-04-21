"""
=============================================================================
STAGE 7: CHUNKING STRATEGY — Why How You Split Text Matters
=============================================================================

WHAT THIS STAGE DOES:
    - Takes a LONGER document and splits it into chunks
    - Shows different chunking strategies (fixed, sentence, overlap)
    - Demonstrates how chunking affects retrieval quality
    - Shows the RIGHT and WRONG way to chunk

WHY THIS STAGE IS NEEDED:
    In real-world RAG, documents are long (pages of text, PDFs, etc.)
    
    If you embed the WHOLE document as one vector:
    - The embedding becomes too generic (averages all meanings)
    - Important details get diluted
    - Retrieval precision drops
    
    CHUNKING = splitting documents into smaller, focused pieces.
    Each chunk gets its own embedding → more precise retrieval.

THE CHUNKING DILEMMA:
    Too small chunks → lose context, fragments don't make sense alone
    Too large chunks → lose precision, embedding becomes generic
    Sweet spot → chunk size that captures a complete thought/topic

=============================================================================
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from stage4_retrieval import SimpleRetriever


# ─────────────────────────────────────────────
# A LONGER DOCUMENT (simulating real-world data)
# ─────────────────────────────────────────────

LONG_DOCUMENT = """
Insurance Claim Processing Guide

Chapter 1: Filing Claims
All insurance claims must include the patient's full name, date of birth, insurance ID number, and the date of service. Claims should be filed electronically using the 837P form for professional claims or the 837I form for institutional claims. Paper claims are still accepted but may take longer to process.

Chapter 2: Timely Filing Requirements
Claims must be submitted within 90 days of the date of service for in-network providers. Out-of-network providers have 180 days to submit claims. Medicare claims have a 12-month filing deadline. Late claims will be denied under the timely filing rule, and the provider cannot bill the patient for the denied amount.

Chapter 3: Prior Authorization
Prior authorization is required for all elective surgeries, advanced imaging (MRI, CT, PET scans), specialty medications, and durable medical equipment over $500. Authorization requests must be submitted at least 5 business days before the scheduled service. Emergency services never require prior authorization.

Chapter 4: Denial Management
Common denial codes include CO-16 (missing information), CO-50 (not medically necessary), PR-1 (deductible amount), and CO-4 (procedure code inconsistent with modifier). When a claim is denied, review the denial reason code, gather supporting documentation, and submit an appeal within 60 days. First-level appeals have a 70% overturn rate when properly documented.

Chapter 5: Coordination of Benefits
When a patient has multiple insurance plans, the birthday rule determines the primary payer for dependent children. The plan of the parent whose birthday falls earlier in the calendar year is primary. For employed adults, the employer plan is typically primary. Medicare is secondary to employer group health plans for active employees.

Chapter 6: Modifier Usage
Modifier 25 indicates a significant, separately identifiable E/M service on the same day as a procedure. Modifier 59 indicates distinct procedural service. Modifier 76 indicates a repeat procedure by the same physician. Incorrect modifier usage is one of the top reasons for claim denials and audits.
"""


# ─────────────────────────────────────────────
# CHUNKING STRATEGIES
# ─────────────────────────────────────────────

def chunk_fixed_size(text, chunk_size=200, overlap=0):
    """
    Strategy 1: Fixed-size chunks (character-based)
    
    Simply cut the text every N characters.
    
    PROS: Simple, predictable chunk size
    CONS: May cut in the middle of sentences or words!
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({
                "text": chunk,
                "method": "fixed_size",
                "start": start,
                "end": end
            })
        start = end - overlap  # Overlap allows context to span chunks
    return chunks


def chunk_by_sentence(text, sentences_per_chunk=3):
    """
    Strategy 2: Sentence-based chunks
    
    Split on sentence boundaries, group N sentences per chunk.
    
    PROS: Never cuts mid-sentence
    CONS: Sentence detection can fail on abbreviations (Dr., etc.)
    """
    import re
    # Simple sentence splitting (could use NLTK for better results)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s for s in sentences if s.strip()]
    
    chunks = []
    for i in range(0, len(sentences), sentences_per_chunk):
        group = sentences[i:i + sentences_per_chunk]
        chunk_text = " ".join(group)
        if chunk_text.strip():
            chunks.append({
                "text": chunk_text.strip(),
                "method": "sentence",
                "sentence_range": f"{i+1}-{min(i+sentences_per_chunk, len(sentences))}"
            })
    return chunks


def chunk_by_paragraph(text):
    """
    Strategy 3: Paragraph-based chunks (semantic boundaries)
    
    Split on double newlines — respects the document's structure.
    
    PROS: Each chunk is a complete thought/section
    CONS: Uneven chunk sizes
    """
    paragraphs = text.strip().split("\n\n")
    chunks = []
    for i, para in enumerate(paragraphs):
        para = para.strip()
        if para and len(para) > 20:  # Skip very short fragments
            chunks.append({
                "text": para,
                "method": "paragraph",
                "paragraph_index": i
            })
    return chunks


def chunk_by_section(text):
    """
    Strategy 4: Section-based chunks (heading-aware)
    
    Split on "Chapter" headers — preserves document structure.
    
    PROS: Each chunk is a complete topic
    CONS: Requires known structure markers
    """
    import re
    sections = re.split(r'(Chapter \d+:[^\n]+)', text)
    
    chunks = []
    current_title = "Introduction"
    for part in sections:
        part = part.strip()
        if not part:
            continue
        if part.startswith("Chapter"):
            current_title = part
        elif len(part) > 20:
            chunks.append({
                "text": f"{current_title}\n{part}" if current_title else part,
                "method": "section",
                "section_title": current_title
            })
    return chunks


def chunk_with_overlap(text, chunk_size=300, overlap=50):
    """
    Strategy 5: Fixed-size with overlap
    
    Like fixed-size, but chunks overlap by N characters.
    This ensures information at chunk boundaries isn't lost.
    
    PROS: No information loss at boundaries
    CONS: Some duplication of text
    """
    return chunk_fixed_size(text, chunk_size=chunk_size, overlap=overlap)


# ─────────────────────────────────────────────
# COMPARISON FUNCTIONS
# ─────────────────────────────────────────────

def display_chunks(chunks, strategy_name):
    """Display all chunks from a strategy."""
    print(f"\n  {'═' * 66}")
    print(f"  Strategy: {strategy_name}")
    print(f"  {'═' * 66}")
    print(f"  Total chunks: {len(chunks)}")
    
    sizes = [len(c['text']) for c in chunks]
    print(f"  Chunk sizes: min={min(sizes)}, max={max(sizes)}, avg={np.mean(sizes):.0f} chars")
    
    for i, chunk in enumerate(chunks):
        print(f"\n  ── Chunk {i+1} ({len(chunk['text'])} chars) ──")
        text_preview = chunk['text'][:120].replace('\n', ' ')
        print(f"  \"{text_preview}...\"")


def test_retrieval_quality(chunks, test_queries, model):
    """
    Test how well each chunking strategy works for retrieval.
    Embeds chunks, runs queries, and shows which chunks are retrieved.
    """
    # Create documents from chunks
    documents = [
        {"id": i+1, "text": c["text"], "topic": c.get("section_title", "general")}
        for i, c in enumerate(chunks)
    ]
    
    # Build retriever
    retriever = SimpleRetriever.__new__(SimpleRetriever)
    retriever.model = model
    retriever.documents = documents
    texts = [doc["text"] for doc in documents]
    retriever.embeddings = model.encode(texts)
    
    print(f"\n  Retrieval quality test ({len(chunks)} chunks):")
    
    results_summary = []
    for query in test_queries:
        results, _, all_sims = retriever.retrieve(query, top_k=2)
        top_score = results[0]['similarity'] if results else 0
        
        print(f"\n    Q: \"{query}\"")
        print(f"    Top match (score={top_score:.4f}): \"{results[0]['text'][:80]}...\"")
        
        results_summary.append({
            "query": query,
            "top_score": top_score,
            "top_text": results[0]['text'][:80] if results else ""
        })
    
    avg_score = np.mean([r['top_score'] for r in results_summary])
    print(f"\n    Average top score: {avg_score:.4f}")
    return avg_score


# ─────────────────────────────────────────────
# MAIN: Run Stage 7
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  STAGE 7: Chunking Strategies — How Splitting Affects Quality")
    print("=" * 70)
    
    print(f"\n  Document length: {len(LONG_DOCUMENT)} characters")
    print(f"  Document words: {len(LONG_DOCUMENT.split())} words")
    
    # Load model once
    print("\n  Loading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # ── Apply all strategies ──
    strategies = {
        "Fixed Size (200 chars, no overlap)": chunk_fixed_size(LONG_DOCUMENT, 200, 0),
        "Fixed Size (300 chars, 50 overlap)": chunk_with_overlap(LONG_DOCUMENT, 300, 50),
        "Sentence-based (3 per chunk)": chunk_by_sentence(LONG_DOCUMENT, 3),
        "Paragraph-based": chunk_by_paragraph(LONG_DOCUMENT),
        "Section-based (Chapter headers)": chunk_by_section(LONG_DOCUMENT),
    }
    
    # Display all strategies
    for name, chunks in strategies.items():
        display_chunks(chunks, name)
    
    # ── Compare retrieval quality ──
    print(f"\n\n{'═' * 70}")
    print(f"  EXPERIMENT: Which chunking works best for retrieval?")
    print(f"{'═' * 70}")
    
    test_queries = [
        "What is the timely filing deadline?",
        "Which procedures need prior authorization?",
        "How do I appeal a denied claim?",
        "What is modifier 25?",
    ]
    
    scores = {}
    for name, chunks in strategies.items():
        print(f"\n{'─' * 70}")
        print(f"  Testing: {name}")
        print(f"{'─' * 70}")
        avg = test_retrieval_quality(chunks, test_queries, model)
        scores[name] = avg
    
    # ── Final comparison ──
    print(f"\n\n{'═' * 70}")
    print(f"  FINAL RANKING: Chunking Strategies by Average Retrieval Score")
    print(f"{'═' * 70}")
    
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    for rank, (name, score) in enumerate(sorted_scores, 1):
        bar = "█" * int(score * 40)
        print(f"\n  #{rank} {name}")
        print(f"     Score: {score:.4f} {bar}")
    
    # ── Show the problem with bad chunking ──
    print(f"\n\n{'═' * 70}")
    print(f"  DEMONSTRATION: Why bad chunking fails")
    print(f"{'═' * 70}")
    
    bad_chunks = chunk_fixed_size(LONG_DOCUMENT, chunk_size=80, overlap=0)
    print(f"\n  Tiny chunks (80 chars) — see the problem:")
    for i, c in enumerate(bad_chunks[:5]):
        print(f"    Chunk {i+1}: \"{c['text']}\"")
        if c['text'][-1] not in '.!?':
            print(f"      ⚠ CUT MID-SENTENCE!")
    
    print(f"""
  WHY THIS IS BAD:
    - "Claims must be submitted within 90" gets cut off
    - The answer is split across two chunks
    - The embedding won't capture the complete meaning
    - Retrieval finds fragments, not answers
    """)
    
    print("\n" + "=" * 70)
    print("  STAGE 7 COMPLETE")
    print("=" * 70)
    print("""
  WHAT WE LEARNED:
    ✓ Chunking dramatically affects retrieval quality
    ✓ Section-based chunking preserves document structure
    ✓ Overlap prevents information loss at boundaries
    ✓ Too-small chunks fragment meaning
    ✓ Too-large chunks dilute specificity
    
  CHUNKING BEST PRACTICES:
    1. Use semantic boundaries (sections, paragraphs) when possible
    2. Add overlap (10-20%) to prevent boundary information loss
    3. Each chunk should be self-contained (understandable alone)
    4. Typical chunk sizes: 200-500 tokens for most RAG systems
    5. Test different strategies with YOUR specific queries
    
  NEXT STEP (Stage 8):
    Wrap everything into a simple API so others can query the system.
    """)
