"""
=============================================================================
STAGE 1: DATASET CREATION + BASIC QUERY INPUT
=============================================================================

WHAT THIS STAGE DOES:
    - Creates a small, simple knowledge base (insurance/RCM domain)
    - Each "document" is a short text about a specific topic
    - Shows how data looks BEFORE any processing
    - Accepts a user query

WHY THIS STAGE IS NEEDED:
    RAG needs a "knowledge base" — a collection of text documents that 
    the system will search through. Think of it as the system's memory.

    Without this, the LLM would only know what it learned during training.
    With RAG, we GIVE it specific, up-to-date information to answer from.

KEY CONCEPT:
    A "document" in RAG doesn't mean a file. It means a chunk of text
    that can be independently retrieved. It could be a sentence, 
    a paragraph, or a section.

=============================================================================
"""

# ─────────────────────────────────────────────
# STEP 1: Define our knowledge base
# ─────────────────────────────────────────────
# These are simple text documents about insurance/RCM (Revenue Cycle Management).
# Each document covers ONE specific topic — this is important for retrieval later.

knowledge_base = [
    {
        "id": 1,
        "text": "Denial code CO-16 means the claim lacks information needed for adjudication. Common causes include missing referring provider NPI, incorrect patient ID, or missing diagnosis codes.",
        "topic": "denial_codes"
    },
    {
        "id": 2,
        "text": "Denial code CO-50 indicates that the service was not deemed medically necessary. This often requires submitting additional clinical documentation or a letter of medical necessity.",
        "topic": "denial_codes"
    },
    {
        "id": 3,
        "text": "Prior authorization is required for MRI, CT scans, and elective surgeries. Failure to obtain prior authorization will result in denial of the claim.",
        "topic": "prior_auth"
    },
    {
        "id": 4,
        "text": "Claims must be submitted within 90 days of the date of service. Late claims will be denied under timely filing rules. Some payers allow 180 days for out-of-network claims.",
        "topic": "billing_rules"
    },
    {
        "id": 5,
        "text": "CPT code 99213 is used for established patient office visits with low to moderate complexity. It requires at least 2 of 3 key components: expanded problem-focused history, examination, and medical decision making of low complexity.",
        "topic": "cpt_codes"
    },
    {
        "id": 6,
        "text": "Coordination of Benefits (COB) determines which insurance pays first when a patient has multiple insurance plans. The primary payer processes the claim first, and the secondary payer covers remaining eligible costs.",
        "topic": "insurance_basics"
    },
    {
        "id": 7,
        "text": "Denial code PR-1 indicates the deductible amount. This means the patient is responsible for paying this amount before insurance coverage begins.",
        "topic": "denial_codes"
    },
    {
        "id": 8,
        "text": "To appeal a denied claim, submit the appeal within 60 days of denial. Include the original claim, denial letter, supporting medical records, and a cover letter explaining why the service was necessary.",
        "topic": "appeals"
    },
    {
        "id": 9,
        "text": "Modifier 25 is appended to an E/M service to indicate a significant, separately identifiable evaluation and management service on the same day as a procedure.",
        "topic": "modifiers"
    },
    {
        "id": 10,
        "text": "HIPAA requires all electronic healthcare transactions to use standardized code sets. Covered entities must protect patient health information (PHI) and ensure data security.",
        "topic": "compliance"
    }
]

# ─────────────────────────────────────────────
# STEP 2: Display the knowledge base
# ─────────────────────────────────────────────

def display_knowledge_base(kb):
    """Show all documents in our knowledge base."""
    print("=" * 70)
    print("  KNOWLEDGE BASE — Insurance/RCM Domain")
    print("=" * 70)
    print(f"\n  Total documents: {len(kb)}\n")
    
    for doc in kb:
        print(f"  [Doc {doc['id']}] Topic: {doc['topic']}")
        print(f"  Text: {doc['text'][:80]}...")
        print(f"  Length: {len(doc['text'])} characters, {len(doc['text'].split())} words")
        print()
    
    print("=" * 70)


# ─────────────────────────────────────────────
# STEP 3: Query input
# ─────────────────────────────────────────────

def get_sample_queries():
    """Return sample queries to test the system."""
    return [
        "What does denial code CO-16 mean?",
        "How do I appeal a denied claim?",
        "What is prior authorization?",
        "When must claims be submitted?",
        "What is CPT code 99213 used for?",
    ]


# ─────────────────────────────────────────────
# MAIN: Run Stage 1
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Show the knowledge base
    display_knowledge_base(knowledge_base)
    
    # Show sample queries
    queries = get_sample_queries()
    print("\n  SAMPLE QUERIES (we will use these in later stages):")
    print("  " + "-" * 50)
    for i, q in enumerate(queries, 1):
        print(f"  {i}. {q}")
    
    print("\n" + "=" * 70)
    print("  STAGE 1 COMPLETE")
    print("=" * 70)
    print("""
  WHAT WE HAVE SO FAR:
    ✓ A knowledge base with 10 documents
    ✓ Each document is a short text about insurance/RCM
    ✓ Sample queries ready to test
    
  WHAT'S MISSING:
    ✗ We can't search these documents yet
    ✗ The text is just strings — the computer can't measure similarity
    ✗ We need to convert text → numbers (vectors) for search
    
  NEXT STEP (Stage 2):
    Convert each document into a vector (embedding) so we can
    mathematically compare how similar a query is to each document.
    """)
