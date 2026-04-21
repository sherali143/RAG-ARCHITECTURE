"""
=============================================================================
STAGE 5: PROMPT CONSTRUCTION — Building the LLM's Instructions
=============================================================================

WHAT THIS STAGE DOES:
    - Takes retrieved documents from Stage 4
    - Constructs a structured prompt for the LLM
    - Shows EXACTLY what the LLM will see
    - Demonstrates different prompt strategies

WHY THIS STAGE IS NEEDED:
    The LLM doesn't magically know what to do. We need to:
    1. Tell it to ONLY use the provided context
    2. Format the context clearly
    3. Include the user's question
    4. Give instructions on how to answer

    The prompt is the BRIDGE between retrieval and generation.
    A bad prompt = bad answers, even with perfect retrieval.

PROMPT ENGINEERING FOR RAG:
    Key rules:
    1. Always instruct: "Answer ONLY from the provided context"
    2. Tell it what to do if context doesn't contain the answer
    3. Include source references so the user can verify
    4. Keep the prompt structured and consistent

=============================================================================
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from stage1_dataset import knowledge_base
from stage4_retrieval import SimpleRetriever


# ─────────────────────────────────────────────
# PROMPT TEMPLATES
# ─────────────────────────────────────────────
# Different prompt styles produce different quality answers.
# We'll show multiple approaches so you can compare.

# ── Template 1: Basic (minimal instructions) ──
PROMPT_BASIC = """Answer the following question based on the context provided.

Context:
{context}

Question: {question}

Answer:"""


# ── Template 2: Strict RAG (production quality) ──
PROMPT_STRICT = """You are a helpful assistant that answers questions about insurance and medical billing.

IMPORTANT RULES:
1. Answer ONLY based on the context provided below
2. If the context does not contain enough information to answer, say "I don't have enough information to answer this question based on the available context."
3. Be concise and specific
4. Reference which document(s) you used

CONTEXT (retrieved documents):
{context}

USER QUESTION: {question}

ANSWER:"""


# ── Template 3: Detailed with source tracking ──
PROMPT_SOURCED = """You are an insurance and medical billing expert assistant.

Your task: Answer the user's question using ONLY the information from the retrieved documents below.

RETRIEVED DOCUMENTS:
{context}

INSTRUCTIONS:
- Use ONLY the information from the documents above
- If the answer is not in the documents, clearly state that
- Include [Doc X] references to cite your sources
- Be specific and accurate

USER QUESTION: {question}

ANSWER (with source citations):"""


# ─────────────────────────────────────────────
# PROMPT BUILDER
# ─────────────────────────────────────────────

def format_context(retrieved_docs, style="numbered"):
    """
    Format retrieved documents into a context string.
    
    Different formatting styles:
    - "numbered": [Doc 1] text...
    - "plain": Just concatenate texts
    - "detailed": Include scores and metadata
    """
    if style == "numbered":
        parts = []
        for r in retrieved_docs:
            parts.append(f"[Doc {r['doc_id']}] {r['text']}")
        return "\n\n".join(parts)
    
    elif style == "plain":
        return "\n\n".join(r["text"] for r in retrieved_docs)
    
    elif style == "detailed":
        parts = []
        for r in retrieved_docs:
            parts.append(
                f"[Doc {r['doc_id']}] (Topic: {r['topic']}, Relevance: {r['similarity']:.2f})\n"
                f"{r['text']}"
            )
        return "\n\n".join(parts)
    
    return ""


def build_prompt(query, retrieved_docs, template=PROMPT_STRICT, context_style="numbered"):
    """
    Build the final prompt that will be sent to the LLM.
    
    This is the EXACT string the LLM receives. Nothing more, nothing less.
    """
    context = format_context(retrieved_docs, style=context_style)
    prompt = template.format(context=context, question=query)
    return prompt


def display_prompt(prompt, label=""):
    """Display the prompt with clear boundaries so you see exactly what the LLM gets."""
    print(f"\n  {'═' * 66}")
    if label:
        print(f"  {label}")
        print(f"  {'═' * 66}")
    print(f"  ┌{'─' * 64}┐")
    for line in prompt.split('\n'):
        # Truncate very long lines for display
        if len(line) > 62:
            print(f"  │ {line[:61]}… │")
        else:
            print(f"  │ {line:<63}│")
    print(f"  └{'─' * 64}┘")
    
    # Token estimate (rough: ~4 chars per token for English)
    est_tokens = len(prompt) // 4
    print(f"  Estimated tokens: ~{est_tokens} (prompt length: {len(prompt)} chars)")


def compare_prompt_templates(query, retrieved_docs):
    """Show how different templates produce different prompts."""
    templates = [
        ("BASIC (minimal)", PROMPT_BASIC),
        ("STRICT RAG (recommended)", PROMPT_STRICT),
        ("SOURCED (with citations)", PROMPT_SOURCED),
    ]
    
    for label, template in templates:
        prompt = build_prompt(query, retrieved_docs, template=template)
        display_prompt(prompt, label=f"Template: {label}")
    
    print(f"""
  COMPARISON:
    BASIC   → Simple but LLM might hallucinate (no instruction to stay in context)
    STRICT  → Constrains the LLM to only use provided context
    SOURCED → Same constraints + asks for source citations [Doc X]
    
    The STRICT or SOURCED templates are recommended for production RAG.
    """)


def show_prompt_anatomy():
    """Explain each part of the prompt."""
    print("""
  ╔══════════════════════════════════════════════════════════════╗
  ║              ANATOMY OF A RAG PROMPT                        ║
  ╠══════════════════════════════════════════════════════════════╣
  ║                                                              ║
  ║  ┌──────────────────────────────────────────────────┐       ║
  ║  │  SYSTEM INSTRUCTION                               │       ║
  ║  │  "You are a helpful assistant..."                 │       ║
  ║  │  Defines the AI's role and behavior               │       ║
  ║  └──────────────────────────────────────────────────┘       ║
  ║                         │                                    ║
  ║                         ▼                                    ║
  ║  ┌──────────────────────────────────────────────────┐       ║
  ║  │  RULES / CONSTRAINTS                              │       ║
  ║  │  "Answer ONLY from context"                       │       ║
  ║  │  "If not found, say so"                           │       ║
  ║  │  Prevents hallucination                           │       ║
  ║  └──────────────────────────────────────────────────┘       ║
  ║                         │                                    ║
  ║                         ▼                                    ║
  ║  ┌──────────────────────────────────────────────────┐       ║
  ║  │  RETRIEVED CONTEXT                                │       ║
  ║  │  [Doc 1] "Denial code CO-16 means..."            │       ║
  ║  │  [Doc 2] "Claims must be submitted..."           │       ║
  ║  │  The actual knowledge from retrieval              │       ║
  ║  └──────────────────────────────────────────────────┘       ║
  ║                         │                                    ║
  ║                         ▼                                    ║
  ║  ┌──────────────────────────────────────────────────┐       ║
  ║  │  USER QUESTION                                    │       ║
  ║  │  "What does CO-16 mean?"                          │       ║
  ║  │  The actual user query                            │       ║
  ║  └──────────────────────────────────────────────────┘       ║
  ║                         │                                    ║
  ║                         ▼                                    ║
  ║  ┌──────────────────────────────────────────────────┐       ║
  ║  │  ANSWER TRIGGER                                   │       ║
  ║  │  "ANSWER:"                                        │       ║
  ║  │  Signals the LLM to start generating              │       ║
  ║  └──────────────────────────────────────────────────┘       ║
  ║                                                              ║
  ╚══════════════════════════════════════════════════════════════╝
    """)


# ─────────────────────────────────────────────
# MAIN: Run Stage 5
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  STAGE 5: Prompt Construction — What the LLM Actually Sees")
    print("=" * 70)
    
    # Show prompt anatomy first
    show_prompt_anatomy()
    
    # Initialize retriever and index documents
    retriever = SimpleRetriever()
    retriever.index_documents(knowledge_base)
    
    # ── Test with multiple queries ──
    test_queries = [
        "What does denial code CO-16 mean?",
        "How do I appeal a denied claim?",
        "What is quantum computing?",  # NOT in knowledge base!
    ]
    
    for query in test_queries:
        print(f"\n{'═' * 70}")
        print(f"  QUERY: \"{query}\"")
        print(f"{'═' * 70}")
        
        # Retrieve
        results, _, all_sims = retriever.retrieve(query, top_k=3)
        
        print(f"\n  Retrieved {len(results)} documents:")
        for r in results:
            print(f"    Doc {r['doc_id']} (score={r['similarity']:.4f}): {r['text'][:60]}...")
        
        # Build prompt (using strict template)
        prompt = build_prompt(query, results, template=PROMPT_STRICT)
        display_prompt(prompt, label="FINAL PROMPT SENT TO LLM")
    
    # ── Compare different templates ──
    print(f"\n{'═' * 70}")
    print(f"  EXPERIMENT: Comparing Prompt Templates")
    print(f"{'═' * 70}")
    
    query = "What does denial code CO-16 mean?"
    results, _, _ = retriever.retrieve(query, top_k=3)
    compare_prompt_templates(query, results)
    
    # ── Show different context formatting ──
    print(f"\n{'═' * 70}")
    print(f"  EXPERIMENT: Context Formatting Styles")
    print(f"{'═' * 70}")
    
    for style in ["numbered", "plain", "detailed"]:
        context = format_context(results, style=style)
        print(f"\n  Style: '{style}'")
        print(f"  {'─' * 50}")
        print(f"  {context[:200]}...")
    
    print("\n" + "=" * 70)
    print("  STAGE 5 COMPLETE")
    print("=" * 70)
    print("""
  WHAT WE BUILT:
    ✓ Multiple prompt templates for different use cases
    ✓ Context formatting (numbered, plain, detailed)
    ✓ Full transparency — you see EXACTLY what the LLM receives
    
  KEY INSIGHTS:
    • The prompt is the INTERFACE between retrieval and generation
    • "Answer ONLY from context" is the most important instruction
    • Without this constraint, the LLM will hallucinate
    • Source citations [Doc X] help users verify answers
    • Different templates produce different answer quality
    
  WHAT CAN GO WRONG:
    ⚠ No "stay in context" instruction → LLM makes stuff up
    ⚠ Too much context → LLM gets confused (lost in the middle)
    ⚠ No "say you don't know" instruction → LLM always answers
    ⚠ Poor formatting → LLM can't distinguish context from question
    
  NEXT STEP (Stage 6):
    Actually send the prompt to an LLM and get a response!
    We'll use OpenAI's API (or a local model) to generate answers.
    """)
