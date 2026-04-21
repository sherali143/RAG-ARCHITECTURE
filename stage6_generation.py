"""
=============================================================================
STAGE 6: LLM RESPONSE GENERATION — The Complete RAG Pipeline
=============================================================================

WHAT THIS STAGE DOES:
    - Sends the constructed prompt to an LLM
    - Gets a generated answer based on retrieved context
    - Shows the FULL pipeline: Query → Embed → Retrieve → Prompt → Answer
    - Supports OpenAI API or a local fallback (for testing without API key)

WHY THIS STAGE IS NEEDED:
    This is the final piece — GENERATION. The LLM reads the prompt
    (which contains the retrieved context + question) and produces
    a natural language answer.

    Without the LLM, we'd just be showing raw document chunks to the user.
    The LLM synthesizes, summarizes, and answers in natural language.

SETUP:
    Option A (OpenAI API):
        Set environment variable: OPENAI_API_KEY=sk-...
        pip install openai
    
    Option B (No API key — local simulation):
        The code includes a simple rule-based fallback
        that demonstrates the concept without needing an API key.

=============================================================================
"""

import os
import numpy as np
from stage1_dataset import knowledge_base
from stage4_retrieval import SimpleRetriever
from stage5_prompt import build_prompt, PROMPT_STRICT, PROMPT_SOURCED, display_prompt


# ─────────────────────────────────────────────
# LLM BACKENDS
# ─────────────────────────────────────────────

def generate_openai(prompt, model="gpt-3.5-turbo", temperature=0.1):
    """
    Generate a response using OpenAI's API.
    
    Parameters:
        prompt: The full RAG prompt
        model: Which model to use (gpt-3.5-turbo is cheapest)
        temperature: 0.0 = deterministic, 1.0 = creative
                     For RAG, use LOW temperature (0.0-0.2)
                     because we want factual answers.
    """
    try:
        from openai import OpenAI
        client = OpenAI()  # Uses OPENAI_API_KEY env variable
        
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=500
        )
        
        answer = response.choices[0].message.content
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
        
        return answer, usage
    
    except ImportError:
        print("  ⚠ openai package not installed. Run: pip install openai")
        return None, None
    except Exception as e:
        print(f"  ⚠ OpenAI API error: {e}")
        return None, None


def generate_local_fallback(prompt, retrieved_docs):
    """
    Simple rule-based fallback when no LLM API is available.
    
    This does NOT use AI — it just returns the most relevant 
    retrieved text. This demonstrates what the pipeline produces 
    even without an LLM.
    
    In production, you would ALWAYS use a real LLM here.
    """
    if not retrieved_docs:
        return "I don't have enough information to answer this question.", {}
    
    # Simply return the top document's text as the "answer"
    top_doc = retrieved_docs[0]
    
    answer = (
        f"Based on the available documents:\n\n"
        f"{top_doc['text']}\n\n"
        f"[Source: Doc {top_doc['doc_id']}, "
        f"Relevance: {top_doc['similarity']:.2f}]"
    )
    
    usage = {"method": "local_fallback", "tokens": 0}
    return answer, usage


# ─────────────────────────────────────────────
# THE COMPLETE RAG PIPELINE
# ─────────────────────────────────────────────

class RAGPipeline:
    """
    The complete RAG system — all stages combined into one class.
    
    Pipeline:
        1. User asks a question
        2. Embed the question
        3. Retrieve Top-K relevant documents
        4. Build a prompt with context + question
        5. Send prompt to LLM
        6. Return the answer
    """
    
    def __init__(self, documents, model_name='all-MiniLM-L6-v2', top_k=3):
        """Initialize the RAG pipeline."""
        self.top_k = top_k
        self.retriever = SimpleRetriever(model_name)
        self.retriever.index_documents(documents)
        self.use_openai = bool(os.environ.get("OPENAI_API_KEY"))
        
        if self.use_openai:
            print("  ✓ OpenAI API key found — will use GPT for generation")
        else:
            print("  ⚠ No OPENAI_API_KEY found — using local fallback")
            print("    Set OPENAI_API_KEY environment variable for real LLM generation")
    
    def ask(self, question, verbose=True):
        """
        Ask a question and get an answer through the full RAG pipeline.
        
        When verbose=True, shows every internal step for learning.
        """
        if verbose:
            print(f"\n{'═' * 70}")
            print(f"  RAG PIPELINE — Full Trace")
            print(f"{'═' * 70}")
        
        # ── STEP 1: Receive question ──
        if verbose:
            print(f"\n  STEP 1: Question received")
            print(f"    \"{question}\"")
        
        # ── STEP 2: Retrieve relevant documents ──
        results, query_emb, all_sims = self.retriever.retrieve(
            question, top_k=self.top_k
        )
        
        if verbose:
            print(f"\n  STEP 2: Retrieval (Top-{self.top_k})")
            print(f"    Query embedding shape: {query_emb.shape}")
            print(f"    All similarity scores:")
            for i, sim in enumerate(all_sims):
                marker = " ◄" if any(r['doc_id'] == i+1 for r in results) else ""
                print(f"      Doc {i+1}: {sim:.4f}{marker}")
            print(f"    Selected {len(results)} documents")
        
        # ── STEP 3: Build prompt ──
        prompt = build_prompt(
            question, results, 
            template=PROMPT_SOURCED,
            context_style="numbered"
        )
        
        if verbose:
            print(f"\n  STEP 3: Prompt Construction")
            print(f"    Template: SOURCED (with citations)")
            print(f"    Prompt length: {len(prompt)} chars (~{len(prompt)//4} tokens)")
            display_prompt(prompt, label="EXACT PROMPT SENT TO LLM")
        
        # ── STEP 4: Generate answer ──
        if verbose:
            print(f"\n  STEP 4: Generation")
        
        if self.use_openai:
            if verbose:
                print(f"    Using: OpenAI GPT-3.5-turbo")
            answer, usage = generate_openai(prompt)
            if answer is None:
                answer, usage = generate_local_fallback(prompt, results)
        else:
            if verbose:
                print(f"    Using: Local fallback (no API key)")
            answer, usage = generate_local_fallback(prompt, results)
        
        if verbose:
            print(f"    Token usage: {usage}")
        
        # ── STEP 5: Return result ──
        result = {
            "question": question,
            "answer": answer,
            "retrieved_docs": results,
            "prompt": prompt,
            "usage": usage,
        }
        
        if verbose:
            print(f"\n  {'═' * 66}")
            print(f"  FINAL ANSWER:")
            print(f"  {'─' * 66}")
            print(f"  {answer}")
            print(f"  {'═' * 66}")
        
        return result


# ─────────────────────────────────────────────
# MAIN: Run Stage 6
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  STAGE 6: Complete RAG Pipeline — Query to Answer")
    print("=" * 70)
    
    # Initialize the full pipeline
    rag = RAGPipeline(knowledge_base, top_k=3)
    
    # ── Test with multiple queries ──
    test_queries = [
        "What does denial code CO-16 mean?",
        "How do I appeal a denied claim?",
        "What is prior authorization required for?",
        "What is modifier 25 used for?",
        "What is quantum computing?",  # NOT in knowledge base!
    ]
    
    all_results = []
    for query in test_queries:
        result = rag.ask(query, verbose=True)
        all_results.append(result)
    
    # ── Summary ──
    print("\n" + "=" * 70)
    print("  SUMMARY OF ALL QUERIES")
    print("=" * 70)
    
    for r in all_results:
        print(f"\n  Q: {r['question']}")
        top_score = max(d['similarity'] for d in r['retrieved_docs']) if r['retrieved_docs'] else 0
        print(f"  Top retrieval score: {top_score:.4f}")
        print(f"  A: {r['answer'][:100]}...")
    
    print("\n" + "=" * 70)
    print("  STAGE 6 COMPLETE — THE RAG PIPELINE IS WORKING!")
    print("=" * 70)
    print("""
  WHAT WE BUILT:
    ✓ A complete RAG pipeline: Question → Embed → Retrieve → Prompt → Answer
    ✓ Full transparency at every step
    ✓ Works with OpenAI API or local fallback
    
  THE FULL FLOW:
    1. User asks: "What does CO-16 mean?"
    2. Embed: Convert question to 384-dim vector
    3. Retrieve: Find top-3 most similar documents 
    4. Prompt: Build structured prompt with context + question
    5. Generate: LLM reads prompt, generates answer from context
    6. Return: User gets an accurate, sourced answer
    
  KEY INSIGHTS:
    • The retriever does the heavy lifting — it determines answer quality
    • The prompt constrains the LLM to stay factual
    • Without RAG, the LLM would guess (and often be wrong)
    • With RAG, the LLM answers from YOUR specific data
    
  WHAT CAN GO WRONG:
    ⚠ Retriever returns wrong docs → wrong answer
    ⚠ No "stay in context" prompt → LLM halluccinates  
    ⚠ Query not in KB → should say "I don't know" (if prompted correctly)
    ⚠ High temperature → creative but inaccurate answers
    
  NEXT STEP (Stage 7):
    Improve document CHUNKING — how we split long documents
    affects retrieval quality dramatically.
    """)
