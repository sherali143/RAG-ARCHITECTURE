"""
=============================================================================
STAGE 8: FASTAPI SERVICE — Serving RAG as an API
=============================================================================

WHAT THIS STAGE DOES:
    - Wraps the complete RAG pipeline into a web API
    - Exposes endpoints for querying, indexing, and inspecting
    - Adds a streaming response option
    - Includes a simple HTML demo page

WHY THIS STAGE IS NEEDED:
    A RAG system needs to be accessible to users or other applications.
    An API allows:
    1. Web frontends to send questions and get answers
    2. Other services to integrate with RAG
    3. Multiple users to query simultaneously
    4. Easy testing via browser or curl

HOW TO RUN:
    python stage8_api.py
    Then open: http://localhost:8000/docs (interactive API docs)
    Or:        http://localhost:8000/     (demo page)

=============================================================================
"""

import os
import time
import numpy as np
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from stage1_dataset import knowledge_base
from stage4_retrieval import SimpleRetriever
from stage5_prompt import build_prompt, PROMPT_SOURCED


# ─────────────────────────────────────────────
# GLOBAL STATE
# ─────────────────────────────────────────────

retriever = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize retriever on startup."""
    global retriever
    print("  Initializing RAG pipeline...")
    retriever = SimpleRetriever()
    retriever.index_documents(knowledge_base)
    print("  RAG pipeline ready!")
    yield
    print("  Shutting down RAG pipeline.")


# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────

app = FastAPI(
    title="RAG Learning API",
    description="A transparent RAG system for learning — see every step!",
    version="1.0.0",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────
# REQUEST/RESPONSE MODELS
# ─────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: int = 3
    min_score: float = 0.0


class RetrievedDoc(BaseModel):
    rank: int
    doc_id: int
    topic: str
    text: str
    similarity: float


class RAGResponse(BaseModel):
    question: str
    answer: str
    retrieved_docs: list[RetrievedDoc]
    prompt_sent_to_llm: str
    debug: dict


# ─────────────────────────────────────────────
# API ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def demo_page():
    """Simple HTML demo page to interact with the RAG system."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>RAG Learning Demo</title>
        <style>
            body { font-family: 'Segoe UI', sans-serif; max-width: 900px; margin: 40px auto; padding: 20px; background: #f5f5f5; }
            h1 { color: #2c3e50; }
            .container { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 20px 0; }
            input[type="text"] { width: 70%; padding: 12px; font-size: 16px; border: 2px solid #ddd; border-radius: 8px; }
            button { padding: 12px 24px; font-size: 16px; background: #3498db; color: white; border: none; border-radius: 8px; cursor: pointer; }
            button:hover { background: #2980b9; }
            .answer { background: #e8f6e8; padding: 16px; border-radius: 8px; margin: 12px 0; border-left: 4px solid #27ae60; }
            .doc { background: #fff3e0; padding: 12px; border-radius: 8px; margin: 8px 0; border-left: 4px solid #f39c12; }
            .prompt { background: #f0f0f0; padding: 12px; border-radius: 8px; font-family: monospace; font-size: 13px; white-space: pre-wrap; max-height: 300px; overflow-y: auto; }
            .debug { background: #e8eaf6; padding: 12px; border-radius: 8px; font-family: monospace; font-size: 13px; }
            .section-title { color: #555; font-weight: bold; margin-top: 16px; }
            .score-bar { background: #e0e0e0; height: 8px; border-radius: 4px; margin-top: 4px; }
            .score-fill { background: #27ae60; height: 8px; border-radius: 4px; }
        </style>
    </head>
    <body>
        <h1>🔍 RAG Learning Demo</h1>
        <p>Ask a question about insurance/medical billing. See every step of the RAG pipeline!</p>
        
        <div class="container">
            <input type="text" id="question" placeholder="e.g., What does denial code CO-16 mean?" />
            <button onclick="askQuestion()">Ask</button>
            <select id="topk" style="padding: 10px; font-size: 14px; margin-left: 8px;">
                <option value="1">Top 1</option>
                <option value="3" selected>Top 3</option>
                <option value="5">Top 5</option>
            </select>
        </div>
        
        <div id="results"></div>
        
        <script>
        async function askQuestion() {
            const q = document.getElementById('question').value;
            const k = document.getElementById('topk').value;
            if (!q) return;
            
            document.getElementById('results').innerHTML = '<p>Searching...</p>';
            
            const resp = await fetch('/ask', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({question: q, top_k: parseInt(k)})
            });
            const data = await resp.json();
            
            let html = '';
            
            // Answer
            html += '<div class="container">';
            html += '<div class="section-title">💡 ANSWER</div>';
            html += '<div class="answer">' + data.answer + '</div>';
            html += '</div>';
            
            // Retrieved Documents
            html += '<div class="container">';
            html += '<div class="section-title">📄 RETRIEVED DOCUMENTS (what the LLM was given)</div>';
            data.retrieved_docs.forEach(doc => {
                const pct = Math.round(doc.similarity * 100);
                html += '<div class="doc">';
                html += '<strong>[Doc ' + doc.doc_id + ']</strong> Topic: ' + doc.topic + ' | Similarity: ' + doc.similarity.toFixed(4);
                html += '<div class="score-bar"><div class="score-fill" style="width:' + pct + '%"></div></div>';
                html += '<p>' + doc.text + '</p>';
                html += '</div>';
            });
            html += '</div>';
            
            // Prompt
            html += '<div class="container">';
            html += '<div class="section-title">📝 EXACT PROMPT SENT TO LLM</div>';
            html += '<div class="prompt">' + data.prompt_sent_to_llm.replace(/</g, '&lt;') + '</div>';
            html += '</div>';
            
            // Debug
            html += '<div class="container">';
            html += '<div class="section-title">🔧 DEBUG INFO</div>';
            html += '<div class="debug">' + JSON.stringify(data.debug, null, 2) + '</div>';
            html += '</div>';
            
            document.getElementById('results').innerHTML = html;
        }
        
        // Allow Enter key
        document.getElementById('question').addEventListener('keypress', function(e) {
            if (e.key === 'Enter') askQuestion();
        });
        </script>
    </body>
    </html>
    """


@app.post("/ask", response_model=RAGResponse)
async def ask_question(req: QueryRequest):
    """
    The main RAG endpoint.
    
    Shows the complete pipeline:
    1. Receives question
    2. Retrieves relevant documents
    3. Builds prompt  
    4. Generates answer (local fallback or OpenAI)
    5. Returns everything transparently
    """
    start_time = time.time()
    
    # Retrieve
    results, query_emb, all_sims = retriever.retrieve(
        req.question, top_k=req.top_k, min_score=req.min_score
    )
    
    retrieval_time = time.time() - start_time
    
    # Build prompt
    prompt = build_prompt(req.question, results, template=PROMPT_SOURCED)
    
    # Generate answer (local fallback)
    if results:
        answer_parts = []
        for r in results:
            answer_parts.append(f"[Doc {r['doc_id']}]: {r['text']}")
        answer = "Based on the retrieved documents:\n\n" + "\n\n".join(answer_parts)
    else:
        answer = "No relevant documents found for your question."
    
    # If OpenAI available, use it
    if os.environ.get("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            client = OpenAI()
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500,
            )
            answer = response.choices[0].message.content
        except Exception as e:
            answer += f"\n\n(OpenAI error: {e})"
    
    total_time = time.time() - start_time
    
    return RAGResponse(
        question=req.question,
        answer=answer,
        retrieved_docs=[RetrievedDoc(**r) for r in results],
        prompt_sent_to_llm=prompt,
        debug={
            "total_time_ms": round(total_time * 1000, 2),
            "retrieval_time_ms": round(retrieval_time * 1000, 2),
            "query_embedding_dim": len(query_emb),
            "all_similarity_scores": {
                f"doc_{i+1}": round(float(s), 4) 
                for i, s in enumerate(all_sims)
            },
            "num_docs_in_kb": len(retriever.documents),
            "top_k": req.top_k,
            "min_score": req.min_score,
            "openai_available": bool(os.environ.get("OPENAI_API_KEY")),
        }
    )


@app.get("/documents")
async def list_documents():
    """List all documents in the knowledge base."""
    return {
        "total": len(retriever.documents),
        "documents": [
            {
                "id": doc["id"],
                "topic": doc["topic"],
                "text": doc["text"],
                "text_length": len(doc["text"]),
            }
            for doc in retriever.documents
        ]
    }


@app.get("/health")
async def health_check():
    """Check if the system is ready."""
    return {
        "status": "healthy",
        "documents_indexed": len(retriever.documents) if retriever else 0,
        "embedding_dim": retriever.embeddings.shape[1] if retriever and retriever.embeddings is not None else 0,
        "openai_available": bool(os.environ.get("OPENAI_API_KEY")),
    }


# ─────────────────────────────────────────────
# STREAMING ENDPOINT (bonus)
# ─────────────────────────────────────────────

@app.get("/ask/stream")
async def ask_stream(
    question: str = Query(..., description="Your question"),
    top_k: int = Query(3, description="Number of docs to retrieve")
):
    """
    Streaming version — words appear one by one.
    This simulates how ChatGPT-style streaming works.
    """
    import asyncio
    
    # Retrieve
    results, _, _ = retriever.retrieve(question, top_k=top_k)
    
    # Build answer
    if results:
        answer = f"Based on retrieved documents:\n\n"
        for r in results:
            answer += f"[Doc {r['doc_id']}] (score: {r['similarity']:.2f}): {r['text']}\n\n"
    else:
        answer = "No relevant documents found."
    
    async def generate():
        # Stream word by word
        words = answer.split(' ')
        for word in words:
            yield word + ' '
            await asyncio.sleep(0.05)  # Simulate streaming delay
    
    return StreamingResponse(generate(), media_type="text/plain")


# ─────────────────────────────────────────────
# RUN SERVER
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 70)
    print("  STAGE 8: RAG API Server")
    print("=" * 70)
    print("""
  Starting the RAG API server...
  
  Available endpoints:
    GET  /          → Demo web page (open in browser)
    POST /ask       → Main RAG endpoint (returns full pipeline trace)
    GET  /ask/stream → Streaming response
    GET  /documents → List all indexed documents
    GET  /health    → System health check
    GET  /docs      → Interactive API documentation (Swagger)
    
  Try it:
    1. Open http://localhost:8000 in your browser
    2. Or use curl:
       curl -X POST http://localhost:8000/ask \\
         -H "Content-Type: application/json" \\
         -d '{"question": "What does CO-16 mean?", "top_k": 3}'
    """)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
