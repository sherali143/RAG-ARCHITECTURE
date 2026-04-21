# RAG from Scratch — Learning Project

## What is RAG?

**Retrieval-Augmented Generation (RAG)** = Retrieve relevant documents + Feed them to an LLM + Generate answer.

Instead of the LLM guessing from its training data, we GIVE it the exact context it needs.

```
User Question
     │
     ▼
┌─────────────┐
│  EMBEDDING   │  ← Convert question to a vector (list of numbers)
└─────┬───────┘
      │
      ▼
┌─────────────┐
│  RETRIEVAL   │  ← Find most similar documents using cosine similarity
└─────┬───────┘
      │
      ▼
┌─────────────┐
│  PROMPT      │  ← Build a prompt: "Given this context, answer this question"
└─────┬───────┘
      │
      ▼
┌─────────────┐
│  LLM        │  ← LLM generates answer using ONLY the retrieved context
└─────────────┘
```

## Project Stages

| Stage | File | What You Learn |
|-------|------|----------------|
| 1 | `stage1_dataset.py` | How to prepare data for RAG |
| 2 | `stage2_embeddings.py` | How text becomes numbers (vectors) |
| 3 | `stage3_similarity.py` | How similarity search works |
| 4 | `stage4_retrieval.py` | How Top-K retrieval picks best docs |
| 5 | `stage5_prompt.py` | How prompts are constructed for LLM |
| 6 | `stage6_generation.py` | How LLM generates answers from context |
| 7 | `stage7_chunking.py` | Why chunking strategy matters |
| 8 | `stage8_api.py` | How to serve RAG as an API |

## How to Run

Run each stage sequentially:
```bash
python stage1_dataset.py
python stage2_embeddings.py
python stage3_similarity.py
python stage4_retrieval.py
python stage5_prompt.py
python stage6_generation.py
python stage7_chunking.py
python stage8_api.py
```

## Requirements
```bash
pip install -r requirements.txt
```
