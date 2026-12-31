# RAG-learning

A hands-on Retrieval-Augmented Generation (RAG) learning project built with **Python**, **LangChain**, **ChromaDB**, and **Google Gemini** (`gemini-embedding-001` + `gemini-3.5-flash-lite`).

It progresses from basic document ingestion and one-shot retrieval to a history-aware, multi-query CLI chatbot capable of resolving follow-up pronouns, handling cross-company questions, and catching false premises.

---

## Project Structure

```text
RAG-learning/
├── docs/                          # Source .txt documents (Google, Microsoft, Nvidia, SpaceX)
├── ingestion_pipeline.py          # Load, chunk, embed, and store documents in ChromaDB
├── retrieval_pipeline.py          # One-shot MMR retrieval + Gemini answer generation
├── history_aware_generation.py    # Multi-turn RAG chat with query decomposition & verification
├── requirements.txt               # Python dependencies
├── .gitignore                     # Excludes .env, myenv/, and db/
├── .env                           # Local secret key (not committed)
└── db/chroma_db/                  # Local persistent ChromaDB store (generated on ingestion)
```

---

## Pipeline Overview

```text
OFFLINE (ingestion_pipeline.py)
  docs/*.txt -> TextLoader (UTF-8) -> CharacterTextSplitter
             -> gemini-embedding-001 -> ChromaDB (cosine distance)

ONLINE (history_aware_generation.py)
  User Question
    -> Step 1: Pronoun-only rewrite using chat history (preserves claims & names)
    -> Step 2: Claim-preserving query decomposition
               ├── Multi-entity query  -> MMR per sub-query (k=2, fetch_k=min(15, N), lambda_mult=0.5)
               └── Single-topic query  -> Wide MMR (k=8, fetch_k=min(20, N), lambda_mult=0.4)
    -> Deduplicate retrieved chunks
    -> Step 3: Grounded prompt (passes both rewritten query and original user claims)
    -> Step 4: Gemini 3.5 Flash-Lite (thinking_level="medium")
    -> Step 5: Print answer & append turn to chat_history
```

---

## Key Scripts

### 1. `ingestion_pipeline.py`
Loads `.txt` files from `docs/` using `DirectoryLoader` and `TextLoader` with UTF-8 encoding (preventing Windows `cp1252` character corruption such as garbled em-dashes), splits text into chunks with `CharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=0`, `separator="\n"`), embeds them with `gemini-embedding-001`, and persists them to `db/chroma_db` using cosine similarity.

### 2. `retrieval_pipeline.py`
Single-query RAG test script. Opens the persisted `db/chroma_db` store, runs **Maximal Marginal Relevance (MMR)** retrieval (`search_type="mmr"`, `k=8`, `fetch_k=20`, `lambda_mult=0.3`) to balance relevance and document diversity across multiple companies, and uses `gemini-3.5-flash-lite` to produce a single grounded summary paragraph.

### 3. `history_aware_generation.py`
Interactive multi-turn RAG chatbot built around `db/chroma_db` (resolved via `BASE_DIR`, with startup checks for missing or empty databases):

- **Model settings:** Uses `GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", task_type="RETRIEVAL_QUERY")` for search and `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", thinking_level="medium")` for generation.
- **Why `thinking_level="medium"`:** Gemini 3.5 Flash-Lite defaults to `"minimal"` thinking (tuned for fast literal extraction) and ignores custom `temperature`, `top_p`, and `top_k` values. Setting `thinking_level="medium"` improves reasoning across paraphrased equivalents (e.g., *"permanent corporate campus"* ≈ *"headquarters"*) and multi-claim verification.
- **Pronoun-only rewriting:** When `chat_history` is non-empty, follow-up references like *"it"* or *"that company"* are resolved into standalone questions without stripping or softening claims, numbers, or entity names.
- **Claim-preserving query decomposition:** Multi-entity questions (e.g., asking for founders across all four companies) are split into focused sub-queries so similarly phrased founding chunks don't suppress each other under MMR. Single cross-entity queries (e.g., shared city lookups like Redmond) fall back to wide MMR (`k=8`, `fetch_k=20`, `lambda_mult=0.4`).
- **False-premise verification:** The final prompt receives both the rewritten search query and the original user question, instructing the model to explicitly correct contradicted claims, report partial facts that are present, and attribute any missing details to the right entity.
- **Plain-text extraction:** Uses `result.text.strip()` rather than raw `result.content` (which contains structured content blocks and thought-signature metadata on Gemini 3+ models).
- **Error handling:** Wraps queries in `try/except` and skips blank inputs.

---

## Setup & Installation

### Prerequisites
- Python 3.10+ (tested on Windows)
- A Google AI Studio API key (`GOOGLE_API_KEY`)

### 1. Clone and create a virtual environment
```cmd
git clone [https://github.com/shubhmsarkr/RAG-learning.git](https://github.com/shubhmsarkr/RAG-learning.git)
cd RAG-learning
python -m venv myenv
myenv\Scripts\activate
```

On macOS/Linux:
```bash
source myenv/bin/activate
```

### 2. Install dependencies
```cmd
pip install -r requirements.txt
```
*(Ensure `langchain-google-genai>=4.5.4` is installed for `gemini-3.5-flash-lite` `thinking_level` support.)*

### 3. Configure `.env`
Create a `.env` file in the project root (already ignored by `.gitignore`):
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

---

## Usage

### Step 1: Build the vector database
```cmd
python ingestion_pipeline.py
```
> **Note:** If you re-run ingestion after editing files in `docs/`, delete `db/chroma_db` first (`rmdir /s /q db\chroma_db` on Windows) so ChromaDB doesn't append duplicate chunks. Never mix chunks from different embedding models in the same `db/chroma_db`.

### Step 2: Run the one-shot retrieval + generation script
```cmd
python retrieval_pipeline.py
```

### Step 3: Start the interactive chat loop
```cmd
python history_aware_generation.py
```

#### Interactive CLI Commands
| Command | Action |
| :--- | :--- |
| Any question | Rewrites follow-ups (if history exists), decomposes sub-queries, retrieves unique chunks via MMR, and prints a grounded answer. |
| `reset` | Clears `chat_history` so you can run a fresh standalone test without restarting the script. |
| `quit` | Exits the chat loop. |

---

## Why These Retrieval & Prompt Choices?

| Technique | Problem It Solved |
| :--- | :--- |
| **UTF-8 loading** | Fixed garbled Windows `cp1252` characters (e.g., `â€”` instead of `—`). |
| **MMR (`fetch_k`, `k`, `lambda_mult`)** | Stopped one company's chunks from crowding out other companies on multi-topic queries. |
| **Query decomposition** | Prevented MMR from penalizing similarly worded chunks across companies (e.g., `"All Founders"` queries). |
| **Pronoun-only rewriting + original question** | Stopped Step 1 from deleting false premises before retrieval and verification. |
| **`thinking_level="medium"`** | Prevented overly literal refusals on paraphrased terms (e.g., *"permanent corporate campus"*). |

---

## Roadmap / Next Steps

- [ ] Switch `ingestion_pipeline.py` to `RecursiveCharacterTextSplitter` with 10–20% overlap and section headers (preventing stranded headings)
- [ ] Add `task_type="RETRIEVAL_DOCUMENT"` and automatic clean rebuild / deterministic IDs in `ingestion_pipeline.py`
- [ ] Add automated evaluation (`eval.py`) covering Redmond overlap, All Founders, false premises, terminated deals (Nvidia–Arm), and unanswerable queries
- [ ] Add Hybrid Search (BM25 + dense vectors fused with RRF) and cross-encoder reranking