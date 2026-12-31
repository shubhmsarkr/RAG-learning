import os
import re
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Load environment variables (override any blank Windows env vars)
load_dotenv(override=True)

# Always point to db/chroma_db next to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
persistent_directory = os.path.join(BASE_DIR, "db", "chroma_db")

if not os.path.exists(persistent_directory):
    print(f"ERROR: Database folder not found at {persistent_directory}.")
    print("Run 'python ingestion_pipeline.py' first.")
    raise SystemExit(1)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="RETRIEVAL_QUERY",
)
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embeddings,
    collection_metadata={"hnsw:space": "cosine"},
)

chunk_count = db._collection.count()
print(f"Loaded ChromaDB with {chunk_count} chunks from {persistent_directory}")
if chunk_count == 0:
    print("ERROR: ChromaDB is empty! Run 'python ingestion_pipeline.py' first.")
    raise SystemExit(1)

# Raise thinking depth from default "minimal" so equivalents and false premises are handled cleanly
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    thinking_level="medium",
)

chat_history = []


def ask_question(user_question):
    # Step 1: Resolve pronouns/references ONLY — never strip claims, names, or premises
    if chat_history:
        rewrite_messages = [
            SystemMessage(
                content=(
                    "Given the chat history, ONLY replace ambiguous pronouns "
                    "or references (like 'it', 'they', 'that company') in the "
                    "new question so it is standalone. Do NOT remove, soften, "
                    "correct, or rewrite any claims, numbers, engine names, "
                    "cities, or premises. Return ONLY the rewritten question."
                )
            ),
            *chat_history,
            HumanMessage(content=f"New question: {user_question}"),
        ]
        search_question = model.invoke(rewrite_messages).text.strip()
        print(f"Searching for: {search_question}")
    else:
        search_question = user_question

    # Step 2: Split multi-entity / multi-claim questions while keeping specific keywords
    decomp_messages = [
        SystemMessage(
            content=(
                "Split the question into independent, self-contained search queries "
                "—one per distinct company, entity, or technical claim. Keep all "
                "specific names (like Raptor, Falcon 1, Santa Clara, methane). "
                "If the question asks about a single topic or shared property across "
                "unnamed companies (like 'which companies are in Redmond'), return "
                "just that one query. Return ONLY one query per line with no bullets, "
                "numbering, or extra text."
            )
        ),
        HumanMessage(content=search_question),
    ]
    raw_queries = model.invoke(decomp_messages).text.strip()
    sub_queries = [
        re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", line).strip()
        for line in raw_queries.splitlines()
        if line.strip()
    ]
    sub_queries = [q for q in sub_queries if q] or [search_question]

    print(f"Sub-queries: {sub_queries}")

    # Multi-sub-query: top 2 per topic (Pick #1 gets zero MMR diversity penalty)
    # Single sub-query (e.g., Redmond): widen MMR to pull multiple companies
    if len(sub_queries) > 1:
        retriever = db.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 2,
                "fetch_k": min(15, chunk_count),
                "lambda_mult": 0.5,
            },
        )
    else:
        retriever = db.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 8,
                "fetch_k": min(20, chunk_count),
                "lambda_mult": 0.4,
            },
        )

    docs = []
    seen = set()
    for sq in sub_queries:
        for doc in retriever.invoke(sq):
            key = doc.page_content.strip()
            if key not in seen:
                seen.add(key)
                docs.append(doc)

    print(f"Found {len(docs)} unique relevant documents:")
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        preview = doc.page_content[:300].replace("\n", " ")
        suffix = "..." if len(doc.page_content) > 300 else ""
        print(f"  Doc {i} ({source}): {preview}{suffix}")

    if not docs:
        print("\nAnswer: No matching documents were found in ChromaDB.")
        return

    # Step 3: Pass both search_question and original claims so false premises get debunked
    formatted_docs = "\n".join(
        f"- [{doc.metadata.get('source', 'unknown')}] {doc.page_content}"
        for doc in docs
    )
    combined_input = f"""Based on the following documents, answer this question in a single, concise paragraph (no bullet points): {search_question}

Original user question (verify every claim in it against the documents): {user_question}

Documents:
{formatted_docs}

Only use facts supported by the documents above. Recognize clear equivalents (for example, "permanent corporate campus" for headquarters). If any premise or claim in the question is false or contradicted by the documents, explicitly correct it. Still report every company or detail that IS present, and separately note any specific missing detail with the exact company or item it belongs to."""

    # Step 4: Generate and print the answer
    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant that writes concise, natural "
                "paragraph summaries strictly from the provided documents."
            )
        ),
        HumanMessage(content=combined_input),
    ]
    answer = model.invoke(messages).text.strip()
    print(f"\nAnswer:\n{answer}")

    # Step 5: Remember this conversation
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))


def start_chat():
    print("Ask me your questions! Type 'reset' to clear history or 'quit' to exit.")

    while True:
        question = input("\nYour question: ").strip()

        if not question:
            continue

        if question.lower() == "quit":
            print("Sayonaraaaa! See u later")
            break

        if question.lower() == "reset":
            chat_history.clear()
            print("Chat history cleared")