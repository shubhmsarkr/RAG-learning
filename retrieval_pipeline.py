from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma

load_dotenv()

persistent_directory = "db/chroma_db"

# Load embeddings and vector store
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

db = Chroma(
    persist_directory = persistent_directory,
    embedding_function = embedding_model,
    collection_metadata = {"hnsw:space": "cosine"}
)

query = "Who founded Microsoft, on what date and in which city was it founded, and what predecessor came before it? "

retriever = db.as_retriever(search_kwargs={"k":5}) #the retriever is going to retrieve the top 3 chunks with the highest similarity scores the users query embedding
#OR
# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k":5,
#         "score_threshold": 0.3 #Only returns chunks with cosine similarity =0.3
#     }
# )

relevant_docs = retriever.invoke(query) #invoke the retriever

print(f"User Query: {query}")
#Display results
print("___Context___")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")


#Synthetic Questions:

#1. "What was "