from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

persistent_directory = "db/chroma_db"

# Load embeddings and vector store
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

db = Chroma(
    persist_directory = persistent_directory,
    embedding_function = embedding_model,
    collection_metadata = {"hnsw:space": "cosine"}
)

query = "Who founded Microsoft, on what date and in which city was it founded, and who is Jensen Huang? Who is Elon Musk and do you know what is BackRub? if yes please explain BackRub "

retriever = db.as_retriever(search_type="mmr", search_kwargs={"k":8  , "fetch_k": 20, "lambda_mult": 0.3}) #the retriever is going to retrieve the top 3 chunks with the highest similarity scores the users query embedding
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

#Combine the query and the relevant document contents:
combined_input = f"""Based on the following documents, answer this question in a single, concise paragraph (no bullet points): {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

Only use the information provided above. If part of the question is missing from the documents, briefly mention that at the end of the sentence.
"""

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite" )
messages = [
    SystemMessage(content="You are a helpful assistant that writes concise, natural paragraph summaries strictly from the provided documents."),
    HumanMessage(content=combined_input),
]

result = model.invoke(messages)

# Invoke the model with the combine dinput
print("\n--- Generated Response ---")

#Display the full result and content only
print("\n--- Generated Response ---")

#print full result

print("Content only:")
print(result.content[0]["text"] if isinstance(result.content, list) else result.content)