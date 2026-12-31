import os #Checks folders 
from langchain_community.document_loaders import TextLoader, DirectoryLoader #opens .txt files and converst them to langchain document objects
from langchain_text_splitters import CharacterTextSplitter #chops bug documents into smaller chunks
from langchain_chroma import Chroma #your local vector database tht saves the texts into numbers on disk so u cn search them later
from dotenv import load_dotenv  #reads your hidden .env files and put its variable(GOOGLE_API_KEY) into ypur computers temporary memory for run
from langchain_google_genai import GoogleGenerativeAIEmbeddings #call gemini's embedding model to turn txt into lists of numbers(vectors)

load_dotenv()

    #1. Load the file
    #2. Chunk the file
    #3. Embedding and storing in vector DB

def load_documents(docs_path="docs"):
    print(f"Loading documents from {docs_path}...")

    #Check if the docs directory exists or not
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exists. ")

    #Load all the .txt files from docs directory
    loader = DirectoryLoader(
        path = docs_path,           # provide docs path                                  
        glob ="*.txt",              # telling to look only look fr txt files
        loader_cls = TextLoader  ,   # to laod the textfiles  eg. pdfloader, websiteloader
        loader_kwargs={"encoding": "utf-8"},
    )

    documents = loader.load()  #invoke the load method  now the documents has list of all 5 txt companies

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt file in {docs_path}. Please add your company documents.")

    for i, doc in enumerate(documents[:2]):
        print(f"\nDocuments {i+1}: ")
        print(f" Source: {doc.metadata['source']}")
        print(f" Content length: {len(doc.page_content)} characters")
        print(f" Content preview: {doc.page_content[:100]}...")
        print(f" metadata: {doc.metadata}")

    return documents

# CHUNKING METHOD

def split_documents(documents, chunk_size = 800, chunk_overlap=0):
    print("Splitting documents into chunk...")

    text_splitter = CharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        separator="\n",
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n--- Chunk {i+1}")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content")
            print(chunk.page_content)
            print("-" * 50)

        if len(chunks)>5:
            print(f"\n... and{len(chunks) - 5} more chunks")

    return chunks

def create_vector_store(chunks, persist_directory="db/chroma_db"):  # location of where we want the vector database to be created locally  persistent directory

    #Create  and persist CHromaDB vector store
    print("Creating embeddings and storing in ChromaDB")

    # message if .env fails to load the key
    api_key = os.getenv("GOOGLE_API_KEY")  #Grabing key safely
    if not api_key or not api_key.strip():
        raise ValueError(
            "GOOGLE_API_KEY is missing or empty. Check that D:\\Projects\\RAG-learning\\.env "
            "exists and contains OPENAI_API_KEY=..."
        )

    #initialize the embedding model
    embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001",
    api_key=api_key.strip())

    #Create ChromaDB vector store
    print("--Creating vector store--")
    vectorstore = Chroma.from_documents(
        documents=chunks, # langchain documents in form of chunks
        embedding=embedding_model, #specifying the embedding model to use
        persist_directory=persist_directory, # here to store the vector database
        collection_metadata={"hnsw:space":"cosine"} #algorithm cosine similarity
    )
    print("---Finished creating vector store ---")

    print(f"Vector store created and saved top (persist_directory)")
    return vectorstore



def main():
    print("Main ")

    #1. Loading the files
    documents = load_documents(docs_path="docs")

    #2. Chunking the files
    chunks = split_documents(documents)

    #3. Embedding and storing in Vector DB
    vectorstore = create_vector_store(chunks)

if __name__ == "__main__":
    main()