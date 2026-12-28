import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_chroma import Chroma
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

def load_documents(docs_path="docs"):
    print(f"Loading documents form{docs_path}")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The Directory does not exists in {docs_path}")

    loader = DirectoryLoader(
        path= docs_path,
        glob= ".txt",
        loader_cls= TextLoader
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}. Please add your company documents.")

    for i, doc in enumerate(documents[:2]):
        print(f"\nDocuments {i+1}")
        print(f"Source: {doc.metadata['source']}")
        print(f"Content length: {len(doc.page_content)}")
        print(f"Content preview: {doc.page_content[:100]}")

    return documents

def split_documents(documents, chunk_size = 100, chunk_overlap = 0):
    print("Splitting documents into chunk...")

    text_splitter = CharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        seperator ='\n'
    )

    chunks =  text_splitter.split_documents(documents)

    if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n Chunks: {i+1}")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)}")
            print(f"Content")
            print(chunk.page_content)

        return chunks


def create_vector_store(chunks, persist_directory="db/chroma_db"):
    print(f"Create embeddings and store in Vector ChromaDB")

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or not api_key.strip():
        return ValueError(
            "GOOGLE_API_KEY is missing or empty. Check your .env file"
        )

    embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001",api_key=api_key.strip())

    print("Creating Vector store")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space":"cosine"}
    )

    print("Finished creating Vector store---")
    return vectorstore

def main():
    #1. load files
    documents = load_documents(docs_path="docs")

    #2. Chunk the files
    chunks = split_documents(documents)

    #3. Embedding and storing in vector DB
    vectorstore = create_vector_store(chunks)

if __name__ == "__main__":
    main()