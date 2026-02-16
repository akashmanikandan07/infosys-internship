import os
os.environ["USER_AGENT"] = "MyRAGApp/1.0"

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    WebBaseLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# -------------------- 1️⃣ LOAD DOCUMENTS --------------------

pdf_loader = DirectoryLoader(
    path="./books",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader
)

text_loader = DirectoryLoader(
    path="./books",
    glob="**/*.txt",
    loader_cls=TextLoader
)

csv_loader = DirectoryLoader(
    path="./books",
    glob="**/*.csv",
    loader_cls=CSVLoader
)

web_loader = WebBaseLoader("https://www.python.org")

pdf_docs = pdf_loader.load()
text_docs = text_loader.load()
csv_docs = csv_loader.load()
web_docs = web_loader.load()

all_docs = pdf_docs + text_docs + csv_docs + web_docs

print(f"Total documents loaded: {len(all_docs)}")


# -------------------- 2️⃣ SPLIT --------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

split_docs = text_splitter.split_documents(all_docs)

print(f"Total chunks created: {len(split_docs)}")


# -------------------- 3️⃣ EMBEDDINGS --------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# -------------------- 4️⃣ VECTOR STORE --------------------

vector_store = Chroma.from_documents(
    documents=split_docs,
    embedding=embedding_model,
    persist_directory="./chroma_db",
    collection_name="fresh_session"
)

vector_store.persist()

print("✅ Vector store created successfully!")
