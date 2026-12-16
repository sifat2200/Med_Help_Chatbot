"""Build the Pinecone vector index from the PDFs in data/."""

import os

from dotenv import load_dotenv
from langchain_community.vectorstores import Pinecone as LangchainPinecone
from pinecone import Pinecone, ServerlessSpec

from src.helper import download_hugging_face_embeddings, load_pdf, text_split

load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY is not set. Copy .env.example to .env and add your key.")

INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "medhelp")
NAMESPACE = os.environ.get("PINECONE_NAMESPACE", "medhelp-namespace")
CLOUD = os.environ.get("PINECONE_CLOUD", "aws")
REGION = os.environ.get("PINECONE_REGION", "us-east-1")

# 1. Load and chunk the documents
extracted_data = load_pdf("data/")
if not extracted_data:
    raise SystemExit("No PDF files found in data/. Add your source documents first.")
text_chunks = text_split(extracted_data)
print(f"Loaded {len(extracted_data)} pages, created {len(text_chunks)} chunks.")

embeddings = download_hugging_face_embeddings()

# 2. Create the index if it does not exist yet
pc = Pinecone(api_key=PINECONE_API_KEY)
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,  # all-MiniLM-L6-v2 produces 384-dimensional vectors
        metric="cosine",
        spec=ServerlessSpec(cloud=CLOUD, region=REGION),
    )

# 3. Embed the chunks and upload them
LangchainPinecone.from_texts(
    [t.page_content for t in text_chunks],
    embeddings,
    index_name=INDEX_NAME,
    namespace=NAMESPACE,
)
print(f"Index '{INDEX_NAME}' (namespace '{NAMESPACE}') is ready.")
