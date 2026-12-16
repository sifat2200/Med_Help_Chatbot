"""Document loading, chunking and embedding helpers for MedHelp."""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dimensional vectors


def load_pdf(data_dir):
    """Load every PDF in data_dir as LangChain documents."""
    loader = DirectoryLoader(data_dir, glob="*.pdf", loader_cls=PyPDFLoader)
    return loader.load()


def text_split(extracted_data):
    """Split documents into small overlapping chunks for retrieval."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "],
    )
    return text_splitter.split_documents(extracted_data)


def download_hugging_face_embeddings():
    """Return the sentence-transformers embedding model used for indexing and search."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
