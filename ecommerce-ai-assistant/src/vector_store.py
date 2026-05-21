import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from src.product_data import get_product_documents

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db")


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="shibing624/text2vec-base-chinese",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_store(persist_directory=PERSIST_DIR):
    documents = get_product_documents()
    embeddings = get_embeddings()
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name="ecommerce_products",
    )
    return vector_store


def load_vector_store(persist_directory=PERSIST_DIR):
    embeddings = get_embeddings()
    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name="ecommerce_products",
    )
    return vector_store


def get_or_create_vector_store(persist_directory=PERSIST_DIR):
    if os.path.exists(persist_directory) and os.listdir(persist_directory):
        return load_vector_store(persist_directory)
    return create_vector_store(persist_directory)
