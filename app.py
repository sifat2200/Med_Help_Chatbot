import os

from dotenv import load_dotenv
from flask import Flask, render_template, request
from langchain.chains import RetrievalQA
from langchain_community.llms import CTransformers
from langchain_community.vectorstores import Pinecone as LangchainPinecone

from src.helper import download_hugging_face_embeddings
from src.prompt import prompt

load_dotenv()

app = Flask(__name__)

INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "medhelp")
NAMESPACE = os.environ.get("PINECONE_NAMESPACE", "medhelp-namespace")
MODEL_PATH = os.environ.get("LLAMA_MODEL_PATH", "model/llama-2-7b-chat.ggmlv3.q4_0.bin")

if not os.environ.get("PINECONE_API_KEY"):
    raise RuntimeError("PINECONE_API_KEY is not set. Copy .env.example to .env and add your key.")

# Embedding model (must match the one used in store_index.py)
embeddings = download_hugging_face_embeddings()

# Connect to the existing Pinecone index (the client reads PINECONE_API_KEY from the environment)
docsearch = LangchainPinecone.from_existing_index(
    index_name=INDEX_NAME,
    embedding=embeddings,
    namespace=NAMESPACE,
)

# Local quantized Llama 2 model
llm = CTransformers(
    model=MODEL_PATH,
    model_type="llama",
    config={"max_new_tokens": 512, "temperature": 0.3},
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=docsearch.as_retriever(search_kwargs={"k": 2}),
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True,
)


@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["POST"])
def chat():
    user_msg = request.form.get("msg", "").strip()
    if not user_msg:
        return "Please type a question."

    result = qa.invoke({"query": user_msg})

    if app.debug:
        print("\nUser:", user_msg)
        for i, doc in enumerate(result["source_documents"], 1):
            print(f"\nRetrieved chunk {i}:\n{doc.page_content}\n{'-' * 60}")
        print("\nBot:", result["result"])

    return result["result"]


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "8080")), debug=debug)
