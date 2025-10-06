import os
import bs4
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.vectorstores import InMemoryVectorStore

# Load API keys
load_dotenv()

# --------------------------
# Load small text or web page
# --------------------------
def load_and_split_from_text(file_path: str):
    with open(file_path, "r") as f:
        text = f.read()
    doc = Document(page_content=text)
    splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    return splitter.split_documents([doc])

# --------------------------
# Embeddings + vectorstore
# --------------------------
def create_vectorstore(docs):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")  # cost-saving
    store = InMemoryVectorStore(embeddings)
    store.add_documents(docs)
    return store

# --------------------------
# Simple RAG query
# --------------------------
def ask_rag(question: str, store, llm):
    results = store.similarity_search(question, k=3)
    context = "\n\n".join(doc.page_content for doc in results)

    prompt = f"""
Answer the question using only the context below.
If answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}

Answer:
"""
    response = llm.invoke(prompt)
    return response.content

# --------------------------
# Terminal chatbot
# --------------------------
if __name__ == "__main__":
    # Load docs (you can switch to web URL if you want)
    docs = load_and_split_from_text("sample_doc.txt")
    print(f"Loaded {len(docs)} chunks.")

    # Initialize vector store + LLM
    store = create_vectorstore(docs)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)  # cost-effective

    print("\n=== Simple RAG Chatbot ===")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ")
        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        answer = ask_rag(question, store, llm)
        print("Bot:", answer, "\n")
