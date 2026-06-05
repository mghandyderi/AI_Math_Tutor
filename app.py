# =========================
# 1. Imports (NEW LangChain)
# =========================

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

import torch

# =========================
# 2. Load Document
# =========================

loader = TextLoader("math_book.txt", encoding="utf-8")
documents = loader.load()

# =========================
# 3. Split Text (FIXED)
# =========================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)

# =========================
# 4. Embeddings Model
# =========================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# 5. Vector DB (FAISS)
# =========================

db = FAISS.from_documents(docs, embeddings)

retriever = db.as_retriever()

# =========================
# 6. Load FLAN-T5 (Correct Model)
# =========================

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# =========================
# 7. RAG Function
# =========================

def ask(question):

    # Step 1: Retrieve relevant docs
    results = retriever.invoke(question)

    # Step 2: Build context
    context = "\n".join([r.page_content for r in results])

    # Step 3: Prompt
    prompt = f"""
You are a smart math teacher for grade 5 students.

Use the context to answer.

Context:
{context}

Question:
{question}

Answer in a simple way:
"""

    # Step 4: Generate
    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_new_tokens=150
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return answer

# =========================
# 8. Test
# =========================

while True:

    q = input("Ask: ")

    if q.lower() == "exit":
        break

    print("\nAnswer:\n", ask(q))
    print("-" * 50)