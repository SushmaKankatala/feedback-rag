"""Feedback RAG API — retrieves relevant reviews from pgvector and answers with Gemini."""
import os, json
from collections import Counter
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
DB_URL = os.environ["DATABASE_URL"]
API_KEY = os.environ["GEMINI_API_KEY"]
COLLECTION = "reviews"

app = Flask(__name__)
CORS(app)  # lets the React app (different port) call this API

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=API_KEY)
store = PGVector(embeddings=embeddings, collection_name=COLLECTION, connection=DB_URL, use_jsonb=True)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=API_KEY, temperature=0.2)

PROMPT = ChatPromptTemplate.from_template(
    """You are a customer-feedback analyst. Answer the question using ONLY the customer reviews below.
If the reviews don't contain the answer, say so honestly. Be concise and specific.

Customer reviews:
{context}

Question: {question}

Answer:"""
)

@app.route("/api/ask", methods=["POST"])
def ask():
    question = (request.json or {}).get("question", "").strip()
    if not question:
        return jsonify({"error": "Empty question"}), 400
    try:
        # RETRIEVE: top reviews most similar to the question
        results = store.similarity_search(question, k=6)
        context = "\n".join(
            f"[{i+1}] ({d.metadata.get('sentiment')}, {d.metadata.get('product')}) {d.page_content}"
            for i, d in enumerate(results)
        )
        # GENERATE: grounded answer
        answer = llm.invoke(PROMPT.format(question=question, context=context)).content
        sources = [
            {"n": i+1, "product": d.metadata.get("product"),
             "sentiment": d.metadata.get("sentiment"), "text": d.page_content}
            for i, d in enumerate(results)
        ]
        return jsonify({"answer": answer, "sources": sources})
    except Exception as e:
        return jsonify({"error": str(e)}), 200

@app.route("/api/overview", methods=["GET"])
def overview():
    """Sentiment + product breakdown for the dashboard charts."""
    try:
        # pull all docs via a broad search; fine for this dataset size
        docs = store.similarity_search("review", k=1000)
        sentiments = Counter(d.metadata.get("sentiment", "neutral") for d in docs)
        products = Counter(d.metadata.get("product", "Unknown") for d in docs)
        return jsonify({
            "total": len(docs),
            "sentiment": dict(sentiments),
            "top_products": dict(products.most_common(8)),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 200

if __name__ == "__main__":
    app.run(debug=True, port=5001)