"""Index customer reviews into Postgres (pgvector) with sentiment tags. Run once."""
import os, csv, time
from dotenv import load_dotenv
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()
DB_URL = os.environ["DATABASE_URL"]
API_KEY = os.environ["GEMINI_API_KEY"]
COLLECTION = "reviews"

nltk.download("vader_lexicon", quiet=True)
sia = SentimentIntensityAnalyzer()
def sentiment(text):
    s = sia.polarity_scores(text)["compound"]
    return "positive" if s >= 0.05 else "negative" if s <= -0.05 else "neutral"

docs = []
with open("reviews.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        docs.append(Document(
            page_content=row["review"],
            metadata={"id": int(row["id"]), "product": row["product"], "sentiment": sentiment(row["review"])},
        ))
print(f"Loaded {len(docs)} reviews. Sentiment tagged.")

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=API_KEY)
store = PGVector(
    embeddings=embeddings,
    collection_name=COLLECTION,
    connection=DB_URL,
    use_jsonb=True,
    pre_delete_collection=True,
)

def add_with_retry(batch):
    while True:
        try:
            store.add_documents(batch)
            return
        except Exception as e:
            if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                print("  rate limit hit — waiting 60s, then retrying...")
                time.sleep(60)
            else:
                raise

BATCH = 10
for i in range(0, len(docs), BATCH):
    add_with_retry(docs[i:i+BATCH])
    print(f"  embedded {min(i+BATCH, len(docs))}/{len(docs)}")
    time.sleep(7)   # keeps us under ~100 embeddings/minute

print("✅ Done — reviews are now searchable in Postgres.")