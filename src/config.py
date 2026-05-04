from pathlib import Path

OLLAMA_HOST       = "http://localhost:11434"
LLM_MODEL         = "llama3.2:3b"
EMBEDDING_MODEL   = "nomic-embed-text"
CHUNK_SIZE        = 700
CHUNK_OVERLAP     = 100
TOP_K             = 5
HISTORY_TURNS     = 3
DISTANCE_THRESHOLD = 0.7

DATA_DIR    = Path("data")
RAW_DIR     = DATA_DIR / "raw"
CHROMA_DIR  = DATA_DIR / "chroma"
SQLITE_PATH = DATA_DIR / "app.db"
COLLECTION_NAME = "wiki_rag"

SYSTEM_PROMPT = (
    "You are a careful assistant that answers ONLY using the supplied context.\n"
    "Rules:\n"
    "1. If the answer is not present in the context, reply exactly: "
    "\"I don't know based on the available data.\"\n"
    "2. Keep answers concise (2-5 sentences) unless asked for detail.\n"
    "3. Do not invent facts, dates, or names.\n"
    "4. When citing, refer to entities by their canonical names.\n"
)
