import os
from dotenv import load_dotenv
load_dotenv()
print("QDRANT_URL:", os.getenv("QDRANT_URL"))
print("QDRANT_API_KEY:", os.getenv("QDRANT_API_KEY"))
print(os.getenv("GOOGLE_API_KEY"))