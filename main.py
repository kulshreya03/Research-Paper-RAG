import fitz  # PyMuPDF
from PIL import Image
import io
import easyocr
import numpy as np
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
import os
from qdrant_client.models import PointStruct, VectorParams, HnswConfigDiff, Distance

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

from dotenv import load_dotenv
load_dotenv()


reader = easyocr.Reader(['en'])

model = SentenceTransformer("all-MiniLM-L6-v2")
VECTOR_SIZE = 384

client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
collection_name = "research_paper_attention"

pdf_path = "research_paper.pdf"
doc = fitz.open(pdf_path)

all_text = []
all_ocr_text = []

#Collection
collections = client.get_collections().collections
names = [c.name for c in collections]

if collection_name not in names:
    client.create_collection(
        collection_name=collection_name,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE
            ),
            hnsw_config=HnswConfigDiff(
                m=8,              # acc
                ef_construct=100,   
            )
        )

def extract_documents(pdf_path):
    documents = []

    for page_num in range(len(doc)):
        page = doc[page_num]

        # Normal 
        text = page.get_text()
        if text.strip():
            all_text.append(f"\n--- Page {page_num+1} TEXT ---\n{text}")
            documents.append({
                "page": page_num + 1,
                "type": "pdf",
                "content": text.strip()
            })

        #image
        images = page.get_images(full=True)

        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]

            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image_np = np.array(image)

            # ocr
            result = reader.readtext(image_np)

            if result:
                ocr_text = " ".join([text for (_, text, _) in result])
                all_ocr_text.append(
                    f"\n--- Page {page_num+1} IMAGE {img_index+1} OCR ---\n{ocr_text}"
                )
                documents.append({
                    "page": page_num + 1,
                    "type": "ocr",
                    "content": ocr_text.strip()
                })
    return documents

def process_documents(documents):
    merged_pages = defaultdict(str)

    for doc in documents:
        page = doc["page"] #page no.

        if doc["type"] == "pdf":
            merged_pages[page] += "\n" + doc["content"]

        elif doc["type"] == "ocr":
            merged_pages[page] += "\n[Image Text]: " + doc["content"]

    def clean_text(text):
        return " ".join(text.split())  # remove extra space/newlines

    def chunk_text(text, chunk_size=500, overlap=200):
        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += chunk_size - overlap

        return chunks

    final_chunks = []

    for page, text in merged_pages.items():
        cleaned = clean_text(text)
        chunks = chunk_text(cleaned)

        for chunk in chunks:
            final_chunks.append({
                "page": page,
                "text": chunk
            })
    
    return final_chunks

#chuncks->embed
def embed_chunks(final_chunks):
    texts = [chunk["text"] for chunk in final_chunks]
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
    return embeddings

    
def insert_data(final_chunks,embeddings):


    #Print
    """
        print("\n================ NORMAL TEXT ================\n")
        print("\n".join(all_text))

        print("\n================ OCR TEXT (FROM IMAGES) ================\n")
        print("\n".join(all_ocr_text))

        for i, chunk in enumerate(final_chunks[:5]):
            print(f"\n--- Chunk {i+1} (Page {chunk['page']}) ---\n{chunk['text']}")

    """
    
    points = []

    for i, (chunk, vector) in enumerate(zip(final_chunks, embeddings)):
        points.append(
            PointStruct(
                id=i,
                vector=vector.tolist(),
                payload={
                    "text": chunk["text"],
                    "page": chunk["page"]
                }
            )
        )
    print(points[0])

    try:
        client.upsert(collection_name=collection_name, points=points)
    except Exception as e:
        print("UPSERT ERROR:", e)
    print(len(points))

def search(query):
    
    query_vector = model.encode(query).tolist()
    result = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=3
    )
    #print(result)

    context = []
    for i, point in enumerate(result.points):
        print(f"--- Result {i+1} (Score: {point.score}) ---")
        print(f"Page: {point.payload['page']}")
        print(point.payload["text"])
        print("\n")
        context.append(f"Page: {point.payload['page']} , Text: {point.payload["text"]}")

    context_text = "\n\n".join(context)


    llm = ChatGoogleGenerativeAI(
        model = "gemini-2.5-flash-lite",
        max_output_tokens = 200
    )

    prompt = f"""
    You are an expert AI assistant specialized in understanding research papers.

    Given the following context extracted from a paper, answer the question.

    Rules:
    - Use ONLY the context provided
    - Do not hallucinate or add external knowledge
    - If multiple pieces of context are relevant, combine them
    - If the answer is missing, say: "Answer not found in the document"
    - Prefer technical accuracy over simplicity

    Context:
    {context_text}

    Question:
    {query}

    Answer:
    """


    response = llm.invoke(prompt)
    print(response.content)


while True:
    print("\n1. Insert all Data")
    print("2. Search by Query")
    print("3. Exit")

    choice = input("Enter choice: ")

    if choice == "1":
        documents = extract_documents(pdf_path)
        chunks = process_documents(documents)
        embeddings = embed_chunks(chunks)
        insert_data(chunks, embeddings)

    elif choice == "2":
        while True:
            query = input("\nEnter query (or 'exit'): ")
            if query.lower() == "exit":
                break
            search(query)

    elif choice == "3":
        break    