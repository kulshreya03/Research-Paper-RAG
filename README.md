# Research Paper RAG (Retrieval-Augmented Generation)

A sophisticated system for intelligent querying of research papers using vector embeddings, semantic search, and AI-powered question answering with Retrieval-Augmented Generation (RAG).

## 📋 Project Overview

This project enables users to:
- Extract text and images from research papers (PDFs)
- Perform OCR on embedded images for complete content coverage
- Create semantic embeddings of paper content
- Store embeddings in a vector database for fast retrieval
- Query papers using natural language
- Generate accurate answers backed by paper content using Google's Gemini AI

## ✨ Features

- **PDF Text Extraction**: Automatically extracts all text from PDF documents
- **Image OCR Processing**: Uses EasyOCR to extract text from embedded images in PDFs
- **Smart Text Chunking**: Splits documents into overlapping chunks for better context preservation
- **Semantic Embeddings**: Generates embeddings using Sentence Transformers (all-MiniLM-L6-v2)
- **Vector Database**: Leverages Qdrant for efficient similarity search and retrieval
- **AI-Powered Answers**: Integrates Google Gemini AI for context-aware question answering
- **RAG Pipeline**: Combines retrieval and generation for accurate, document-grounded responses
- **Interactive CLI**: User-friendly command-line interface for easy interaction

## 🔄 Workflow

### Step 1: Document Extraction
- Reads PDF file using PyMuPDF (fitz)
- Extracts regular text from each page
- Identifies and processes images embedded in the PDF
- Performs OCR on images to extract text using EasyOCR

### Step 2: Text Processing
- Merges text and OCR content by page
- Cleans extracted text (removes extra whitespace and newlines)
- Chunks text with configurable size (default: 500 characters) and overlap (default: 200 characters)

### Step 3: Embedding & Storage
- Generates vector embeddings for each chunk using Sentence Transformers
- Creates a Qdrant collection with HNSW index for fast similarity search
- Stores embeddings with metadata (page number and text content)

### Step 4: Query & Retrieval
- Converts user query to embedding using the same model
- Performs similarity search in Qdrant vector database
- Retrieves top 3 most relevant chunks

### Step 5: Answer Generation
- Passes retrieved context and query to Google Gemini AI
- Model generates answers using only provided context
- Returns accurate, document-grounded responses

## 🛠 Tech Stack

### Core Libraries
- **PyMuPDF (fitz)**: PDF text and image extraction
- **EasyOCR**: Optical Character Recognition for image text extraction
- **Pillow**: Image processing and manipulation
- **NumPy**: Numerical computations

### AI & Embeddings
- **Sentence Transformers**: Generate semantic embeddings (all-MiniLM-L6-v2 model)
- **LangChain**: LLM orchestration and integration
- **Google GenAI**: Access to Gemini 2.5 Flash Lite model

### Vector Database
- **Qdrant**: Vector similarity search and storage with HNSW index

### Utilities
- **python-dotenv**: Environment variable management

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8 or higher
- macOS/Linux/Windows
- API Keys for:
  - Qdrant Cloud (URL and API Key)
  - Google Cloud (API Key for Gemini)

### Installation Steps

1. **Clone or navigate to the project directory**
   ```bash
   cd Reaserach_Paper_RAG
   ```

2. **Create a Python virtual environment** (recommended)
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   - Create a `.env` file in the project root:
   ```
   QDRANT_URL=your_qdrant_cloud_url
   QDRANT_API_KEY=your_qdrant_api_key
   GOOGLE_API_KEY=your_google_gemini_api_key
   ```

5. **Prepare your research paper**
   - Place your PDF file in the project directory
   - Name it `research_paper.pdf` (or update the path in `main.py`)

## 🚀 Usage

### Running the Application

```bash
python main.py
```

### Interactive Menu

The application presents an interactive menu with three options:

```
1. Insert all Data
2. Search by Query
3. Exit
```

#### Option 1: Insert all Data
- Extracts all text and images from the PDF
- Processes and chunks the content
- Generates embeddings
- Stores data in Qdrant vector database
- Run this once when you first load a new paper

#### Option 2: Search by Query
- Prompts for a natural language question
- Retrieves relevant chunks from the paper
- Generates an AI-powered answer using Gemini
- Type `exit` to return to main menu

#### Option 3: Exit
- Closes the application

### Example Query
```
Enter choice: 2
Enter query (or 'exit'): What are the key findings of this research?
```

## 📁 Project Structure

```
Reaserach_Paper_RAG/
├── main.py              # Main application with RAG pipeline
├── data.py              # Data processing utilities
├── test.py              # Testing script for environment setup
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── .env                 # Environment variables (create this)
└── research_paper.pdf   # Your research paper PDF
```

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `easyocr` | OCR for image text extraction |
| `pymupdf` | PDF text and image extraction |
| `pillow` | Image processing |
| `sentence-transformers` | Semantic embeddings |
| `qdrant_client` | Vector database client |
| `python-dotenv` | Environment variable management |
| `langchain_google_genai` | Google Gemini integration |
| `langchain_core` | LangChain core utilities |

## 🔍 How RAG Works in This Project

1. **Retrieval**: When you ask a question, the system searches the vector database for chunks most similar to your query
2. **Context Assembly**: Top relevant chunks are combined into a context string
3. **Augmentation**: The context is provided to the AI model along with your question
4. **Generation**: The AI generates an answer using only the provided context, ensuring accuracy and reducing hallucination

## 📊 Configuration

### Text Chunking Parameters (in `main.py`)
- `chunk_size`: 500 characters (size of each chunk)
- `overlap`: 200 characters (overlap between consecutive chunks for context preservation)

### Embedding Model
- Model: `all-MiniLM-L6-v2`
- Vector Size: 384 dimensions
- Batch Size: 32

### Vector Database Index
- Index Type: HNSW (Hierarchical Navigable Small World)
- Distance Metric: COSINE
- M parameter: 8 (maximum number of connections)
- ef_construct: 100 (construction parameter)

### Retrieval
- Top-K results: 3 most similar chunks
- Distance metric: Cosine similarity

### LLM Configuration
- Model: `gemini-2.5-flash-lite`
- Max Output Tokens: 200

## 🧪 Testing

Run the test script to verify your environment setup:

```bash
python test.py
```

This will check if your environment variables are properly configured.

## 🔐 API Keys & Security

- Store all API keys in the `.env` file
- Never commit `.env` file to version control
- Add `.env` to `.gitignore`:
  ```
  echo ".env" >> .gitignore
  ```

## 📝 Sample Workflow

1. Place your research paper as `research_paper.pdf`
2. Run `python main.py`
3. Choose option 1 to extract and store paper data
4. Choose option 2 to ask questions
5. Ask questions like:
   - "What is the main contribution of this paper?"
   - "What methods were used in this research?"
   - "What are the limitations discussed?"

## 🚨 Troubleshooting

### OCR Takes Too Long
- EasyOCR loads a large model on first use. Subsequent runs are faster.
- Consider processing papers with fewer images first.

### Qdrant Connection Error
- Verify your `QDRANT_URL` and `QDRANT_API_KEY` in `.env`
- Ensure you have internet connectivity
- Check Qdrant Cloud status

### Google API Error
- Verify your `GOOGLE_API_KEY` is valid and has Generative AI enabled
- Check if your quota is exceeded

### Memory Issues
- Process large papers by splitting them manually
- Reduce `batch_size` in embedding operation

## 📈 Performance Tips

- **First Run**: Extracting and embedding a 20-page paper typically takes 2-5 minutes
- **Queries**: Semantic search and answer generation typically take 5-10 seconds
- **Optimize Chunking**: Adjust chunk_size and overlap based on your paper's content density

## 🔮 Future Enhancements

- Batch processing of multiple papers
- Custom prompt templates for different query types
- Support for other document formats (DOCX, TXT)
- Query history and caching
- Multi-language support
- Fine-tuned embedding models for domain-specific papers
- Citation extraction and tracking

## 📚 References

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [LangChain Documentation](https://python.langchain.com/)
- [EasyOCR GitHub](https://github.com/JaidedAI/EasyOCR)
- [PyMuPDF Documentation](https://pymupdf.readthedocs.io/)

## 📄 License

This project is provided as-is for research and educational purposes.

## 👤 Author

Shreya Kulkarni

---

**Built with ❤️ using Python, AI, and Vector Databases**
