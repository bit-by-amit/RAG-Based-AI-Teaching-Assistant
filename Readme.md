# RAG-Based AI Teaching Assistant

A Python-based **Retrieval-Augmented Generation (RAG)** application that enables users to search through video lectures using natural-language questions. It combines speech recognition, semantic search, vector embeddings and Large Language Models (LLMs) to retrieve relevant lecture content and generate context-aware answers with video references and timestamps.

## Overview

Searching through lengthy educational videos to find a specific topic can be time-consuming. This project addresses that problem by transforming video lectures into a searchable knowledge base.

Users can ask questions about the course, and the application retrieves relevant transcript segments using semantic similarity before passing the retrieved context to an LLM for answer generation.

The assistant provides information such as:
- Relevant video title and number.
- Matching lecture content.
- Approximate starting and ending timestamps.
- Contextual answers generated from retrieved transcript segments.

## Key Features

- **Automated Video Processing:** Converts video files into MP3 audio using FFmpeg.
- **Speech-to-Text Transcription:** Uses OpenAI Whisper large-v2 to extract lecture transcripts with timestamps.
- **Vector Embeddings:** Generates text embeddings using the BGE-M3 model through Ollama.
- **Semantic Search:** Uses cosine similarity to identify relevant transcript segments based on user queries.
- **Context-Aware Generation:** Uses Llama 3.2 through Ollama to generate answers using retrieved lecture content.
- **Video References:** Preserves video titles, numbers and timestamps to help users locate relevant sections.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| FFmpeg | Video-to-audio conversion |
| OpenAI Whisper large-v2 | Speech recognition and transcription |
| BGE-M3 | Text embedding generation |
| Ollama | Local model execution and API |
| Llama 3.2 | Contextual answer generation |
| NumPy | Numerical and vector operations |
| Pandas | Transcript and embedding management |
| Scikit-learn | Cosine similarity |
| Joblib | Saving and loading embeddings |
| JSON | Structured transcript storage |

## System Architecture

The application follows a five-stage RAG pipeline:

**1. Video-to-Audio Conversion**

Video lectures are converted into MP3 files using FFmpeg. The generated audio files are stored in the `audios` directory.

**2. Audio-to-Text Transcription**

Whisper large-v2 processes the audio files and generates structured JSON transcripts. Each transcript segment contains:
- Video number
- Video title
- Start timestamp
- End timestamp
- Transcribed text

**3. Embedding Generation**

The transcript segments are processed using the BGE-M3 embedding model through Ollama. Each segment is converted into a numerical vector representation. The embeddings and associated metadata are stored in a Pandas DataFrame and serialized using Joblib.

**4. Semantic Retrieval**

When a user submits a question, the same embedding model converts the query into a vector. Scikit-learn's cosine similarity compares the query embedding against the stored transcript embeddings and retrieves the five most relevant segments.

**5. Contextual Answer Generation**

The retrieved transcript segments, video metadata and original question are combined into a prompt. Llama 3.2 processes the prompt through Ollama and generates a natural-language response containing relevant lecture references and timestamps.

## Project Structure

```text
RAG-AI-Teaching-Assistant/
│
├── videos/                 # Input video lectures
├── audios/                 # Converted MP3 files
├── jsons/                  # Generated transcript JSON files
│
├── video_to_mp3.py         # Video-to-audio conversion
├── mp3_to_json.py          # Audio transcription using Whisper
├── preprocess_json.py      # Embedding generation and storage
├── process_incoming.py     # Query retrieval and LLM inference
│
├── embeddings.joblib       # Precomputed transcript embeddings
├── prompt.txt              # Generated prompt for the latest query
├── response.txt            # Generated answer for the latest query
│
└── README.md
```

## Getting Started

### Prerequisites

Before running the application, ensure that you have installed:

- Python and pip
- FFmpeg
- Ollama
- Sufficient system memory and storage for the Whisper large-v2 model

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### Step 2: Install Python Dependencies

```bash
pip install openai-whisper pandas numpy scikit-learn requests joblib
```

Note: PyTorch is required by Whisper and is normally installed as a dependency. Follow the official Whisper installation instructions if additional system-specific setup is required.

### Step 3: Install and Configure Ollama

Install Ollama and download the required models:

```bash
ollama pull bge-m3
ollama pull llama3.2
```

Ensure the Ollama service is running and accessible at:

```text
http://localhost:11434
```

The application uses Ollama's local API for both embedding generation and LLM inference.

### Step 4: Prepare Your Videos

Create the following directories in the project root if they do not already exist:

```text
videos/
audios/
jsons/
```

Place your video lecture files inside the `videos` directory.

**Important:** The current `video_to_mp3.py` script expects a specific filename pattern containing a video number after `#` and the separator ` ｜ `. Keep filenames consistent with the script's parsing logic.

### Step 5: Convert Videos to MP3

Run:

```bash
python video_to_mp3.py
```

This script processes the video files and generates their corresponding MP3 audio files inside the `audios` directory.

### Step 6: Generate Transcripts

Run:

```bash
python mp3_to_json.py
```

Whisper processes each audio file and generates structured JSON transcripts in the `jsons` directory.

**Transcription configuration:** The current script specifies Hindi as the input language and uses Whisper's translation task, which translates speech into English. Adjust the `language` and `task` parameters in `mp3_to_json.py` according to your lecture language and transcription requirements.

### Step 7: Generate Vector Embeddings

Run:

```bash
python preprocess_json.py
```

This script:

1. Reads all JSON transcript files.
2. Extracts individual transcript segments.
3. Generates embeddings using BGE-M3 through Ollama.
4. Combines transcript metadata and embeddings into a Pandas DataFrame.
5. Saves the resulting DataFrame as `embeddings.joblib`.

### Step 8: Ask Questions Using the AI Assistant

Run:

```bash
python process_incoming.py
```

Enter your question when prompted:

```text
Ask a Question: Where are HTML entities explained in the course?
```

The application retrieves the five most relevant transcript segments and passes them to Llama 3.2 to generate a contextual answer.

The generated prompt and response are also saved in:

- `prompt.txt`
- `response.txt`

## Example Use Cases

Users can ask questions such as:

- Where are HTML entities explained in the course?
- Which video covers CSS selectors?
- Where does the instructor explain the HTML forms?
- At what timestamp is the CSS box model discussed?

The assistant searches the available lecture transcripts and provides relevant video references and timestamps.

## How RAG Works in This Project

Retrieval-Augmented Generation combines information retrieval with LLM-based text generation.

Instead of relying entirely on the LLM's pre-trained knowledge, the application retrieves relevant information from its own transcript knowledge base and provides that information as context.

The workflow can be summarized as:

```text
User Question
     |
     v
Query Embedding (BGE-M3)
     |
     v
Cosine Similarity Search
     |
     v
Top 5 Relevant Transcript Segments
     |
     v
Prompt Construction
     |
     v
Llama 3.2 (Ollama)
     |
     v
Context-Aware Answer
```

## Current Implementation and Limitations

- Uses in-memory similarity comparison against stored embeddings.
- Retrieves a fixed number of five transcript segments per query.
- Uses local Ollama models for embeddings and text generation.
- Provides a command-line interface rather than a web-based interface.
- Answer quality depends on transcript accuracy and the relevance of retrieved segments.
- Does not currently implement a vector database, retrieval reranking or automated answer evaluation.

## Future Enhancements

- Integrate FAISS or ChromaDB for scalable vector search.
- Develop a web-based interface using React or Streamlit.
- Implement similarity thresholds and relevance filtering.
- Add conversation history for contextual follow-up questions.
- Introduce retrieval evaluation and answer-quality metrics.
- Improve error handling and configuration management.

## Learning Outcomes

This project explores practical concepts in:

- Retrieval-Augmented Generation (RAG)
- Generative AI and Large Language Models
- Natural Language Processing (NLP)
- Speech Recognition
- Text Embeddings and Semantic Search
- Vector Similarity and Information Retrieval
- Python-based Data Processing
- Local LLM Deployment using Ollama

---

**Built with Python, Whisper, BGE-M3, Ollama and Llama 3.2.**