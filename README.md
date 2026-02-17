# Real Estate Masters Dubai - AI Chatbot

A RAG-powered chatbot for [Real Estate Masters Dubai](https://remdubai.com) that answers property inquiries using data scraped from the company website.

## Tech Stack

- **Frontend:** Streamlit
- **LLM:** OpenAI GPT-4o-mini
- **Embeddings:** OpenAI text-embedding-3-small
- **Vector Store:** FAISS
- **Framework:** LangChain
- **Scraping:** BeautifulSoup4

## Setup

```bash
# Clone the repo
git clone https://github.com/FeminaGafoor/RealEstate_Chatbot.git
cd RealEstate_Chatbot

# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Add your OpenAI API key
echo "OPENAI_API_KEY=your-key-here" > .env

# Run the app
streamlit run rem_chatbot_app.py
```

The app will open at `http://localhost:8501`.

## Docker Deployment

```bash
docker compose up --build
```

This starts the app behind an Nginx reverse proxy on port 80 with rate limiting and health checks.

## Features

- Retrieval-Augmented Generation for accurate, grounded answers
- Streaming responses with source citations
- Conversational memory across messages
- Cached vector store and LLM clients for performance
- Session-level rate limiting
- Docker + Nginx production deployment config

## Author

**Femina Azeez** - AI Engineer | Full Stack Developer
