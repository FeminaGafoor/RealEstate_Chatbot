"""
RAG Pipeline for Real Estate Masters Dubai
Handles web scraping, document processing, embeddings, and retrieval
"""

import os
from typing import List, Tuple, Dict, Optional
from functools import lru_cache
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time

# LangChain imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores.faiss import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate

# Environment setup
from dotenv import load_dotenv
load_dotenv()


class REMWebScraper:
    """Scrape Real Estate Masters Dubai website"""
    
    def __init__(self, base_url: str = "https://remdubai.com"):
        self.base_url = base_url
        self.visited_urls = set()
        self.documents = []
        
    def scrape_page(self, url: str) -> Optional[Document]:
        """Scrape a single page and return as Document"""
        try:
            # Avoid revisiting
            if url in self.visited_urls:
                return None
            
            self.visited_urls.add(url)
            
            # Make request
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer"]):
                script.decompose()
            
            # Extract title
            title = soup.find('title')
            title_text = title.get_text().strip() if title else "No Title"
            
            # Extract main content
            # Try to find main content area
            main_content = soup.find('main') or soup.find('article') or soup.find('body')
            
            if main_content:
                text = main_content.get_text(separator='\n', strip=True)
            else:
                text = soup.get_text(separator='\n', strip=True)
            
            # Clean up text
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            text = '\n'.join(lines)
            
            # Skip if too short
            if len(text) < 100:
                return None
            
            # Create document
            doc = Document(
                page_content=text,
                metadata={
                    "source": url,
                    "title": title_text,
                    "scraped_at": time.strftime("%Y-%m-%d %H:%M:%S")
                }
            )
            
            return doc
            
        except Exception as e:
            print(f"Error scraping {url}: {str(e)}")
            return None
    
    def scrape_website(self, max_pages: int = 20) -> List[Document]:
        """Scrape multiple pages from the website"""
        
        # Key pages to scrape
        urls_to_scrape = [
            f"{self.base_url}/",
            f"{self.base_url}/about-us",
            f"{self.base_url}/our-services",
            f"{self.base_url}/developers",
            f"{self.base_url}/off-plan-properties",
            f"{self.base_url}/areas",
            f"{self.base_url}/team",
            f"{self.base_url}/contact",
        ]
        
        documents = []
        
        for url in urls_to_scrape[:max_pages]:
            print(f"Scraping: {url}")
            doc = self.scrape_page(url)
            if doc:
                documents.append(doc)
                print(f"✓ Scraped: {doc.metadata['title']}")
            time.sleep(1)  # Be polite, avoid rate limiting
        
        print(f"\nTotal pages scraped: {len(documents)}")
        return documents


class DocumentProcessor:
    """Process and chunk documents for RAG"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
    
    def process_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        
        chunks = []
        
        for doc in documents:
            # Split document
            doc_chunks = self.text_splitter.split_documents([doc])
            
            # Add chunk index to metadata
            for idx, chunk in enumerate(doc_chunks):
                chunk.metadata["chunk_id"] = idx
                chunk.metadata["total_chunks"] = len(doc_chunks)
                chunks.append(chunk)
        
        print(f"Total chunks created: {len(chunks)}")
        return chunks


class RAGPipeline:
    """Complete RAG pipeline with retrieval and generation"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=self.api_key
        )
        
        self.vector_store = None
    
    def create_vector_store(self, chunks: List[Document]) -> FAISS:
        """Create FAISS vector store from chunks"""
        
        print("Creating embeddings and vector store...")
        
        self.vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings
        )
        
        print("✓ Vector store created successfully")
        return self.vector_store
    
    def save_vector_store(self, path: str = "vectorstore"):
        """Save vector store to disk"""
        if self.vector_store:
            self.vector_store.save_local(path)
            print(f"✓ Vector store saved to {path}")
    
    def load_vector_store(self, path: str = "vectorstore") -> FAISS:
        """Load vector store from disk"""
        self.vector_store = FAISS.load_local(
            path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"✓ Vector store loaded from {path}")
        return self.vector_store
    
    def query(
        self,
        query: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.3,
        num_sources: int = 5,
        chat_history: Optional[List[Dict]] = None
    ) -> Tuple[str, List[str]]:
        """Query the RAG system and return response with sources"""
        
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Call create_vector_store() first.")
        
        # Get cached LLM instance
        llm = _get_llm(model, temperature)
        
        # Custom prompt for real estate
        prompt_template = """You are a helpful AI assistant for Real Estate Masters Dubai, a luxury real estate brokerage in Dubai.
Use the following pieces of context to answer the question at the end. 

IMPORTANT GUIDELINES:
- Provide accurate information based on the context provided
- If you're not sure or the information isn't in the context, say so honestly
- Be professional, friendly, and helpful
- Focus on property details, locations, developers, and services
- Use specific numbers, prices, and details when available
- If asked about properties, mention locations, types, and developers when relevant

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Helpful Answer:"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "chat_history", "question"]
        )
        
        # Create retrieval chain
        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": num_sources}
        )
        
        # Format chat history
        history_text = ""
        if chat_history:
            for turn in chat_history[-3:]:  # Last 3 turns for context
                history_text += f"User: {turn['user']}\nAssistant: {turn['assistant']}\n\n"
        
        # Retrieve relevant documents
        relevant_docs = retriever.invoke(query)

        # Extract context
        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        # Generate response
        response = llm.invoke(
            prompt_template.format(
                context=context,
                chat_history=history_text,
                question=query
            )
        ).content
        
        # Extract sources
        sources = []
        for doc in relevant_docs:
            source = doc.metadata.get("source", "Unknown")
            title = doc.metadata.get("title", "Untitled")
            sources.append(f"{title} - {source}")
        
        return response, sources


# --- Caching layer for production performance ---

@lru_cache(maxsize=1)
def _get_rag_pipeline() -> "RAGPipeline":
    """Return a singleton RAGPipeline so the embeddings client is reused."""
    return RAGPipeline()


@lru_cache(maxsize=8)
def _get_llm(model: str, temperature: float, streaming: bool = False) -> ChatOpenAI:
    """Cache ChatOpenAI instances by (model, temperature, streaming) to reuse HTTP connections."""
    pipeline = _get_rag_pipeline()
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        openai_api_key=pipeline.api_key,
        streaming=streaming,
    )


# Main initialization function
def initialize_knowledge_base(
    scrape_fresh: bool = False,
    vectorstore_path: str = "vectorstore"
) -> FAISS:
    """Initialize or load the knowledge base"""
    
    rag = _get_rag_pipeline()

    # Check if vectorstore exists
    if os.path.exists(vectorstore_path) and not scrape_fresh:
        print("Loading existing vector store...")
        return rag.load_vector_store(vectorstore_path)
    
    # Scrape and build new vectorstore
    print("Building new knowledge base from scratch...")
    
    # 1. Scrape website
    scraper = REMWebScraper()
    documents = scraper.scrape_website(max_pages=20)
    
    if not documents:
        raise ValueError("No documents scraped. Check website availability.")
    
    # 2. Add sample property data (since scraping might miss some content)
    sample_data = get_sample_property_data()
    documents.extend(sample_data)
    
    # 3. Process documents
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=150)
    chunks = processor.process_documents(documents)
    
    # 4. Create vector store
    vector_store = rag.create_vector_store(chunks)
    
    # 5. Save for future use
    rag.save_vector_store(vectorstore_path)
    
    return vector_store


def get_rag_response(
    query: str,
    vector_store: FAISS,
    chat_history: Optional[List[Dict]] = None,
    model: str = "gpt-4o-mini",
    temperature: float = 0.3,
    num_sources: int = 5
) -> Tuple[str, List[str]]:
    """Get response from RAG system"""

    rag = _get_rag_pipeline()
    rag.vector_store = vector_store

    return rag.query(
        query=query,
        model=model,
        temperature=temperature,
        num_sources=num_sources,
        chat_history=chat_history or []
    )


def get_rag_response_stream(
    query: str,
    vector_store: FAISS,
    chat_history: Optional[List[Dict]] = None,
    model: str = "gpt-4o-mini",
    temperature: float = 0.3,
    num_sources: int = 5
):
    """Get streaming response and sources from RAG system.
    Returns (stream_generator, sources) where stream_generator yields token strings.
    """
    rag = _get_rag_pipeline()
    rag.vector_store = vector_store

    if not rag.vector_store:
        raise ValueError("Vector store not initialized.")

    llm = _get_llm(model, temperature, streaming=True)

    prompt_template = """You are a helpful AI assistant for Real Estate Masters Dubai, a luxury real estate brokerage in Dubai.
Use the following pieces of context to answer the question at the end.

IMPORTANT GUIDELINES:
- Provide accurate information based on the context provided
- If you're not sure or the information isn't in the context, say so honestly
- Be professional, friendly, and helpful
- Focus on property details, locations, developers, and services
- Use specific numbers, prices, and details when available
- If asked about properties, mention locations, types, and developers when relevant

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Helpful Answer:"""

    retriever = rag.vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": num_sources}
    )

    history_text = ""
    if chat_history:
        for turn in chat_history[-3:]:
            history_text += f"User: {turn['user']}\nAssistant: {turn['assistant']}\n\n"

    relevant_docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    sources = []
    for doc in relevant_docs:
        source = doc.metadata.get("source", "Unknown")
        title = doc.metadata.get("title", "Untitled")
        sources.append(f"{title} - {source}")

    def token_generator():
        for chunk in llm.stream(
            prompt_template.format(
                context=context,
                chat_history=history_text,
                question=query
            )
        ):
            if chunk.content:
                yield chunk.content

    return token_generator(), sources


def get_sample_property_data() -> List[Document]:
    """Sample property data to supplement scraped content"""
    
    sample_docs = [
        Document(
            page_content="""
            Real Estate Masters Dubai - Company Overview
            
            Real Estate Masters (REM) is a leading luxury real estate brokerage in Dubai with over 150 
            multilingual property advisors speaking 20+ languages. We are the go-to luxury real estate 
            agency in Dubai, working hand-in-hand with top developers.
            
            Location: 2705, Westburry Office Tower, Business Bay Dubai
            Contact: +971 4 573 6900
            Email: info@remdubai.com
            
            We specialize in off-plan properties, secondary market sales, and investment consultancy.
            Our team provides expert guidance on Dubai's luxury real estate market.
            """,
            metadata={"source": "company_info", "title": "REM Dubai Overview"}
        ),
        Document(
            page_content="""
            Top Development Partners
            
            Real Estate Masters works with Dubai's premier developers:
            
            1. Emaar Properties - #9 ranked broker for Q3 2025
            2. Sobha Realty - #1 selling partner for second year in a row
            3. Damac Properties - Luxury developments across Dubai
            4. Nakheel - Palm Jumeirah and island developments
            5. Binghatti - Modern architectural designs
            6. Meraas - Waterfront and lifestyle communities
            
            These partnerships give us access to exclusive launches and preferential pricing.
            """,
            metadata={"source": "developers", "title": "Developer Partnerships"}
        ),
        Document(
            page_content="""
            Popular Areas in Dubai
            
            We offer properties in Dubai's most sought-after locations:
            
            - Dubai Marina: Waterfront living with stunning sea views
            - Jumeirah Islands: Luxury villas with lagoon views
            - Business Bay: Central location with business district proximity
            - Palm Jumeirah: Iconic island living
            - Downtown Dubai: Heart of the city, near Burj Khalifa
            - JBR (Jumeirah Beach Residence): Beachfront apartments
            - Arabian Ranches: Family-friendly villa communities
            - Dubai Hills Estate: Golf course communities
            - Meydan: Racecourse and modern developments
            - Dubai Islands: Emerging waterfront destination
            """,
            metadata={"source": "locations", "title": "Dubai Areas"}
        ),
        Document(
            page_content="""
            Property Types and Services
            
            Off-Plan Properties:
            - New launches from top developers
            - Flexible payment plans (typically 20% down, 50% during construction, 30% on handover)
            - Early bird pricing and discounts
            - Direct developer allocations
            
            Secondary Market:
            - Ready properties for immediate occupancy
            - Resale apartments and villas
            - Investment opportunities
            
            Services:
            - Property search and matching
            - Investment consultation
            - Market analysis and reports
            - Payment plan advisory
            - Legal and documentation support
            - Post-sale services
            - Currency exchange services
            """,
            metadata={"source": "services", "title": "Services Offered"}
        ),
        Document(
            page_content="""
            Typical Payment Plans for Off-Plan Properties
            
            Most developers offer flexible payment structures:
            
            Standard Plan:
            - 20% Down payment at booking
            - 50% During construction (quarterly/bi-annual installments over 24-36 months)
            - 30% On handover/completion
            
            Extended Plan (some developers):
            - 10% Down payment
            - 40% During construction
            - 50% Post-handover (1-3 years)
            
            Benefits:
            - Low initial investment
            - Property appreciation during construction
            - Rental income potential post-handover
            - No interest charges on installments
            
            We help clients structure payments according to their financial goals.
            """,
            metadata={"source": "payment_plans", "title": "Payment Plans"}
        ),
    ]
    
    return sample_docs


# Testing function
if __name__ == "__main__":
    print("=" * 60)
    print("REM Dubai RAG Pipeline Test")
    print("=" * 60)
    
    # Initialize
    vector_store = initialize_knowledge_base(scrape_fresh=False)
    
    # Test queries
    test_queries = [
        "What properties do you have in Dubai Marina?",
        "Tell me about Emaar developments",
        "What are the payment plans?",
    ]
    
    print("\n" + "=" * 60)
    print("Testing RAG Queries")
    print("=" * 60)
    
    for query in test_queries:
        print(f"\nQ: {query}")
        response, sources = get_rag_response(query, vector_store)
        print(f"A: {response}")
        print(f"Sources: {len(sources)} documents")
        print("-" * 60)