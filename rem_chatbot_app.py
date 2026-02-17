


"""
Real Estate Masters Dubai - RAG Chatbot
A conversational AI assistant for property inquiries using RAG architecture
MINIMAL FIX - Only chat input positioning changed
"""

import streamlit as st
import os
from typing import List, Dict
from collections import deque
import time

# Page config
st.set_page_config(
    page_title="REM Dubai AI Assistant",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look - FIXED: Text visibility + Input positioning
st.markdown("""
<style>
    /* Main headers */
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #64748b;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* chat input to ALWAYS stay at bottom */
    .stChatFloatingInputContainer {
        position: fixed !important;
        bottom: 0 !important;
        left: 0 !important;
        right: 0 !important;
        background-color: #ffffff !important;
        padding: 1rem !important;
        border-top: 2px solid #e2e8f0 !important;
        z-index: 9999 !important;
        box-shadow: 0 -2px 10px rgba(0,0,0,0.1) !important;
    }
    
    /* Ensure main content has bottom padding so messages aren't hidden */
    .main .block-container {
        padding-bottom: 120px !important;
    }        

    /* Chat messages : Added proper text color */
    .stChatMessage {
        background-color: #f8fafc;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    /* Make chat message text visible - CRITICAL FIX */
    .stChatMessage p, 
    .stChatMessage div,
    .stChatMessage span {
        color: #1e293b !important;
    }
    
    /* User messages */
    [data-testid="stChatMessageContent"] {
        color: #1e293b !important;
    }
    
    /* Property card */
    .property-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    
    /* Metric card */
    .metric-card {
        background-color: #f1f5f9;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    
    /* Input box text */
    .stChatInputContainer input {
        color: #1e293b !important;
    }
    
    /* Ensure all markdown text is visible */
    .stMarkdown {
        color: f1f5f9;
    }
    
    /* Fix expander text */
    .streamlit-expanderHeader {
        color: #1e293b !important;
    }
    
    .streamlit-expanderContent {
        color: #1e293b !important;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">🏢 Real Estate Masters Dubai</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-Powered Property Assistant</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://remdubai.com/_next/image?url=%2Fimages%2Fremlogo.png&w=384&q=75", width=200)
    
    st.markdown("### 🤖 About This Chatbot")
    st.info("""
    This AI assistant helps you find properties in Dubai using:
    - **RAG Technology** for accurate answers
    - **Real-time knowledge** from REM Dubai website
    - **Conversational memory** for natural dialogue
    """)
    
    st.markdown("### ⚙️ Settings")
    
    # Model selection
    model_choice = st.selectbox(
        "LLM Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        index=0,
        help="Choose the AI model (gpt-4o-mini is recommended for speed/cost)"
    )
    
    # Temperature
    temperature = st.slider(
        "Response Creativity",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1,
        help="Lower = more focused, Higher = more creative"
    )
    
    # Number of sources
    num_sources = st.slider(
        "Sources to Retrieve",
        min_value=2,
        max_value=10,
        value=5,
        help="Number of relevant documents to retrieve"
    )
    
    st.markdown("---")
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()
    
    # Statistics
    st.markdown("### 📊 Chat Statistics")
    st.metric("Messages", len(st.session_state.get('messages', [])))
    
    st.markdown("---")
    
    # Sample questions
    st.markdown("### 💡 Sample Questions")
    
    sample_questions = [
        "What properties do you have in Dubai Marina?",
        "I want a 2-bed with sea view under 2M AED, similar to Sobha Hartland but closer to Downtown",
        "Tell me about Emaar developments",
        "What are the payment plans available?",
        "List me 2-bedroom apartments",
        "What amenities are offered?",
    ]
    
    for question in sample_questions:
        if st.button(question, key=question, use_container_width=True):
            # Add the question to chat and trigger response generation
            if st.session_state.knowledge_loaded:
                st.session_state.messages.append({"role": "user", "content": question})
                st.session_state.pending_query = question
                st.rerun()
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #64748b; font-size: 0.9rem;'>
    Built by Femina Azeez<br>
    AI Engineer | Full Stack Developer
    </div>
    """, unsafe_allow_html=True)

# --- Cached vector store: loaded once, shared across ALL user sessions ---
@st.cache_resource(show_spinner=False)
def load_shared_vector_store():
    """Load vector store once and share across all sessions."""
    from rag_pipeline import initialize_knowledge_base
    return initialize_knowledge_base()


# --- Rate limiting helper ---
RATE_LIMIT_MAX = 20  # max queries per window
RATE_LIMIT_WINDOW = 60  # seconds


def check_rate_limit() -> bool:
    """Return True if the user is within the rate limit, False if exceeded."""
    now = time.time()
    if "query_timestamps" not in st.session_state:
        st.session_state.query_timestamps = deque()

    # Remove timestamps outside the window
    while st.session_state.query_timestamps and st.session_state.query_timestamps[0] < now - RATE_LIMIT_WINDOW:
        st.session_state.query_timestamps.popleft()

    if len(st.session_state.query_timestamps) >= RATE_LIMIT_MAX:
        return False

    st.session_state.query_timestamps.append(now)
    return True


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "knowledge_loaded" not in st.session_state:
    st.session_state.knowledge_loaded = False

# Main content area
tab1, tab2, tab3 = st.tabs(["💬 Chat", "📚 Knowledge Base", "ℹ️ About"])

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

with tab1:
    # Check if knowledge base is loaded
    if not st.session_state.knowledge_loaded:
        st.warning("⚠️ Knowledge base not loaded. Please initialize it in the 'Knowledge Base' tab.")

        # Quick start button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 Quick Start - Load Knowledge Base", use_container_width=True):
                with st.spinner("Loading REM Dubai knowledge base..."):
                    try:
                        st.session_state.vector_store = load_shared_vector_store()
                        st.session_state.knowledge_loaded = True
                        st.success("✅ Knowledge base loaded successfully!")
                        time.sleep(1)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error loading knowledge base: {str(e)}")
                        st.info("💡 Make sure you have your OpenAI API key set and dependencies installed.")
    else:
        # Display all existing messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                # Show sources if available
                if message["role"] == "assistant" and "sources" in message:
                    with st.expander("📖 View Sources"):
                        for idx, source in enumerate(message["sources"], 1):
                            st.markdown(f"**Source {idx}:** {source}")

        # Two-phase pending query handling:
        # Phase 1: pending_query is set, but ready_to_generate is False
        #   -> question is now visible from the message loop above
        #   -> set ready_to_generate and rerun (so the browser paints the question first)
        # Phase 2: ready_to_generate is True
        #   -> actually generate and stream the response
        if st.session_state.pending_query and not st.session_state.get("ready_to_generate"):
            st.session_state.ready_to_generate = True
            time.sleep(0.1)  # Give the browser time to paint the question
            st.rerun()

        if st.session_state.get("ready_to_generate"):
            query = st.session_state.pending_query
            st.session_state.pending_query = None
            st.session_state.ready_to_generate = False

            # Rate limit check
            if not check_rate_limit():
                st.warning(f"⏳ You've sent too many messages. Please wait a moment before trying again ({RATE_LIMIT_MAX} queries per {RATE_LIMIT_WINDOW}s).")
            else:
              with st.chat_message("assistant"):
                try:
                    from rag_pipeline import get_rag_response_stream

                    with st.spinner("Searching knowledge base..."):
                        stream, sources = get_rag_response_stream(
                            query=query,
                            vector_store=st.session_state.vector_store,
                            chat_history=st.session_state.chat_history,
                            model=model_choice,
                            temperature=temperature,
                            num_sources=num_sources
                        )

                    response = st.write_stream(stream)

                    if sources:
                        with st.expander("📖 View Sources"):
                            for idx, source in enumerate(sources, 1):
                                st.markdown(f"**Source {idx}:** {source}")

                    # Save to session state
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response,
                        "sources": sources
                    })

                    # Update chat history for context
                    st.session_state.chat_history.append({
                        "user": query,
                        "assistant": response
                    })

                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.markdown(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })

with tab2:
    st.markdown("### 📚 Knowledge Base Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Current Status")
        if st.session_state.knowledge_loaded:
            st.success("✅ Knowledge base is loaded and ready")
            
            # Show stats if vector store exists
            if st.session_state.vector_store:
                try:
                    num_docs = len(st.session_state.vector_store.docstore._dict)
                    st.metric("Documents Loaded", num_docs)
                except:
                    st.info("Vector store is active")
        else:
            st.warning("⚠️ Knowledge base not loaded")
    
    with col2:
        st.markdown("#### Actions")
        
        if st.button("🔄 Reload Knowledge Base", use_container_width=True):
            with st.spinner("Reloading knowledge base..."):
                try:
                    load_shared_vector_store.clear()  # Clear the cache
                    st.session_state.vector_store = load_shared_vector_store()
                    st.session_state.knowledge_loaded = True
                    st.success("✅ Knowledge base reloaded successfully!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        
        if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
            st.session_state.vector_store = None
            st.session_state.knowledge_loaded = False
            st.info("Knowledge base cleared. Reload to use the chatbot.")
    
    st.markdown("---")
    
    st.markdown("#### 📂 Data Sources")
    st.info("""
    The knowledge base includes:
    - **Property listings** from REM Dubai website
    - **Developer information** (Emaar, Damac, Sobha, etc.)
    - **Location details** (Dubai Marina, JBR, Business Bay, etc.)
    - **Company information** and services
    """)
    
    st.markdown("#### 🔧 Configuration")
    st.code(f"""
Model: {model_choice}
Temperature: {temperature}
Retrieval Sources: {num_sources}
Chunk Size: 1000 characters
Chunk Overlap: 150 characters
Embedding Model: text-embedding-3-small
    """, language="yaml")

with tab3:
    st.markdown("### ℹ️ About This Project")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### 🎯 Project Overview
        
        This is a **Retrieval-Augmented Generation (RAG)** chatbot built specifically for 
        Real Estate Masters Dubai. It combines:
        
        - **Web scraping** to collect property data
        - **Vector embeddings** for semantic search
        - **LLM integration** for natural responses
        - **Conversational memory** for context-aware dialogue
        
        #### 🛠️ Technology Stack
        
        - **Frontend**: Streamlit
        - **LLM**: OpenAI GPT-4o-mini
        - **Embeddings**: OpenAI text-embedding-3-small
        - **Vector Store**: FAISS
        - **Scraping**: BeautifulSoup4
        - **Framework**: LangChain
        """)
    
    with col2:
        st.markdown("""
        #### 💡 Key Features
        
        ✅ **Accurate Answers** - RAG ensures responses are grounded in real data
        
        ✅ **Source Citations** - Every answer includes source references
        
        ✅ **Conversational** - Maintains context across messages
        
        ✅ **Customizable** - Adjust model, temperature, and retrieval settings
        
        ✅ **Fast** - Optimized chunking and caching strategies
        
        #### 📊 Use Cases
        
        - Property search and recommendations
        - Pricing and availability inquiries
        - Developer and location information
        - Payment plans and financing
        - Community amenities and features
        """)
    
    st.markdown("---")
    
    st.markdown("#### 👨‍💻 Developer Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **Femina Azeez**  
        AI Engineer | Full Stack Developer
        """)
    
    with col2:
        st.markdown("""
        📧 feminaazeezfem@gmail.com  
        📱 +971 52 332 0727
        """)
    
    with col3:
        st.markdown("""
        🔗 [LinkedIn](https://linkedin.com/in/femina-azeez)  
        💻 [GitHub](https://github.com/FeminaGafoor)
        """)
    
    st.markdown("---")
    
    st.markdown("""
    <div style='text-align: center; color: #64748b; margin-top: 2rem;'>
    Built with ❤️ for Real Estate Masters Dubai | February 2025
    </div>
    """, unsafe_allow_html=True)

# Chat input at root level so it floats at the bottom
prompt = st.chat_input(
    "Ask about properties in Dubai...",
    disabled=not st.session_state.knowledge_loaded
)

if prompt and st.session_state.knowledge_loaded:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.pending_query = prompt
    st.rerun()