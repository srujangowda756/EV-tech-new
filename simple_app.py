import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
from transformers import pipeline
import os

# Simple version without complex LangChain dependencies
CHROMA_DIR = "chroma_db"
MODEL_NAME = "gpt2"

@st.cache_resource
def load_simple_rag():
    # Load sentence transformer for embeddings
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # Connect to ChromaDB
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection("documents")
    
    # Load GPT-2 for text generation
    generator = pipeline('text-generation', model=MODEL_NAME, max_length=200, num_return_sequences=1)
    
    return embed_model, collection, generator

st.set_page_config(page_title="EV Diagnostic Assistant", page_icon="⚡", layout="wide")

# Simple CSS
st.markdown("""
<style>
.stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/4/41/Electric_Car_Icon.png", width=80)
    st.title("⚡ Settings")
    st.markdown("---")
    st.subheader("ℹ️ About")
    st.markdown("This assistant helps you diagnose EV issues by searching through technical manuals.")

# Main Content
st.markdown("<h1 style='text-align: center; margin-bottom: 30px; font-weight: 800;'>⚡ EV Diagnostic Assistant</h1>", unsafe_allow_html=True)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello Technician. What EV error code, symptom, or diagnostic procedure do you need help with today?"}
    ]

# Display chat messages
for message in st.session_state.messages:
    avatar = "🛠️" if message["role"] == "user" else "⚡"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# Load models
try:
    embed_model, collection, generator = load_simple_rag()
    st.success("✅ Models loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading models: {e}")
    st.stop()

# User input
if prompt := st.chat_input("Ask about EV errors (e.g., 'BMS_a066' or 'How to check Inverter resistance?')"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🛠️"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant", avatar="⚡"):
        with st.spinner("🔍 Searching manuals..."):
            try:
                # Embed the query
                query_embedding = embed_model.encode([prompt]).tolist()
                
                # Search ChromaDB
                results = collection.query(
                    query_embeddings=query_embedding,
                    n_results=3
                )
                
                # Prepare context
                context = ""
                sources = []
                if results['documents'] and results['documents'][0]:
                    for i, doc in enumerate(results['documents'][0]):
                        context += f"Document {i+1}: {doc}\n\n"
                        if results['metadatas'] and results['metadatas'][0]:
                            metadata = results['metadatas'][0][i]
                            source = metadata.get('source', 'Unknown')
                            page = metadata.get('page', 0)
                            sources.append(f"{source} - Page {page+1}")
                
                # Simple response (without LLM for now to avoid complexity)
                response = f"Based on the manuals, I found relevant information about your query: '{prompt}'\n\n"
                response += f"**Context from manuals:**\n{context[:500]}...\n\n" if context else "I couldn't find specific information in the manuals.\n\n"
                response += f"**Sources:** {', '.join(sources)}" if sources else "No specific sources available."
                
                st.markdown(response)
                
                # Add to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})
                
            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
