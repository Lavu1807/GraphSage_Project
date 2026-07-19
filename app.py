import streamlit as st

from frontend.dashboard import render_dashboard
from frontend.sidebar import render_sidebar
from utils.logger import get_logger

logger = get_logger(__name__)


def main():
    """
    Main Streamlit application entry point for GraphSage.
    """
    st.set_page_config(page_title="GraphSage with Citations", page_icon="🔍", layout="wide")

    st.title("🔍 GraphSage with Verifiable Citations")
    st.markdown("""
    This demo shows how **GraphSage** provides:
    - **Multi-hop reasoning** across connected information
    - **Verifiable source attribution** for every claim
    - **Transparent reasoning traces** you can audit
    
    Unlike traditional vector RAG, every answer is traceable to its source documents.
    """)

    # Initialize session state
    if "graph_initialized" not in st.session_state:
        st.session_state.graph_initialized = False
        st.session_state.documents = []

    # Render Sidebar
    neo4j_uri, neo4j_user, neo4j_password, llm_model = render_sidebar()

    # Render Dashboard
    render_dashboard(neo4j_uri, neo4j_user, neo4j_password, llm_model)


if __name__ == "__main__":
    logger.info("Starting GraphSage Streamlit app...")
    main()
