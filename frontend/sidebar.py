import streamlit as st

from config import DEFAULT_LLM_MODEL, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER


def render_sidebar():
    """
    Renders the configuration sidebar for Streamlit.

    Returns:
        tuple: (neo4j_uri, neo4j_user, neo4j_password, llm_model) configuration values.
    """
    st.sidebar.header("⚙️ Configuration")

    neo4j_uri = st.sidebar.text_input("Neo4j URI", NEO4J_URI)
    neo4j_user = st.sidebar.text_input("Neo4j User", NEO4J_USER)
    neo4j_password = st.sidebar.text_input("Neo4j Password", type="password", value=NEO4J_PASSWORD)
    llm_model = st.sidebar.selectbox("LLM Model", [DEFAULT_LLM_MODEL, "mistral", "phi3"])

    return neo4j_uri, neo4j_user, neo4j_password, llm_model
