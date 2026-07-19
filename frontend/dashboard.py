import os

import streamlit as st

from config import (
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    FAISS_INDEX_DIR,
    LLM_PROVIDER,
    UPLOAD_DIR,
)
from frontend.components import GraphVisualizer
from graph.graph_manager import KnowledgeGraphManager
from ingestion.loader import DocumentLoader
from llm.answer_generator import AnswerGenerator
from llm.entity_extractor import extract_entities_with_llm
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.vector_store import VectorStoreManager
from utils.logger import get_logger

logger = get_logger(__name__)


@st.cache_resource
def get_graph_manager(uri, user, password):
    return KnowledgeGraphManager(uri, user, password)


@st.cache_resource
def get_vector_store():
    store = VectorStoreManager(EMBEDDING_MODEL, CHROMA_DB_DIR, FAISS_INDEX_DIR, COLLECTION_NAME)
    store.initialize_vector_store()
    return store


@st.cache_resource
def get_hybrid_retriever(neo4j_uri, neo4j_user, neo4j_password, llm_model):
    vs = get_vector_store()
    gm = get_graph_manager(neo4j_uri, neo4j_user, neo4j_password)
    return HybridRetriever(vector_store=vs, graph_manager=gm, llm_model=llm_model)


@st.cache_resource
def get_answer_generator(model):
    return AnswerGenerator(provider=LLM_PROVIDER, model=model)


def render_dashboard(neo4j_uri: str, neo4j_user: str, neo4j_password: str, llm_model: str):
    """
    Renders the main dashboard consisting of multiple tabs.
    """
    tab1, tab2, tab3 = st.tabs(["📄 Add Documents", "❓ Ask Questions", "🔬 View Graph"])

    with tab1:
        st.header("Step 1: Build Knowledge Graph from Documents")

        st.subheader("Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload files to add to the knowledge graph (PDF, DOCX, TXT, MD)",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
        )

        st.subheader("Or Paste Text Manually")
        sample_docs = {
            "AI Research Paper": """
            GraphSage is a technique developed by Microsoft Research that combines knowledge graphs 
            with retrieval-augmented generation. Unlike traditional RAG which uses vector similarity,
            GraphSage builds a structured knowledge graph from documents, enabling multi-hop reasoning.
            The technique was introduced by researchers including Darren Edge and Ha Trinh.
            GraphSage excels at answering complex questions that require connecting information 
            from multiple sources, such as "What are the relationships between different research projects?"
            """,
            "Company Report": """
            Acme Corp was founded in 2020 by Jane Smith and John Doe in San Francisco.
            The company develops AI-powered analytics tools for enterprise customers.
            Their flagship product, DataSense, uses machine learning to analyze business data.
            Jane Smith previously worked at Google as a senior engineer on the TensorFlow team.
            John Doe was a co-founder of StartupX, which was acquired by Microsoft in 2019.
            Acme Corp raised $50 million in Series B funding led by Sequoia Capital.
            """,
        }

        doc_choice = st.selectbox("Choose sample document:", list(sample_docs.keys()))
        manual_text = st.text_area("Paste your own document:", sample_docs[doc_choice], height=200)
        manual_name = st.text_input("Document name:", doc_choice)

        if st.button("🔨 Extract & Add to Knowledge Graph"):
            with st.spinner("Extracting entities and relationships..."):
                try:
                    graph = get_graph_manager(neo4j_uri, neo4j_user, neo4j_password)

                    final_text = ""
                    final_name = ""
                    doc_names = []

                    if uploaded_files:
                        loader = DocumentLoader()
                        combined_texts = []

                        for uploaded_file in uploaded_files:
                            file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
                            with open(file_path, "wb") as f:
                                f.write(uploaded_file.getbuffer())

                            try:
                                docs = loader.load_document(file_path)
                                file_text = "\n\n".join([d.page_content for d in docs])
                                combined_texts.append(file_text)
                                doc_names.append(uploaded_file.name)
                            except Exception as e:
                                logger.error(f"Error loading {uploaded_file.name}: {e}")
                                st.error(f"Failed to load {uploaded_file.name}: {e}")

                        if combined_texts:
                            final_text = "\n\n---\n\n".join(combined_texts)
                            final_name = ", ".join(doc_names)
                    else:
                        final_text = manual_text
                        final_name = manual_name
                        doc_names.append(final_name)

                    if not final_text:
                        st.warning("No document content to process.")
                        return

                    entities, relationships = extract_entities_with_llm(
                        final_text, final_name, llm_model
                    )

                    for entity in entities:
                        graph.add_entity(entity)

                    for rel in relationships:
                        graph.add_relationship(rel)

                    st.success(
                        f"✅ Extracted {len(entities)} entities and {len(relationships)} relationships"
                    )

                    with st.expander("View Extracted Entities"):
                        for e in entities:
                            st.write(f"**{e.name}** ({e.entity_type}): {e.description}")

                    with st.expander("View Extracted Relationships"):
                        for r in relationships:
                            st.write(
                                f"{r.source} --[{r.relation_type}]--> {r.target}: {r.description}"
                            )

                    st.session_state.graph_initialized = True
                    for name in doc_names:
                        if name not in st.session_state.documents:
                            st.session_state.documents.append(name)

                except Exception as e:
                    logger.error(f"Extraction error: {e}")
                    st.error(f"Error: {e}")
                    st.info("Make sure Neo4j is running and Ollama has the model pulled.")

    with tab2:
        st.header("Step 2: Ask Questions with Verifiable Answers")

        if not st.session_state.graph_initialized:
            st.warning("⚠️ Please add documents to the knowledge graph first.")
        else:
            st.info(
                f"📚 Knowledge graph contains documents: {', '.join(st.session_state.documents)}"
            )

        query = st.text_input(
            "Enter your question:", "What are the key concepts in GraphSage and who developed it?"
        )
        strategy = st.selectbox("Retrieval Strategy:", ["Hybrid", "Vector Only", "Graph Only"])

        if st.button("🔍 Ask with Citations"):
            with st.spinner("Retrieving and generating answer..."):
                try:
                    retriever = get_hybrid_retriever(
                        neo4j_uri, neo4j_user, neo4j_password, llm_model
                    )
                    generator = get_answer_generator(llm_model)

                    # 1. Retrieve
                    st.toast("Retrieving Context...")
                    context = retriever.retrieve(query, strategy=strategy)

                    # 2. Generate
                    st.toast("Generating Answer...")
                    response = generator.generate_answer(query, context)

                    # Display Answer
                    st.subheader("💬 Answer")
                    st.markdown(response.answer)

                    # Display Citations Grouped
                    st.subheader("📚 Source Citations")
                    if response.citations:
                        grouped = {}
                        for cit in response.citations:
                            if cit.source_document not in grouped:
                                grouped[cit.source_document] = []
                            grouped[cit.source_document].append(cit)

                        for doc, cits in grouped.items():
                            with st.expander(f"📖 {doc}"):
                                for c in cits:
                                    st.markdown(
                                        f"**Chunk {c.chunk_number} (Page {c.page_number})** | *Confidence: {c.confidence:.0%}*"
                                    )
                                    st.markdown(f"> {c.source_text}")
                                    st.markdown(f"{c.clickable_link}")
                                    st.divider()
                    else:
                        st.info("No specific citations extracted for this answer.")

                    # Display Analytics
                    st.subheader("📊 Generation Analytics")
                    cols = st.columns(4)
                    cols[0].metric(
                        "Response Time",
                        f"{response.response_metadata.get('response_time_seconds', 0)}s",
                    )
                    cols[1].metric(
                        "Tokens",
                        response.response_metadata.get("completion_tokens", 0)
                        + response.response_metadata.get("prompt_tokens", 0),
                    )
                    cols[2].metric(
                        "Context Elements",
                        f"{response.supporting_chunks} chunks, {response.graph_paths} nodes",
                    )
                    cols[3].metric(
                        "Provider",
                        response.response_metadata.get("provider", "Unknown").capitalize(),
                    )

                except Exception as e:
                    logger.error(f"Answer generation error: {e}")
                    st.error(f"Error: {e}")

    with tab3:
        st.header("🔬 Knowledge Graph Visualization")
        st.info("This tab interactively displays the structure of your knowledge graph.")

        if st.button("📊 Load Interactive Graph & Statistics"):
            try:
                gm = get_graph_manager(neo4j_uri, neo4j_user, neo4j_password)

                # Fetch statistics
                stats = gm.get_graph_statistics()
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Entities", stats.get("total_entities", 0))
                col2.metric("Total Relationships", stats.get("total_relationships", 0))
                col3.metric("Avg Degree", stats.get("average_degree", 0.0))

                top_entity = (
                    stats.get("top_entities", [{"degree": 0}])[0]["degree"]
                    if stats.get("top_entities")
                    else 0
                )
                col4.metric("Top Entity Degree", top_entity)

                # Fetch graph data to visualize
                st.subheader("Interactive Graph Viewer")
                with gm.driver.session() as session:
                    # nodes
                    node_res = session.run(
                        "MATCH (n:Entity) RETURN n.name as name, n.description as description, n.type as type LIMIT 150"
                    )
                    entities = [dict(r) for r in node_res]
                    # edges
                    edge_res = session.run(
                        "MATCH (a:Entity)-[r]->(b:Entity) RETURN a.name as source, b.name as target, type(r) as type, r.description as description LIMIT 250"
                    )
                    relationships = [dict(r) for r in edge_res]

                viz = GraphVisualizer()
                viz.build_graph(entities, relationships)
                viz.render(height=600)

            except Exception as e:
                logger.error(f"Graph load error: {e}")
                st.error(f"Error loading graph: {e}")

        if st.button("🗑️ Clear Graph"):
            try:
                gm = get_graph_manager(neo4j_uri, neo4j_user, neo4j_password)
                gm.clear_graph()
                st.session_state.graph_initialized = False
                st.session_state.documents = []
                st.success("Graph cleared!")
            except Exception as e:
                logger.error(f"Clear graph error: {e}")
                st.error(f"Error: {e}")
