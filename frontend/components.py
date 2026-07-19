import os
from typing import Any

import networkx as nx
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network


class GraphVisualizer:
    """
    Component for generating interactive graph visualizations
    using NetworkX and PyVis.
    """

    def __init__(self):
        self.graph = nx.Graph()

    def build_graph(self, entities: list[dict], relationships: list[dict]) -> nx.Graph:
        """
        Builds a NetworkX graph from entities and relationships.

        Args:
            entities (List[Dict]): List of entity dictionaries.
            relationships (List[Dict]): List of relationship dictionaries.

        Returns:
            nx.Graph: The constructed NetworkX graph.
        """
        self.graph.clear()

        # Add nodes
        for entity in entities:
            name = entity.get("name")
            if name:
                desc = entity.get("description", "")
                node_type = entity.get("type", "Entity")
                self.graph.add_node(name, title=desc, group=node_type, label=name)

        # Add edges
        for rel in relationships:
            src = rel.get("source")
            tgt = rel.get("target")
            if src and tgt:
                rel_type = rel.get("type", "RELATES_TO")
                desc = rel.get("description", rel_type)

                # Ensure nodes exist in case relationships contain unlisted nodes
                if src not in self.graph:
                    self.graph.add_node(src, title="Inferred Entity", group="Inferred")
                if tgt not in self.graph:
                    self.graph.add_node(tgt, title="Inferred Entity", group="Inferred")

                self.graph.add_edge(src, tgt, title=desc, label=rel_type)

        return self.graph

    def get_statistics(self) -> dict[str, Any]:
        """
        Calculates NetworkX graph statistics.

        Returns:
            Dict[str, Any]: Statistical metrics.
        """
        stats = {
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "connected_components": 0,
            "density": 0.0,
        }

        if stats["node_count"] > 0:
            stats["connected_components"] = nx.number_connected_components(self.graph)
            stats["density"] = round(nx.density(self.graph), 4)

        return stats

    def render(self, height: int = 600):
        """
        Renders the interactive NetworkX graph in Streamlit using PyVis.

        Args:
            height (int): The height of the rendered iframe in pixels.
        """
        if self.graph.number_of_nodes() == 0:
            st.info("Graph is empty. Please ensure entities were successfully retrieved or loaded.")
            return

        # Initialize PyVis network
        net = Network(
            height=f"{height}px", width="100%", bgcolor="#0e1117", font_color="white", directed=True
        )
        net.from_nx(self.graph)

        # Set interactive physics options
        net.set_options("""
        var options = {
          "nodes": {
            "shape": "dot",
            "size": 25,
            "font": {
                "size": 14,
                "color": "#ffffff"
            },
            "borderWidth": 2
          },
          "edges": {
            "color": {
                "inherit": true
            },
            "smooth": {
                "type": "continuous"
            }
          },
          "physics": {
            "forceAtlas2Based": {
              "gravitationalConstant": -50,
              "centralGravity": 0.01,
              "springLength": 100,
              "springConstant": 0.08
            },
            "minVelocity": 0.75,
            "solver": "forceAtlas2Based"
          },
          "interaction": {
            "hover": true,
            "navigationButtons": true,
            "tooltipDelay": 200
          }
        }
        """)

        # Save to temporary HTML file
        html_path = "temp_graph.html"
        net.save_graph(html_path)

        # Read and render in Streamlit
        with open(html_path, encoding="utf-8") as f:
            html_data = f.read()

        if os.path.exists(html_path):
            os.remove(html_path)

        components.html(html_data, height=height + 20)
