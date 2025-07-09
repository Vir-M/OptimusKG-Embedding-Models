import networkx as nx
import numpy as np
from node2vec import Node2Vec
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt


class KGNode2Vec:
    def __init__(self, dimensions=64, walk_length=30, num_walks=200, workers=4, graph=None):
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.workers = workers
        self.graph = graph
        self.model = None
        self.embeddings = None
    
    
    def train_node2vec(self, p=1, q=1):
        if self.graph is None:
            raise ValueError("No graph loaded.")
        
        # Create Node2Vec object
        node2vec = Node2Vec(
            self.graph,
            dimensions=self.dimensions,
            walk_length=self.walk_length,
            num_walks=self.num_walks,
            workers=self.workers,
            p=p,
            q=q
        )
        
        # Train the model
        print("Training Node2Vec model...")
        self.model = node2vec.fit(
            window=10,
            min_count=1,
            batch_words=4
        )
        
        # Extract embeddings
        self.embeddings = {}
        print(self.model.wv.index_to_key[:5])
        for node in self.graph.nodes():
            self.embeddings[node] = self.model.wv.get_vector(str(node))
        
        print(f"Training completed. Generated embeddings for {len(self.embeddings)} nodes.")
        return self.model
    
    def get_node_embedding(self, node):
        if self.embeddings is None:
            raise ValueError("Model not trained yet.")
        return self.embeddings.get(node, None)
    
    def find_similar_nodes(self, target_node, top_k=5):
        if self.embeddings is None:
            raise ValueError("Model not trained yet.")
        
        if target_node not in self.embeddings:
            raise ValueError(f"Node '{target_node}' not found in embeddings.")
        
        target_embedding = self.embeddings[target_node].reshape(1, -1)
        similarities = []
        
        for node, embedding in self.embeddings.items():
            if node != target_node:
                sim = cosine_similarity(target_embedding, embedding.reshape(1, -1))[0][0]
                similarities.append((node, sim))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def visualize_embeddings_2d(self, nodes_to_show=None):
        if self.embeddings is None:
            raise ValueError("Model not trained yet.")
        
        if nodes_to_show is None:
            nodes_to_show = list(self.embeddings.keys())
        
        # Get embeddings for selected nodes
        embeddings_matrix = np.array([self.embeddings[node] for node in nodes_to_show])
        
        # Reduce to 2D using PCA
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(embeddings_matrix)
        
        # Plot
        plt.figure(figsize=(12, 8))
        plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.7)
        
        # Add labels
        for i, node in enumerate(nodes_to_show):
            plt.annotate(node, (embeddings_2d[i, 0], embeddings_2d[i, 1]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        plt.title("Knowledge Graph Node Embeddings (2D PCA)")
        plt.xlabel("First Principal Component")
        plt.ylabel("Second Principal Component")
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def save_embeddings(self, filepath):
        if self.embeddings is None:
            raise ValueError("Model not trained yet.")
        
        # Convert to DataFrame for easy saving
        np.save(filepath, self.embeddings)
        print(f"Embeddings saved to {filepath}")
    
    def get_graph_stats(self):
        if self.graph is None:
            raise ValueError("No graph loaded.")
        
        print(f"Graph Stats:")
        print(f"- Nodes: {self.graph.number_of_nodes()}")
        print(f"- Edges: {self.graph.number_of_edges()}")
        print(f"- Density: {nx.density(self.graph):.4f}")
        print(f"- Average Clustering: {nx.average_clustering(self.graph.to_undirected()):.4f}")

# Example usage
def main():

    nodes_path = '/Users/vir/Downloads/optimuskg_nodes.csv'
    edges_path = '/Users/vir/Downloads/optimuskg_edges.csv'
    
    nodes = pd.read_csv(nodes_path)
    nodes = list(nodes[['id', 'type', 'name', 'source']].itertuples(index=False, name=None))

    edges = pd.read_csv(edges_path)
    edges = list(edges[['x_id', 'y_id','relation']].itertuples(index=False, name=None))


    KG = nx.Graph()

    KG.add_nodes_from((id, {'type': type, 'name': name, 'source': source}) for id, type, name, source in nodes)
    KG.add_edges_from((u, v, {'relation': rel}) for u, v, rel in edges)


    kg_node2vec = KGNode2Vec(dimensions=64, walk_length=30, num_walks=200, graph=KG)
    
    kg_node2vec.get_graph_stats()
    
    kg_node2vec.train_node2vec(p=1, q=1)
    
    kg_node2vec.save_embeddings("node2vec_embeddings.npy")
    
    kg_node2vec.visualize_embeddings_2d()

if __name__ == "__main__":
    main()




