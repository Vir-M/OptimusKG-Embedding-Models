import dgl
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from dgl.nn import RelGraphConv
import numpy as np
import pickle
from tqdm import tqdm

class RelationalGCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_relations, num_bases=None):
        super(RelationalGCN, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_relations = num_relations
        
        if num_bases is None:
            num_bases = min(num_relations, 40) # limited bases, can remove
        
        self.conv1 = RelGraphConv(input_dim, hidden_dim, num_relations, 
                                 num_bases=num_bases, activation=F.relu)
        self.conv2 = RelGraphConv(hidden_dim, output_dim, num_relations, 
                                 num_bases=num_bases)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, g, features, etypes):
        h = self.conv1(g, features, etypes)
        h = self.dropout(h)
        h = self.conv2(g, h, etypes)
        return h

class RGCNTrainer:
    def __init__(self, device='auto'):
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        print(f"Using device: {self.device}")
    
    def prepare_graph(self, triples, node_features=None):
        
        nodes = set()
        relations = set()
        
        for s, r, o in triples:
            nodes.add(str(s))
            nodes.add(str(o))
            relations.add(r)
        
        self.node_to_id = {node: i for i, node in enumerate(sorted(nodes))}
        self.relation_to_id = {}
        rel_list = sorted(relations)

        for i, r in enumerate(rel_list):
            self.relation_to_id[r] = i
            self.relation_to_id[f"{r}_reverse"] = i + len(rel_list)  # Reverse rel
        
        self.id_to_node = {i: node for node, i in self.node_to_id.items()}

        src_nodes = []
        dst_nodes = []
        edge_types = []
        
        for s, r, o in triples:
            src_nodes.append(self.node_to_id[str(s)])
            dst_nodes.append(self.node_to_id[str(o)])
            edge_types.append(self.relation_to_id[r])
            
            src_nodes.append(self.node_to_id[o])
            dst_nodes.append(self.node_to_id[s])
            edge_types.append(self.relation_to_id[f"{r}_reverse"])
        
        self.graph = dgl.graph((src_nodes, dst_nodes), num_nodes=len(nodes))
        self.graph.edata['etype'] = torch.tensor(edge_types, dtype=torch.long)
        
        if node_features is not None:
            feature_matrix = []
            feature_dim = len(next(iter(node_features.values())))
            
            for i in range(len(nodes)):
                node_name = self.id_to_node[i]
                if node_name in node_features:
                    feature_matrix.append(node_features[node_name])
                else:
                    feature_matrix.append(np.zeros(feature_dim))
            
            self.graph.ndata['feat'] = torch.tensor(feature_matrix, dtype=torch.float32)
        else:
            # random if nothing given
            feature_dim = 128
            self.graph.ndata['feat'] = torch.randn(len(nodes), feature_dim)
        
        self.num_nodes = len(nodes)
        self.num_relations = len(self.relation_to_id)
        self.feature_dim = self.graph.ndata['feat'].shape[1]
        
        print(f"Graph: {self.num_nodes} nodes, {self.graph.number_of_edges()} edges, {self.num_relations} relations")
        return self.graph
    
    def train_model(self, hidden_dim=128, output_dim=64, lr=0.01, epochs=500, num_bases=None):
        """Train R-GCN model using reconstruction loss"""
        
        self.graph = self.graph.to(self.device)
        
        self.model = RelationalGCN(
            input_dim=self.feature_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_relations=self.num_relations,
            num_bases=num_bases
        ).to(self.device)
        
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=5e-4)
        
        for epoch in tqdm(range(epochs), desc="Training R-GCN"):
            self.model.train()
            optimizer.zero_grad()
            
            embeddings = self.model(self.graph, self.graph.ndata['feat'], self.graph.edata['etype'])
            
            src, dst = self.graph.edges()
            pos_scores = torch.sum(embeddings[src] * embeddings[dst], dim=1)
            
            num_neg = src.shape[0]
            neg_src = torch.randint(0, self.num_nodes, (num_neg * 2,), device=self.device)
            neg_dst = torch.randint(0, self.num_nodes, (num_neg * 2,), device=self.device)

            edge_set = set(zip(src.cpu().numpy(), dst.cpu().numpy()))

            neg_edges = torch.stack([neg_src, neg_dst], dim=1).cpu().numpy()
            mask = np.array([(s, d) not in edge_set for s, d in neg_edges])
            neg_edges = neg_edges[mask]

            neg_edges = neg_edges[:num_neg]
            neg_src = torch.tensor(neg_edges[:, 0], dtype=torch.long, device=self.device)
            neg_dst = torch.tensor(neg_edges[:, 1], dtype=torch.long, device=self.device)

            neg_scores = torch.sum(embeddings[neg_src] * embeddings[neg_dst], dim=1)
            
            pos_loss = -torch.log(torch.sigmoid(pos_scores) + 1e-15).mean()
            neg_loss = -torch.log(1 - torch.sigmoid(neg_scores) + 1e-15).mean()
            
            loss = pos_loss + neg_loss
            
            loss.backward()
            optimizer.step()
            
            if epoch % 50 == 0:
                print(f"Epoch {epoch}: Loss={loss.item():.4f}")
        
        print("Training completed")
    
    def get_embeddings(self):
        self.model.eval()
        with torch.no_grad():
            embeddings = self.model(self.graph, self.graph.ndata['feat'], self.graph.edata['etype'])
            return embeddings.cpu().numpy()
    
    def save_model(self, filepath):
        embeddings = self.get_embeddings()
        
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'node_to_id': self.node_to_id,
            'relation_to_id': self.relation_to_id,
            'id_to_node': self.id_to_node,
            'num_relations': self.num_relations,
            'feature_dim': self.feature_dim,
            'embeddings': embeddings,
            'model_config': {
                'input_dim': self.feature_dim,
                'hidden_dim': self.model.hidden_dim,
                'output_dim': self.model.output_dim,
                'num_relations': self.num_relations
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(save_dict, f)
        
        print(f"Model saved to {filepath}")
        print(f"Embeddings shape: {embeddings.shape}")

def main():

    # change to path of optimuskg edges
    edges = pd.read_csv('/Users/vir/Downloads/optimuskg_edges.csv')

    edges = edges.sample(frac=0.01, random_state=42)

    triples = list(edges[['x_id','relation', 'y_id']].itertuples(index=False, name=None))
    
    trainer = RGCNTrainer()
    
    trainer.prepare_graph(triples)
    
    trainer.train_model(hidden_dim=64, output_dim=32, epochs=500, num_bases=10)
    
    trainer.save_model('rgcn_model_.pkl')

if __name__ == "__main__":
    main()