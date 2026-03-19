import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
from neo4j import GraphDatabase
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# --- CONFIGURATION ---
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "password")

class FraudDetectorGNN:
    def __init__(self):
        self.driver = GraphDatabase.driver(URI, auth=AUTH)

    def fetch_graph_data(self):
        print("🔌 Connecting to Neo4j to fetch graph data...")
        query = """
        MATCH (a)-[r:TRANSACTED_WITH]->(b)
        RETURN a.id AS source, b.id AS target, 
               r.amount AS amount, r.isFraud AS label
        LIMIT 50000 
        """
        # Note: We limit to 50k for speed. Remove LIMIT for full training.
        with self.driver.session() as session:
            result = session.run(query)
            data = [record.data() for record in result]
        
        print(f"✅ Fetched {len(data)} transactions from Neo4j.")
        return pd.DataFrame(data)

    def close(self):
        self.driver.close()

# --- 1. PREPROCESSING (The Bridge) ---
# --- UPDATED PREPROCESSING WITH SCALING & AMOUNTS ---
def prepare_data():
    db = FraudDetectorGNN()
    df = db.fetch_graph_data()
    db.close()

    print("⚙️ Processing data with Advanced Features...")
    
    # 1. Map String IDs to Integers
    unique_users = pd.concat([df['source'], df['target']]).unique()
    user_map = {name: i for i, name in enumerate(unique_users)}
    num_nodes = len(unique_users)
    
    # 2. Create Edge Index
    src = df['source'].map(user_map).values
    dst = df['target'].map(user_map).values
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    # 3. ADVANCED FEATURE ENGINEERING
    print("   - Calculating Amounts and Degrees...")
    
    # Convert to Tensors for calculation
    src_t = torch.tensor(src)
    dst_t = torch.tensor(dst)
    amt_t = torch.tensor(df['amount'].values, dtype=torch.float)

    # A. Calculate Degrees (Counts)
    out_degree = torch.bincount(src_t, minlength=num_nodes).float()
    in_degree = torch.bincount(dst_t, minlength=num_nodes).float()

    # B. Calculate Total Amounts (Money)
    # We use scatter_add to sum amounts for each user
     # You might need: pip install torch_scatter
    # If torch_scatter fails, we use a manual loop (slower but safer for now):
    
    sent_amounts = torch.zeros(num_nodes)
    recv_amounts = torch.zeros(num_nodes)
    
    # Fast aggregation using index_add_
    sent_amounts.index_add_(0, src_t, amt_t)
    recv_amounts.index_add_(0, dst_t, amt_t)

    # C. Calculate Averages (Avoid division by zero)
    avg_sent = sent_amounts / (out_degree + 1e-5)
    avg_recv = recv_amounts / (in_degree + 1e-5)

    # 4. LOG NORMALIZATION (Crucial!)
    # Squashes huge numbers: log(10000) -> 9.2, log(1) -> 0.6
    x_out = torch.log1p(out_degree)
    x_in = torch.log1p(in_degree)
    x_sent = torch.log1p(avg_sent)
    x_recv = torch.log1p(avg_recv)

    # Stack into [Num_Nodes x 4] Matrix
    x = torch.stack([x_out, x_in, x_sent, x_recv], dim=1)
    print("   - Features Created: [Log(Out), Log(In), Log(AvgSent), Log(AvgRecv)]")

    # 5. Create Labels (y)
    y = torch.zeros(num_nodes, dtype=torch.float)
    fraud_senders = df[df['label'] == 1]['source'].map(user_map).values
    y[fraud_senders] = 1.0

    # 6. Masks (Train/Test)
    indices = torch.arange(num_nodes)
    # Stratify ensures we split fraud cases evenly
    train_idx, test_idx = train_test_split(indices, test_size=0.2, stratify=y, random_state=42)
    
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    test_mask[test_idx] = True

    data = Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask, test_mask=test_mask)
    return data

# --- 2. THE MODEL (GraphSAGE) ---
class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        # SAGEConv is great for giant graphs (inductive learning)
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        # Layer 1
        x = self.conv1(x, edge_index)
        x = F.leaky_relu(x)
        x = F.dropout(x, p=0.5, training=self.training) #since there is no proper training, so can we remove dropout?
        
        # Layer 2
        x = self.conv2(x, edge_index)
        
        # Output: Sigmoid gives probability between 0 and 1
        return x.squeeze()

# --- 3. TRAINING LOOP ---
# ... (Keep imports and GraphSAGE class same as before) ...

def train_model():
    # 1. Load Data
    data = prepare_data()
    print(f"📊 Graph Object: {data.num_nodes} Nodes, {data.num_edges} Edges")

    # --- CRITICAL FIX: CHECK FOR FRAUD ---
    num_fraud = data.y.sum().item()
    num_safe = len(data.y) - num_fraud
    print(f"🧐 Data Balance: {int(num_safe)} Safe vs {int(num_fraud)} Fraud")

    if num_fraud == 0:
        print("❌ CRITICAL ERROR: Your sample has 0 fraud cases! The model cannot learn.")
        print("   Solution: Increase LIMIT in 'fetch_graph_data' to 200,000 or load specific fraud rows.")
        return

    # --- CRITICAL FIX: CLASS WEIGHTS ---
    # We tell the model: "Fraud is X times more important than Safe"
    weight_value = 25
    pos_weight = torch.tensor([weight_value]) 
    print(f"⚖️  Applying Training Weight: {weight_value:.2f} (Fraud is expensive!)")

    # 2. Initialize Model
    model = GraphSAGE(in_channels=4, hidden_channels=64, out_channels=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # NEW LOSS FUNCTION (Handles weights better)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    print("🚀 Starting Training (Balanced)...")
    model.train()
    
    for epoch in range(601): # Increased epochs slightly
        optimizer.zero_grad()
        
        # Forward Pass
        out = model(data.x, data.edge_index) # Output is raw logits now (no Sigmoid inside model) 
        #here we must do model.forward(data.x, data.edge_index)??
        
        # Calculate Loss
        # Note: We need to align dimensions carefully
        target = data.y[data.train_mask].unsqueeze(1)
        prediction = out[data.train_mask].unsqueeze(1)
        #below we are computing loss, and out is raw logits, and the target is 0/1 label, then why we are not doing torch.sigmoid(prediction) before passing to criterion??
        loss = criterion(prediction, target)
        
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            prob = torch.sigmoid(prediction)
            avg_fraud_prob = prob[target == 1].mean().item()
            avg_safe_prob = prob[target == 0].mean().item()
            
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f}")
            print(f"   --> Avg Confidence on FRAUD cases: {avg_fraud_prob:.4f}")
            print(f"   --> Avg Confidence on SAFE cases:  {avg_safe_prob:.4f}")

    print("✅ Training Complete.")
    torch.save(model.state_dict(), "sentinel_model3.pth")
    print("💾 Model saved.")

# IMPORTANT: You must update your GraphSAGE class 'forward' method 
# to REMOVE the 'torch.sigmoid' at the end for training, 
# because BCEWithLogitsLoss does the sigmoid for you.
#
# Change the last line of GraphSAGE.forward to:
# return x.squeeze()

if __name__ == "__main__":
    train_model()