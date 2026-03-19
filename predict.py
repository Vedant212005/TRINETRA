import torch
import torch.nn.functional as F
import math
from neo4j import GraphDatabase
from torch_geometric.nn import SAGEConv

# --- CONFIGURATION ---
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "password")
MODEL_PATH = "sentinel_model3.pth"

# 1. MODEL STRUCTURE (Must match training)
class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.leaky_relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x.squeeze()

# 2. HELPER: FETCH SUBGRAPH (Target + Neighbors)
def fetch_subgraph_data(tx, target_id):
    # This query does three things:
    # 1. Finds the Target Node
    # 2. Finds all Neighbors (up to 50 to prevent overload)
    # 3. Calculates features for ALL of them (Target + Neighbors)
    query = """
    MATCH (target:Client {id: $id})
    
    // Step 1: Collect Target + Neighbors
    OPTIONAL MATCH (target)-[r]-(neighbor)
    WITH target, collect(neighbor) + [target] AS subgraph_nodes
    UNWIND subgraph_nodes AS node
    
    // Step 2: Calculate Features for each node in the subgraph
    // (We need to look at THEIR connections to calculate degrees)
    MATCH (node)-[r_all]-()
    WITH node, count(r_all) AS degree, sum(r_all.amount) AS total_amount
    
    // Step 3: Return Node Data
    RETURN node.id AS id, degree, total_amount
    """
    results = tx.run(query, id=target_id).data()
    
    # Also fetch the connections between these specific nodes to build edge_index
    # We only care about edges where BOTH ends are in our list
    edge_query = """
    MATCH (target:Client {id: $id})-[r]-(neighbor)
    RETURN target.id AS source, neighbor.id AS target
    LIMIT 
    """
    edges = tx.run(edge_query, id=target_id).data()
    
    return results, edges

# 3. PREDICTION LOGIC
def predict(user_id):
    driver = GraphDatabase.driver(URI, auth=AUTH)
    with driver.session() as session:
        node_data, edge_data = session.execute_read(fetch_subgraph_data, user_id)
    driver.close()
    
    if not node_data:
        print(f"❌ User {user_id} not found in database.")
        return 0.0

    # --- A. BUILD NODE MAPPING ---
    # We need to map string IDs ('C123') to numbers (0, 1, 2...) for PyTorch
    # IMPORTANT: Target node must be index 0 for us to find it easily later
    
    # Sort so target is first, or force it
    node_map = {item['id']: i for i, item in enumerate(node_data)}
    
    # Ensure target is in the map (it should be)
    if user_id not in node_map:
        # Fallback if query failed weirdly
        node_map = {user_id: 0} 
        # Add neighbors...
        for i, item in enumerate(node_data):
            if item['id'] != user_id:
                node_map[item['id']] = len(node_map)

    # --- B. ENGINEER FEATURES ---
    features_list = []
    # We must iterate in the order of the map (0, 1, 2...)
    # Create a lookup dict for fast access
    data_lookup = {item['id']: item for item in node_data}
    
    sorted_ids = sorted(node_map, key=node_map.get) # Get IDs [Target, Neighbor1, Neighbor2...]
    
    for nid in sorted_ids:
        data = data_lookup.get(nid, {'degree': 0, 'total_amount': 0})
        
        # Simple feature engineering (same as training)
        deg = float(data['degree'])
        amt = float(data['total_amount'])
        
        # Approximating In/Out split since we did a simplified query
        # For inference, total degree/amount is usually a good enough proxy
        # Log Normalization
        f1 = math.log(deg + 1)      # Degree
        f2 = math.log(deg + 1)      # In-Degree (Approx)
        f3 = math.log((amt/deg if deg>0 else 0) + 1) # Avg Amt
        f4 = math.log((amt/deg if deg>0 else 0) + 1) # Avg Amt
        
        features_list.append([f1, f2, f3, f4])

    x = torch.tensor(features_list, dtype=torch.float)

    # --- C. BUILD EDGE INDEX ---
    # Convert string edges to integer edges
    src = []
    dst = []
    for edge in edge_data:
        if edge['source'] in node_map and edge['target'] in node_map:
            u = node_map[edge['source']]
            v = node_map[edge['target']]
            # Add bi-directional edges because graph is undirected for GNN usually
            src.extend([u, v])
            dst.extend([v, u])
    
    # Add Self-Loops (Critical for GNNs so they don't forget the node itself)
    for i in range(len(node_map)):
        src.append(i)
        dst.append(i)

    edge_index = torch.tensor([src, dst], dtype=torch.long)

    # --- D. INFERENCE ---
    model = GraphSAGE(in_channels=4, hidden_channels=64, out_channels=1)
    try:
        model.load_state_dict(torch.load(MODEL_PATH))
    except:
        print("❌ Model file not found.")
        return 0.0
        
    model.eval()
    
    with torch.no_grad():
        logits = model(x, edge_index)
        probs = torch.sigmoid(logits)
        
        # We only care about the score for Node 0 (The Target)
        # If the model returned a single value (scalar), use it. 
        # If it returned a list (vector), pick index 0.
        if probs.ndim == 0:
            target_score = probs.item()
        else:
            target_score = probs[node_map[user_id]].item()

    print(f"🔍 Subgraph: {len(node_data)} Nodes, {len(edge_data)} Edges")
    return target_score

if __name__ == "__main__":
    while True:
        print("\n" + "="*30)
        uid = input("Enter User ID (e.g. C12345): ")
        if uid == 'q': break
        
        score = predict(uid)
        print(f"🤖 Risk Score: {score:.4f}")
        
        # Use your calibrated threshold here
        if score > 0.65:
            print("🚨 FRAUD DETECTED")
        else:
            print("✅ SAFE")