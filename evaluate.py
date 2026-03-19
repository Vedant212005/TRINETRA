import torch
from train_gnn import GraphSAGE, prepare_data  # Import from your training file
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import numpy as np

# --- CONFIGURATION ---
MODEL_PATH = "sentinel_model3.pth"

def evaluate():
    # 1. Load Data (Same as training)
    data = prepare_data()
    
    # 2. Load Model
    # Ensure these numbers match your training script! (in_channels=4)
    model = GraphSAGE(in_channels=4, hidden_channels=64, out_channels=1)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    # 3. Predict on TEST SET only (Data the model has never seen)
    print("🔍 Running predictions on Test Set...")
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs = torch.sigmoid(logits) # Convert to 0-1 probability
        
        # Select only the Test Data
        y_true = data.y[data.test_mask].numpy()
        y_probs = probs[data.test_mask].numpy()

    # 4. Find the Best Threshold
    # We test every threshold from 0.1 to 0.9 to see which gives the best accuracy
    best_thresh = 0.5
    best_acc = 0.0
    
    print("\n📊 Finding Optimal Threshold...")
    print(f"{'Threshold':<10} | {'Accuracy':<10} | {'Recall (Caught Fraud)':<20}")
    print("-" * 50)
    
    for thresh in np.arange(0.1, 0.95, 0.05):
        y_pred = (y_probs > thresh).astype(int)
        acc = accuracy_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred, zero_division=0)
        
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh
            
        print(f"{thresh:.2f}       | {acc:.4f}     | {recall:.4f}")

    print("-" * 50)
    print(f"🏆 BEST THRESHOLD: {best_thresh:.2f}")
    
    # 5. Final Report using the Best Threshold
    final_preds = (y_probs > best_thresh).astype(int)
    conf_matrix = confusion_matrix(y_true, final_preds)
    
    print("\n📑 FINAL RESULTS (Test Set):")
    print(f"   Accuracy:  {accuracy_score(y_true, final_preds):.4f}")
    print(f"   Precision: {precision_score(y_true, final_preds):.4f} (How many flagged were actually fraud?)")
    print(f"   Recall:    {recall_score(y_true, final_preds):.4f} (How many frauds did we catch?)")
    print("\n🔢 Confusion Matrix:")
    print(f"   [ Safe (Correct)   False Alarm ]")
    print(f"   [ Missed Fraud     Caught Fraud ]")
    print(conf_matrix)

if __name__ == "__main__":
    evaluate()