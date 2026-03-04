import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from preprocess import load_and_preprocess
from model import LSTMClassifier
from gemini_reply import generate_reply

# -----------------------
# Hyperparameters
# -----------------------
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
BATCH_SIZE = 32
EPOCHS = 3
LR = 0.001

device = torch.device("cpu")

print("Loading and preprocessing dataset...")
input_ids, labels, label_encoder = load_and_preprocess()

# -----------------------
# Train Test Split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    input_ids, labels, test_size=0.2, random_state=42
)

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# -----------------------
# Model
# -----------------------
vocab_size = 30522
output_dim = len(label_encoder.classes_)

model = LSTMClassifier(vocab_size, EMBEDDING_DIM, HIDDEN_DIM, output_dim).to(device)

# -----------------------
# Handle Class Imbalance
# -----------------------
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels.numpy()
)

class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=LR)

# -----------------------
# Training
# -----------------------
print("Training started...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch_inputs, batch_labels in train_loader:
        batch_inputs = batch_inputs.to(device)
        batch_labels = batch_labels.to(device)

        optimizer.zero_grad()
        outputs = model(batch_inputs)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

print("Training completed.")

# -----------------------
# Evaluation
# -----------------------
model.eval()
all_preds = []
all_true = []

with torch.no_grad():
    for batch_inputs, batch_labels in test_loader:
        outputs = model(batch_inputs)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.tolist())
        all_true.extend(batch_labels.tolist())

print("\nClassification Report:")
print(classification_report(all_true, all_preds, target_names=label_encoder.classes_))

print("\nConfusion Matrix:")
print(confusion_matrix(all_true, all_preds))

# -----------------------
# Save Model
# -----------------------
torch.save(model.state_dict(), "model.pth")
print("\nModel saved as model.pth")

# -----------------------
# Sample Prediction
# -----------------------
sample_ticket = "I was charged twice for my subscription."

model.eval()
with torch.no_grad():
    sample_tensor = X_test[0].unsqueeze(0)
    output = model(sample_tensor)
    predicted_class = torch.argmax(output, dim=1).item()

predicted_queue = label_encoder.inverse_transform([predicted_class])[0]

print("\nPredicted Queue:", predicted_queue)

# -----------------------
# Gemini Integration
# -----------------------
API_KEY = os.getenv("GEMINI_API_KEY")

if API_KEY:
    reply = generate_reply(sample_ticket, predicted_queue, API_KEY)
    print("\nGenerated Reply:\n")
    print(reply)
else:
    print("\nGemini API key not set. Skipping reply generation.")