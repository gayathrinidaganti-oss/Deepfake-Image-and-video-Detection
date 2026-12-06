import torch
import torch.nn as nn
from sklearn.metrics import classification_report,confusion_matrix
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import os

# Device selection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

# Load dataset
train_data = datasets.ImageFolder(
    "dataset/train",
    transform=transform
)

test_data = datasets.ImageFolder(
    "dataset/test",
    transform=transform
)

print("Classes:", train_data.classes)

# Split training data
train_size = int(0.8 * len(train_data))
val_size = len(train_data) - train_size

train_subset, val_subset = random_split(
    train_data, [train_size, val_size]
)

train_loader = DataLoader(
    train_subset, batch_size=64, shuffle=True
)

val_loader = DataLoader(
    val_subset, batch_size=64
)

test_loader = DataLoader(
    test_data, batch_size=64
)

# CNN Model
class DeepfakeCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = DeepfakeCNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
for epoch in range(2):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/3, "
        f"Loss: {total_loss / len(train_loader):.4f}"
    )

    # Validation
    model.eval()
    correct = 0
    all_labels = []
    all_predictions = []
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    print(f"Validation Accuracy: {100 * correct / total:.2f}%")
    print("Classification Report:")
print(classification_report(all_labels, all_predictions, target_names=["FAKE", "REAL"]))

print("Confusion Matrix:")
print(confusion_matrix(all_labels, all_predictions))
# Save model
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/deepfake_model.pth")

print("Model training completed!")
print("Model saved successfully!")