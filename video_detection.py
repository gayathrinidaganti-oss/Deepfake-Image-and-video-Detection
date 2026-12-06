import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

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
        return self.classifier(self.features(x))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DeepfakeCNN().to(device)
model.load_state_dict(
    torch.load("models/deepfake_model.pth", map_location=device)
)
model.eval()

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

video_path = input("Enter video path: ")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Unable to open video!")
    exit()

classes = ["FAKE", "REAL"]
predictions = []

frame_count = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    frame_count += 1

    if frame_count % 30 == 0:
        image = Image.fromarray(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image)
            prediction = output.argmax(dim=1).item()

        predictions.append(prediction)
        print("Frame prediction:", classes[prediction])

cap.release()

if predictions:
    final_prediction = max(set(predictions), key=predictions.count)
    print("Video Prediction:", classes[final_prediction])
else:
    print("No frames processed.")