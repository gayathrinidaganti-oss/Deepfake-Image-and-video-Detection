import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import cv2
import tempfile
import os

st.set_page_config(
    page_title="Deepfake Detection",
    page_icon="🔍"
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
        return self.classifier(self.features(x))


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

@st.cache_resource
def load_model():
    model = DeepfakeCNN().to(device)
    model.load_state_dict(
        torch.load(
            "models/deepfake_model.pth",
            map_location=device
        )
    )
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

classes = ["FAKE", "REAL"]

st.title("🔍 Deepfake Detection System")
st.write("Upload an image or video to check its prediction.")

option = st.selectbox(
    "Choose Detection Type",
    ["Image Detection", "Video Detection"]
)

if option == "Image Detection":

    uploaded_image = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="Uploaded Image")

        if st.button("Detect Image"):
            input_image = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(input_image)
                prediction = output.argmax(dim=1).item()

            st.subheader("Prediction: " + classes[prediction])

elif option == "Video Detection":

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:
        st.video(uploaded_video)

        if st.button("Detect Video"):

            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=".mp4"
                ) as temp_file:
                    temp_file.write(uploaded_video.getvalue())
                    temp_path = temp_file.name

                cap = cv2.VideoCapture(temp_path)
                cap.set(cv2.CAP_PROP_POS_MSEC, 0)
                predictions = []
                frame_count = 0

                while True:
                    success, frame = cap.read()

                    if not success:
                        break

                    frame_count += 1

                    if frame_count % 300 == 0:
                        frame_image = Image.fromarray(
                            cv2.cvtColor(
                                frame, cv2.COLOR_BGR2RGB
                            )
                        )

                        input_frame = transform(
                            frame_image
                        ).unsqueeze(0).to(device)

                        with torch.no_grad():
                            output = model(input_frame)
                            prediction = output.argmax(
                                dim=1
                            ).item()

                        predictions.append(prediction)

                cap.release()

                if predictions:
                    final_prediction = max(
                        set(predictions),
                        key=predictions.count
                    )
                    st.subheader(
                        "Video Prediction: "
                        + classes[final_prediction]
                    )
                else:
                    st.warning("No frames could be processed.")

            except Exception as e:
                st.error(f"Error: {e}")

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)