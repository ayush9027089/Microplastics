import torch
from torchvision import transforms
from PIL import Image
import cv2

# -------------------------------
# 1. Import model definition
# -------------------------------
from main import WavelengthRegressor  # make sure main.py is in the same folder

# -------------------------------
# 2. Load trained model
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = WavelengthRegressor().to(device)
model.load_state_dict(torch.load("best_wavelength_model.pth", map_location=device))
model.eval()

# -------------------------------
# 3. Define preprocessing (same as training)
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# -------------------------------
# 4. Single Image Prediction
# -------------------------------
def predict_wavelength(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        prediction = model(image)
    return prediction.item()

# Example usage
if __name__ == "__main__":
    # Test with one stored image
    test_img = "dataset/valid/img3_450.jpg"  # change this path
    pred = predict_wavelength(test_img)
    print(f"Predicted wavelength: {pred:.2f} nm")

    # -------------------------------
    # 5. Real-time camera demo
    # -------------------------------
    cap = cv2.VideoCapture(0)  # 0 = default camera, change if needed

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert OpenCV BGR → RGB → PIL
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tensor = transform(image).unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            pred = model(tensor).item()

        # Show prediction on frame
        cv2.putText(frame, f"{pred:.2f} nm", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Real-time Wavelength Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
