import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

# -------------------------------
# 1. Custom Dataset
# -------------------------------
class WavelengthDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, self.data.iloc[idx, 0])
        image = Image.open(img_name).convert("RGB")
        wavelength = float(self.data.iloc[idx, 1])  # regression target

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor([wavelength], dtype=torch.float32)

# -------------------------------
# 2. Data Preparation
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor()
])

train_data = WavelengthDataset(
    csv_file="dataset/train_labels.csv",
    root_dir="dataset/train",
    transform=transform
)
val_data = WavelengthDataset(
    csv_file="dataset/valid_labels.csv",
    root_dir="dataset/valid",
    transform=transform
)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

# -------------------------------
# 3. Model Definition (with Dropout)
# -------------------------------
class WavelengthRegressor(nn.Module):
    def __init__(self):
        super(WavelengthRegressor, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 32, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(64*16*16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# -------------------------------
# 4. Early Stopping
# -------------------------------
class EarlyStopping:
    def __init__(self, patience=5, delta=0.0, path="best_model.pth"):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.best_loss = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss > self.best_loss - self.delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(model)
            self.counter = 0

    def save_checkpoint(self, model):
        torch.save(model.state_dict(), self.path)

# -------------------------------
# 5. Training Loop
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = WavelengthRegressor().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
early_stopping = EarlyStopping(patience=5, delta=0.001, path="best_wavelength_model.pth")

epochs = 50
train_losses, val_losses = [], []

for epoch in range(epochs):
    # ---- Training ----
    model.train()
    running_train_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_train_loss += loss.item()
    avg_train_loss = running_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # ---- Validation ----
    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_val_loss += loss.item()
    avg_val_loss = running_val_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    print(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    # ---- Early Stopping ----
    early_stopping(avg_val_loss, model)
    if early_stopping.early_stop:
        print("⏹ Early stopping triggered")
        break

# -------------------------------
# 6. Load Best Model
# -------------------------------
model.load_state_dict(torch.load("best_wavelength_model.pth"))
model.eval()

# -------------------------------
# 7. Visualization
# -------------------------------
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.title("Training vs Validation Loss")
plt.show()

# Scatter plot of predictions
true_vals, pred_vals = [], []
with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)

        true_vals.extend(labels.cpu().numpy())
        pred_vals.extend(outputs.cpu().numpy())

plt.figure()
plt.scatter(true_vals, pred_vals, alpha=0.6)
plt.xlabel("True Wavelength (nm)")
plt.ylabel("Predicted Wavelength (nm)")
plt.title("Predicted vs True Wavelengths")
plt.show()
