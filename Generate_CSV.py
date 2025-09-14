import os
import pandas as pd

def create_labels_csv(image_dir, csv_path, default_wavelength=450):
    """
    Generates a labels.csv file.
    By default assigns one wavelength to all images (edit logic below if you have real labels).
    """
    files = [f for f in os.listdir(image_dir) if f.lower().endswith((".jpg", ".png"))]
    data = []

    # TODO: Replace this logic with your real labeling scheme
    for f in files:
        # Example: if filenames contain wavelength, extract it
        if "450" in f:
            wavelength = 450
        elif "520" in f:
            wavelength = 520
        elif "600" in f:
            wavelength = 600
        else:
            wavelength = default_wavelength  # fallback

        data.append({"filename": f, "wavelength": wavelength})

    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path} with {len(df)} entries.")

# Generate for train and valid
create_labels_csv("dataset/train", "dataset/train_labels.csv")
create_labels_csv("dataset/valid", "dataset/valid_labels.csv")
