import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader


class RangeImageDataset(Dataset):
    def __init__(self, manifest_csv: str, normalize: bool = True):
        self.manifest = pd.read_csv(manifest_csv)
        self.normalize = normalize

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, i):
        row = self.manifest.iloc[i]

        # Load image
        img = np.load(row.range_path).astype(np.float32)  # (H, W)

        if self.normalize:
            # Clip max range just in case outliers exist, then normalize to [0, 1]
            img = np.clip(img, 0, 50.0) / 50.0

            # Add channel dimension -> (1, H, W)
        img_tensor = torch.from_numpy(img).unsqueeze(0)

        # Load conditioning variables
        cond_tensor = torch.tensor(
            [row.vx, row.omega, row.height],
            dtype=torch.float32
        )

        return img_tensor, cond_tensor


# ... (existing RangeImageDataset class code) ...

if __name__ == "__main__":
    import os

    # Get the project root (assuming this file is in src/brob/data/)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "../../../"))
    manifest_path = os.path.join(project_root, "data", "processed", "manifest.csv")

    print(f"Looking for manifest at: {manifest_path}")

    if os.path.exists(manifest_path):
        ds = RangeImageDataset(manifest_path)
        loader = DataLoader(ds, batch_size=8, shuffle=True)

        imgs, conds = next(iter(loader))

        print("\n--- Smoke Test Success ---")
        print(f"Batch Images shape:    {imgs.shape}")  # Expected: [8, 1, 64, 512]
        print(f"Batch Conditions shape: {conds.shape}")  # Expected: [8, 3]
        print(f"Condition Example (vx, ω, h): {conds[0].numpy()}")
        print(f"Range Image Max Value (normalized): {imgs.max().item():.4f}")
    else:
        print(f"FAILED: Manifest not found at {manifest_path}")