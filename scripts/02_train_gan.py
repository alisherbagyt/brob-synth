import yaml
import torch
from torch.utils.data import DataLoader
from brob.data.dataset import RangeImageDataset
from brob.train.train_gan import GANTrainer


def main():
    # 1. Load config
    with open("configs/gan.yaml", "r") as f:
        config = yaml.safe_load(f)

    print(f"--- Starting GAN Training ---")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    # 2. Setup Data
    # Point this to the manifest generated in Day 1
    manifest_path = "data/processed/manifest.csv"
    dataset = RangeImageDataset(manifest_path, normalize=True)

    dataloader = DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )

    print(f"Dataset Size: {len(dataset)} frames")
    print(f"Batch Size: {config['batch_size']}")

    # 3. Train
    trainer = GANTrainer(dataloader, config)
    trainer.train()
    print("--- Training Complete ---")


if __name__ == "__main__":
    main()