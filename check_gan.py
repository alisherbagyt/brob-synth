import os
import re
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# --- SETTINGS ---
LOG_DIR = r"C:\dev\brob-synth\runs\gan"
# We'll use Recon_L1 as the primary metric for "Best"
TARGET_METRIC = "Metrics/Recon_L1"
MODE = "min"  # Lower L1 loss is better


def get_best_checkpoint():
    # 1. Load TensorBoard events
    print(f"Reading logs from: {LOG_DIR}...")
    event_acc = EventAccumulator(LOG_DIR)
    event_acc.Reload()

    # Check if the metric exists
    scalars = event_acc.Tags().get("scalars", [])
    if TARGET_METRIC not in scalars:
        print(f"Metric '{TARGET_METRIC}' not found. Available metrics: {scalars}")
        return

    # 2. Extract metric data into a dictionary {step: value}
    metrics_data = {s.step: s.value for s in event_acc.Scalars(TARGET_METRIC)}

    # 3. Find all .pth files and extract step numbers
    ckpt_pattern = re.compile(r"ckpt_(\d+)\.pth")
    checkpoints = []

    for filename in os.listdir(LOG_DIR):
        match = ckpt_pattern.search(filename)
        if match:
            step = int(match.group(1))
            full_path = os.path.join(LOG_DIR, filename)

            # Get the metric value for this specific step
            # If the exact step isn't in logs (unlikely with your code),
            # we find the closest recorded step
            recorded_steps = list(metrics_data.keys())
            if step in metrics_data:
                val = metrics_data[step]
            else:
                closest_step = min(recorded_steps, key=lambda x: abs(x - step))
                val = metrics_data[closest_step]

            checkpoints.append({
                "step": step,
                "metric_val": val,
                "filename": filename,
                "path": full_path
            })

    if not checkpoints:
        print("No .pth checkpoints found in the directory.")
        return

    # 4. Create DataFrame and sort
    df = pd.DataFrame(checkpoints)
    df = df.sort_values(by="metric_val", ascending=(MODE == "min"))

    # 5. Output Results
    print("\n--- Top 5 Checkpoints ---")
    print(df[["step", "metric_val", "filename"]].head(5).to_string(index=False))

    best = df.iloc[0]
    print("\n" + "=" * 30)
    print(f"WINNER: {best['filename']}")
    print(f"Step:   {best['step']}")
    print(f"{TARGET_METRIC}: {best['metric_val']:.6f}")
    print(f"Path: {best['path']}")
    print("=" * 30)


if __name__ == "__main__":
    get_best_checkpoint()