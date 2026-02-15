from pathlib import Path
from ultralytics import YOLO


def main():
    # --- Paths ---
    here = Path(__file__).resolve().parent
    data_yaml = here / "data.yaml"
    assert data_yaml.exists(), f"Missing {data_yaml}. Create data.yaml first."

    # --- Model ---
    # "Lite" = yolov8n (nano). If you later want more accuracy, try yolov8s.
    model = YOLO("yolov8n.pt")  # pretrained weights

    # --- Training config ---
    # For large vessels on tiles, 768–1024 is usually sensible.
    # Increase imgsz if ships are small in your tiles or you need tighter boxes.
    results = model.train(
        data=str(data_yaml),
        task="detect",
        imgsz=1024,
        epochs=100,
        batch=8,              # lower if you get CUDA OOM; raise if you have plenty of VRAM
        device="cpu",             # 0 for first GPU; use "cpu" if no GPU
        workers=8,
        project=str(here / "runs"),
        name="vessel_yolov8n",
        exist_ok=True,

        # --- Useful knobs ---
        patience=20,          # early stopping
        pretrained=True,
        optimizer="auto",     # lets YOLO pick a good default (SGD/AdamW depending)
        seed=42,
        deterministic=False,  # set True for reproducibility (can be slower)

        # --- Satellite-friendly tweaks (optional) ---
        # If mosaic creates unrealistic composites for your data, reduce it or disable:
        mosaic=0.5,           # default is often 1.0; 0 disables
        mixup=0.0,            # can keep at 0 for single-class vessels
        degrees=0.0,          # set small (e.g. 5.0) if you want slight rotations
        translate=0.1,
        scale=0.5,
        fliplr=0.5,           # horizontal flip usually ok for ships
        flipud=0.0,           # vertical flip sometimes ok; depends on your imagery conventions

        # Save behaviour
        save=True,
        save_period=10,       # checkpoint every N epochs
        plots=True,
        verbose=True,
    )

    # --- Validation (optional, but recommended) ---
    metrics = model.val(data=str(data_yaml), imgsz=1024, device=0)
    print("Validation metrics:", metrics)

    print("\nDone.")
    print("Check outputs in:", here / "runs" / "detect" / "vessel_yolov8n")


if __name__ == "__main__":
    main()
