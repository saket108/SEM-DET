# DenseSeg Research Layout

This workspace is organized as a compact research project:

- `data/` - dataset and augmentation code
- `model/` - backbone, decoder, losses, and metrics
- `utils/` - geometry, runtime, reporting, and helper utilities
- `train_seg.py` - training entry point
- `evaluate_seg.py` - evaluation entry point

Outputs are written to the configured run directory, typically under `runs/`.

