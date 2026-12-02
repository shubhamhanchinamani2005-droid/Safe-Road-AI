# SafeRoad AI — Road Hazard Dataset Directory

This directory stores authentic road damage reference photos used by SafeRoad AI's deep visual feature bank.

## Directory Structure

```
ai-engine/dataset/
├── pothole/                # Photos of asphalt potholes and depressions
├── cracked_road/           # Photos of road cracks (alligator, transverse, longitudinal)
├── faded_lane_markings/    # Photos of worn, chipped, or faded painted road lines
├── broken_sign/            # Photos of bent, broken, or damaged road traffic signs
└── normal_road/            # Photos of clean, undamaged asphalt and concrete roads
```

## How to Add New Road Damage Photos

1. **Add your photos**:
   Save any authentic road damage photos (`.jpg`, `.jpeg`, `.png`, or `.webp`) directly into the corresponding subfolder above.

2. **Re-index the feature bank**:
   In your terminal, navigate to the `ai-engine` folder and run:
   ```bash
   python index_dataset.py
   ```

3. The AI engine will automatically extract neural feature embeddings and update `road_feature_bank.npz` in seconds.
   The running server will immediately utilize your newly added photos to accurately verify and classify incoming citizen reports.
