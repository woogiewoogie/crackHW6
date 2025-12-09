# Mini AI Pipeline – Concrete Crack Detection

A simple demonstration project for building a lightweight AI pipeline.

## Project Structure

mini-ai-pipeline/
├── README.md                    # Project description
├── requirements.txt             # Required libraries
├── notebooks/
│   └── pipeline_demo.ipynb      # Main notebook (run this file)
├── src/
│   └── pipeline_utils.py        # Utility functions
├── data/                        # Dataset folder (auto-generated)
└── results/                     # Results folder (auto-generated)

## How to Run

### Step 1: Open the Jupyter Notebook

```bash
cd mini-ai-pipeline/notebooks
jupyter notebook pipeline_demo.ipynb
```

### Step 2: Run all cells in order from top to bottom
- First cell: Installs all required libraries automatically
- Remaining cells: Prepare dataset → Train models → Evaluate → Save results

## Project Description

- Dataset: 200 concrete surface images (100 crack / 100 no-crack)
- Baseline Model: Brightness-based classifier
- AI Model: MobileNetV2 transfer learning
- Output: All results are automatically saved in the results/ folder
(timestamp in English format)

## System Requirements

- Python 3.7+
- Approx. 3–5 minutes runtime (CPU)
