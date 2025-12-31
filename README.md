# AI-Based Diabetic Retinopathy Grading System

This project implements a Deep Learning model to classify diabetic retinopathy severity from fundus images using PyTorch. It includes a Streamlit web application for easy demonstration.

## Project Structure

```
diabetic_retinopathy/
├── data/               # Dataset directory (create this and put Kaggle data here)
├── models/             # Directory to save trained models
├── src/                # Source code
│   ├── app.py          # Streamlit Web App
│   ├── config.py       # Configuration and Hyperparameters
│   ├── dataset.py      # Data loading and preprocessing
│   ├── evaluate.py     # Evaluation scripts
│   ├── model.py        # Model definition
│   └── train.py        # Training loop
├── requirements.txt    # Dependencies
└── README.md           # This file
```

## Setup Instructions

1.  **Clone/Open the project** in your environment.
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Data Setup

1.  **Download the dataset**:
    This project is designed for the [Diabetic Retinopathy Detection](https://www.kaggle.com/c/diabetic-retinopathy-detection/data) dataset or the resized version [2015 Diabetic Retinopathy Resized](https://www.kaggle.com/datasets/benjaminwarner/resized-2015-2019-blindness-detection-images).
    
    *Recommended for quick start:* Use a resized dataset to save bandwidth/storage.

2.  **Organize Data**:
    Create a `data` directory in the project root.
    Inside `data`, you should have:
    *   `train/`: Directory containing training images.
    *   `trainLabels.csv`: CSV file mapping image names to severity levels.

    Ensure `src/config.py` points to the correct directories if yours differ.

## Running the Web App (Demo)

You can run the Streamlit app even without a trained model (it will show an error or placeholder).

```bash
streamlit run src/app.py
```

## Training the Model

To train the model from scratch:

```bash
python src/train.py
```
