🛰️ Satellite Damage Assessment (Beginner Version)

This project demonstrates a simple end-to-end pipeline for satellite image segmentation and impact prediction:

Train a U-Net segmentation model on synthetic satellite tiles.

Run inference to produce probability maps of damaged areas.

Train an impact model that predicts impact scores from probability maps + metadata.

📂 Project Structure
.
├── CNN.py                # Main script (train / infer / impact)
├── make_fake_dataset.py  # Script to generate a toy dataset
├── metadata.csv          # Metadata file (auto-created)
├── train/                # Training data
│   ├── images/
│   └── masks/
├── val/                  # Validation data
│   ├── images/
│   └── masks/
├── preds/                # Predictions (.npy files saved here)
├── output/               # Saved segmentation models
└── impact/               # Saved impact models

⚙️ Installation

Install Python (>=3.8).

Install required libraries:

pip install torch torchvision scikit-learn pandas pillow joblib

📊 Step 1: Generate a Toy Dataset

Run once to create fake training/validation images, masks, prediction maps, and metadata.csv:

python make_fake_dataset.py


This will create:

train/ and val/ image/mask folders

preds/ folder with fake .npy probability maps

metadata.csv with random impact values

🏋️ Step 2: Train the Segmentation Model
python CNN.py --mode train_seg \
  --train_img_dir ./train/images \
  --train_mask_dir ./train/masks \
  --val_img_dir ./val/images \
  --val_mask_dir ./val/masks \
  --out_dir ./output


The best model will be saved in ./output/unet.pth.

Each epoch prints the training loss.

🔍 Step 3: Run Inference

Use the trained model to generate probability maps:

python CNN.py --mode infer \
  --model_pth ./output/unet.pth \
  --images_dir ./val/images \
  --out_dir ./preds


Outputs are .npy files in the preds/ folder.

Each .npy file is a 128×128 probability map.

📈 Step 4: Train Impact Model

Train a simple regression model that predicts impact scores using the .npy maps and metadata.csv:

python CNN.py --mode train_impact \
  --metadata_csv ./metadata.csv \
  --prediction_map_dir ./preds \
  --out_dir ./impact


Trains a Linear Regression model.

Prints the Mean Squared Error (MSE).

Saves the model as impact_model.pkl in the impact/ folder.

📌 Notes

The dataset created with make_fake_dataset.py is synthetic (random shapes & values).

This is a learning/demo pipeline — not a real damage detection model.

You can replace the toy dataset with real satellite images + masks when available.

✅ Example Workflow (One-Line Commands for PowerShell)
python make_fake_dataset.py
python CNN.py --mode train_seg --train_img_dir ./train/images --train_mask_dir ./train/masks --val_img_dir ./val/images --val_mask_dir ./val/masks --out_dir ./output
python CNN.py --mode infer --model_pth ./output/unet.pth --images_dir ./val/images --out_dir ./preds
python CNN.py --mode train_impact --metadata_csv ./metadata.csv --prediction_map_dir 

By havish Munagala
