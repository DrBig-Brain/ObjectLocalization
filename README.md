# Object Detection with VGG16

A deep learning project for detecting and localizing objects (cucumber, eggplant, mushroom) using VGG16 as the backbone network.

## Project Structure
```
ImageLocalization/
├── dataset.csv            # Dataset annotations with bounding box coordinates
├── training_images/       # Directory containing training images
├── model.ipynb           # Main training notebook
├── model.pth             # Saved model weights
├── normalize_dataset.py   # Script for normalizing bounding box coordinates
└── validate_boxes.py     # Script for validating bounding box data
```

## Dataset
- Total images: 186
- Classes: 3 (cucumber, eggplant, mushroom)
- Image format: JPG
- Annotations: Bounding box coordinates (xmin, xmax, ymin, ymax)

## Model Architecture
- Backbone: VGG16 (pretrained)
- Additional layers:
  - Flatten layer
  - Dense layer (25088 → 512)
  - Classification head (512 → 3 classes)
  - Bounding box regression head (512 → 4 coordinates)

## Training Details
- Training/Testing split: 140/46 images
- Batch size: 4
- Learning rate: 1e-4
- Epochs: 500
- Optimizer: Adam
- Loss functions:
  - Classification: CrossEntropyLoss
  - Bounding Box: MSELoss

## Requirements
```
torch
torchvision
opencv-python
pandas
numpy
```

## Usage

1. Install dependencies:
```bash
pip install torch torchvision opencv-python pandas numpy
```

2. Prepare your dataset:
- Place images in the `training_images/` directory
- Ensure `dataset.csv` contains correct annotations


3. Train the model:
- Open `model.ipynb` in Jupyter Notebook/Lab
- Run all cells to train the model
- Model weights will be saved as `model.pth`

## Model Features
- Transfer learning using VGG16
- Frozen feature extraction layers
- Dual-head architecture for simultaneous classification and localization
- Combined loss function for both tasks

## Performance Optimization
- Normalized bounding box coordinates
- Data validation
- Transfer learning from pretrained weights
- Feature extraction layers frozen for stability

## License
This project is for education purpose only.

## Contributing
Feel free to open issues or submit pull requests for improvements.
