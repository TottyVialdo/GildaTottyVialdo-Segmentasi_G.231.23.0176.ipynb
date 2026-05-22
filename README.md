# Banana Image Segmentation Using Multiple Methods

## Project Description
This project implements image segmentation on a banana dataset using four classical computer vision techniques:

- Thresholding (HSV-based color segmentation)
- K-Means Clustering
- Edge-Based Segmentation (Canny Edge Detection)
- Region-Based Segmentation (Connected Components)

The goal is to compare how each method performs in separating banana objects from the background using pixel-based analysis.

---

## Dataset Structure

Make sure your project directory is structured as follows:

project/
├── main.py
├── banana_database/
│   ├── banana1.jpg
│   ├── banana2.jpg
│   ├── banana3.jpg
│   └── ...
└── output/

---

## Output Structure

After running the program, all results will be saved automatically in the following structure:

output/
├── thresholding/
├── kmeans/
├── edge/
├── region/
└── report/
    └── segmentation_chart.png

Each folder contains segmented results for each method.

---

## Requirements

Install all required dependencies using pip:

pip install opencv-python numpy matplotlib scikit-learn

---

## How to Run

1. Open the project folder in VS Code
2. Make sure Python is installed and selected as interpreter
3. Ensure dataset is inside banana_database/
4. Run the script:

python main.py

---

## Processing Pipeline

The program follows these steps:

1. Preprocessing
- Gaussian Blur for noise reduction
- Conversion to HSV for color-based segmentation
- Conversion to Grayscale for edge and region analysis

2. Segmentation Methods
- Thresholding: detects banana based on yellow color range in HSV
- K-Means Clustering: groups pixels into 4 clusters based on color similarity
- Edge-Based: detects object boundaries using Canny edge detection
- Region-Based: groups connected pixel regions using connected components

3. Output Generation
- Segmented images are saved per method
- A comparison graph of segmented pixel counts is generated automatically

---

## Output Analysis

A bar chart is generated to compare the number of segmented pixels for each method:

output/report/segmentation_chart.png

This graph helps evaluate which method captures the most relevant object area.

---

## Objective

- Understand basic image segmentation techniques
- Compare classical segmentation methods in computer vision
- Analyze performance using pixel-based metrics
- Implement a full processing pipeline from input to output

---

## Notes

- Dataset can be expanded (banana1 to banana21 or more)
- Images should be clear and have distinguishable background
- No manual interaction is required during execution
- All outputs are saved automatically