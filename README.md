# Image-Restoration-and-Object-Detection

## Overview
This project is a complete computer vision pipeline designed to evaluate how image restoration (deblurring) impacts the accuracy of AI object detection. It uses **YOLOv8** for detection and compares two classical restoration algorithms: **Wiener Filtering** and **Richardson-Lucy Deconvolution**.

## Features
- **Automated Data Setup**: Downloads COCO images and annotations, then performs a class-stratified split. 
- **PSF Grid Search**: Automatically finds the best blur kernel parameters (size and angle) by maximizing SSIM.
- **Comprehensive Metrics**: Tracks PSNR and SSIM for image quality, alongside Precision and Recall for object detection.
- **Statistical Analysis**: Performs Paired T-Tests to evaluate the mathematical significance of performance trade-offs.
- **Batch Processing**: Runs the entire pipeline across multiple images and exports results to a CSV.
- **Visualization**: Generates performance charts and side-by-side visual comparisons.

## Installation
1. Clone the repository:
```bash
git clone https://github.com/quinbez/Image-Restoration-and-Object-Detection.git
cd Image-Restoration-and-Object-Detection
```

2. Install Dependencies:
```bash
pip install -r requirements.txt
```

3. **Kaggle API:** Ensure you have your `kaggle.json` credentials configured to allow the automated download of the blurred dataset.

## Usage
The project is controlled via `project.py`. Run the modes in the following order:
1. **Data Setup**
Downloads the COCO dataset and organizes it into stratified train/val/test splits.
```bash
python project.py --mode setup
```

2. **Batch Pipeline**
Runs the restoration and YOLOv8 detection on a sample of the test set. This generates `pipeline_results.csv`.
```bash 
python project.py --mode batch
```

3. **Statistical Analysis**
Reads the `pipeline_results.csv` file and performs a Paired T-Test to check if the drop in the model's Recall score is statistically significant.
```bash
python project.py --mode stats
```

4. **Generate Charts**
Reads the CSV and creates `psnr_comparison.png` and `recall_comparison.png`.
```bash
python project.py --mode report_charts
```

5. **Single Image Visualizer**
Pops up a window showing a side-by-side comparison of a random test image, its restorations, and the resulting AI detections.
```bash
python project.py --mode visualize
```


## Project Structure
- `project.py`: The main entry point for the CLI.
- `src/deblur.py`: Logic for PSF generation and restoration filters.
- `src/detect.py`: YOLOv8 integration and IoU/Precision/Recall math.
- `src/preprocess.py`: Dataset splitting and the automated batch loop.
- `src/setup_data.py`: Logic for downloading and extracting COCO and Kaggle datasets.
- `src/stats.py`: Calculates the statistical significance (p-values) of the detection results.
- `src/utils.py`: Calculation of PSNR/SSIM and plotting functions.
- `src/visualize_csv.py`: Logic for generating report charts from CSV data.