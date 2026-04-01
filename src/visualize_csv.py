import csv
import numpy as np
import matplotlib.pyplot as plt

def plot_pipeline_metrics(csv_path="pipeline_results.csv"):
    filenames = []
    wiener_psnr, rl_psnr = [], []
    blur_recall, wiener_recall, rl_recall = [], [], []

    with open(csv_path, mode='r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            filenames.append(row['Filename'][-8:-4])
            wiener_psnr.append(float(row['Wiener_PSNR']))
            rl_psnr.append(float(row['RL_PSNR']))
            blur_recall.append(float(row['Blur_Recall']))
            wiener_recall.append(float(row['Wiener_Recall']))
            rl_recall.append(float(row['RL_Recall']))

    x = np.arange(len(filenames))
    width = 0.25

    # Plot PSNR Comparison
    plt.figure(figsize=(12, 5))
    plt.bar(x - width/2, wiener_psnr, width, label='Wiener PSNR', color='skyblue')
    plt.bar(x + width/2, rl_psnr, width, label='RL PSNR', color='salmon')
    plt.ylabel('PSNR (dB)')
    plt.title('Restoration Quality: Wiener vs. Richardson-Lucy')
    plt.xticks(x, filenames, rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig('psnr_comparison.png')
    print("Saved PSNR chart to psnr_comparison.png")

    # Plot Recall Comparison
    plt.figure(figsize=(12, 5))
    plt.bar(x - width, blur_recall, width, label='Blurred', color='gray')
    plt.bar(x, wiener_recall, width, label='Wiener Restored', color='skyblue')
    plt.bar(x + width, rl_recall, width, label='RL Restored', color='salmon')
    plt.ylabel('Recall')
    plt.title('YOLOv8 Object Detection Recall Across Image States')
    plt.xticks(x, filenames, rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig('recall_comparison.png')
    print("Saved Recall chart to recall_comparison.png")