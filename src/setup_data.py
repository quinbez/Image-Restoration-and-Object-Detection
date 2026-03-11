import os
import subprocess

def download_dataset():
    """
    Creates the data directory and downloads the GoPro dataset from Kaggle.
    Requires kaggle.json API token to be configured.
    """
    # Create data directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    
    print("Downloading and unzipping GoPro dataset. This may take a while...")
    
    # Run the Kaggle CLI command
    command = [
        "kaggle", "datasets", "download", 
        "-d", "rahulbhalley/gopro-deblur", 
        "-p", "data/", 
        "--unzip"
    ]
    
    try:
        subprocess.run(command, check=True)
        print("Dataset successfully downloaded and extracted to data/")
    except subprocess.CalledProcessError as e:
        print(f"Error downloading dataset. Ensure Kaggle API is configured. Details: {e}")

if __name__ == "__main__":
    download_dataset()