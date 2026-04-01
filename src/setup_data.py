import os
import zipfile
from tqdm import tqdm
import urllib.request

class DownloadProgressBar(tqdm):
    """Custom tqdm progress bar for urllib downloads."""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)
        
def download_dataset(url, path):
    """Downloads the file"""
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=os.path.basename(path)) as t:
        urllib.request.urlretrieve(url, filename=path, reporthook=t.update_to)
        
def extract_zip(zip_path, extract_to):
    """Extracts a zip file to the specified directory."""
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    os.remove(zip_path)
    
def setup_coco_dataset(base_dir="data/coco"):
    """
    Downloads and structures the COCO blur, sharp, and annotation datasets.
    """
    os.makedirs(base_dir, exist_ok=True)
    
    # Download Kaggle COCO Blur Dataset
    print("\n--- Step 1: Downloading COCO Blur Dataset ---")
    blur_dir = os.path.join(base_dir, "blur")
    if not os.path.exists(blur_dir):
        os.system(f"kaggle datasets download -d iamravigarg/cocoblur -p {base_dir} --unzip")
        kaggle_extract_dir = os.path.join(base_dir, "cocoblur")
        if os.path.exists(kaggle_extract_dir):
            os.rename(kaggle_extract_dir, blur_dir)
    else:
        print("Blur images already exist. Skipping.")

    # Download Official COCO val2017 (Sharp Ground Truth)
    print("\n--- Step 2: Downloading COCO val2017 Sharp Images ---")
    sharp_dir = os.path.join(base_dir, "val2017")
    sharp_zip = os.path.join(base_dir, "val2017.zip")
    if not os.path.exists(sharp_dir):
        download_dataset("http://images.cocodataset.org/zips/val2017.zip", sharp_zip)
        extract_zip(sharp_zip, base_dir)
    else:
        print("Sharp images already exist. Skipping.")

    # Download Official COCO Annotations (Bounding Boxes & Classes)
    print("\n--- Step 3: Downloading COCO Annotations ---")
    ann_dir = os.path.join(base_dir, "annotations")
    ann_zip = os.path.join(base_dir, "annotations_trainval2017.zip")
    if not os.path.exists(ann_dir):
        download_dataset("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", ann_zip)
        extract_zip(ann_zip, base_dir)
    else:
        print("Annotations already exist. Skipping.")

    print(f"\n COCO Dataset setup complete! All files are in {base_dir}")

if __name__ == "__main__":
    setup_coco_dataset()