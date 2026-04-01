# AI Prompt Log

## Introduction
This document serves as a log of the artificial intelligence assistance I utilized while building this project. 

Throughout the development process, I used [Google's Gemini](https://gemini.google.com/?hl=en-AU) as a pair-programming assistant to help me conceptualize ideas, troubleshoot bugs, and optimize my code. Rather than having the AI write the entire codebase for me, I used Gemini strategically to tackle complex logic, understand new libraries, and improve the overall structure of my pipeline. 

The log below details the prompts I used and provides a breakdown of how the AI's responses helped shape my final architecture.

## Prompts and AI Responses

### Prompt 1:
Explain what classical filter algorithms are (like the Wiener filter, Richardson-Lucy algorithm or others), and how they work?

### AI Response:
Classical filter algorithms are the foundational mathematical tools used in signal and image processing to remove noise, sharpen details, or reverse blurring. Unlike modern deep learning approachs that "learn" from data, these algorithms rely on stochastic processes and deconvolution to restore an image based on a known or estimated degradation model.

**1. The Wiener Filter** 

The Wiener filter is the standard for **noise reduction**. It operates on the principle of Mean Square Error (MSE) minimization. It assumes that both the signal and the noise are stationary linear stochastic processes with known spectral characteristics

**How it Works**

The goal is to find an estimate $\hat{s}(t)$ of an uncorrupted signal $s(t)$ by minimizing the statistical error:
$$E|s(t) - \hat{s}(t)|^2$$

- **Frequency Domain**: It works in the Fourier domain. If you have a blurry image with noise, a simple inverse filter would amplify the noise to infinity at high frequencies.

- **The "Wiener" Balance**: The filter weights the restoration by the **Signal-to-Noise Ratio (SNR**)**. Where the noise is high, the filter rolls off (attenuates); where the signal is strong, it allows the restoration to proceed.

**2. Richardson-Lucy Deconvolution**
While the Wiener filter is a one-shot linear filter, Richardson-Lucy is an **iterative, non-linear** algorithm. It is widely used in astronomy and medical imaging to counteract "point spread" (blurring).

**How it Works**

It is based on **Bayesian statistics** (specifically Poisson statistics). It assumes the image is a collection of light counts (photons).

1. **Prediction**: It starts with an initial guess of the sharp image.

2. **Comparison**: It blurs that guess using a known Point Spread Function (PSF) and compares it to the actual blurry observed image.

3. **Correction**: It calculates a "correction factor" based on the ratio of the observed image to the blurred guess.

4. **Update**: It applies this factor to the guess and repeats.

Because it is iterative, it can produce much sharper edges than the Wiener filter, though it can eventually introduce "ringing" artifacts if run for too many cycles.

**3. The Kalman Filter**

While often associated with navigation, the Kalman filter is a "recursive" classical filter used to estimate the state of a dynamic system over time.

**How it Works**

It operates in two steps: **Predict** and **Update**.

- **Predict**: Based on the previous state, it predicts where the signal (or object) should be next, along with an estimate of uncertainty.

- **Update**: It takes a new, noisy measurement and calculates a "Kalman Gain." This gain determines how much to trust the new measurement versus the internal prediction.

**4. Gaussian and Median Filters (Spatial Filters)**

These are simpler "sliding window" algorithms used for basic preprocessing.

- **Gaussian Filter**: A "low-pass" filter that replaces each pixel value with a weighted average of its neighbors. This effectively "smears" high-frequency noise but also blurs sharp edges.

- **Median Filter**: A non-linear filter that replaces a pixel with the **median** value of its neighborhood. It is exceptionally good at removing "salt-and-pepper" (impulse) noise while preserving edges better than a Gaussian blur.

### Prompt 2:
How do they differ from moden models like GAN or diffusion?

### AI Response:
The shift from classical filters to modern generative models like GANs and Diffusion represents a move from **mathematical restoration** to **learned synthesis**.

While classical filters try to "clean" the signal you already have, modern models use their "knowledge" of the world to "re-imagine" what the missing parts should look like.

**1. Mathematical Recovery vs. Learned Priors**

Classical algorithms are **deterministic** and grounded in physics. If you know the exact blur kernel (the Point Spread Function), a Richardson-Lucy deconvolution will mathematically reverse it.
- **Classical**: Operates on the specific pixels of the input. It has no "concept" of what a face or a tree looks like; it only knows gradients and frequencies.
- **Modern**: These models have **learned priors**. If a Diffusion model sees a blurry patch where an eye should be, it doesn't just sharpen the blur; it draws a high-fidelity eye based on millions of examples it saw during training.

**2. Generative Adversarial Networks (GANs)**

GANs treat image restoration as a "game" between two neural networks: a **Generator** and a **Discriminator**.
- **How they differ**: Instead of minimizing Mean Square Error (like the Wiener filter), GANs minimize a "perceptual" loss.
- **The Benefit**: GANs are excellent at creating sharp textures (like skin pores or grass) that classical filters would simply smooth over.
- **The Risk**: GANs can "hallucinate." They might create details that look realistic but weren't in the original scene (e.g., changing the shape of a person’s button or adding a freckle).

**3. Diffusion Models**

Diffusion models (like Stable Diffusion or Midjourney) work by reversing a process of adding noise.
- **The Process**: They are trained by taking a clear image, slowly adding Gaussian noise until it's unrecognizable, and then learning to reverse that step-by-step.
- **How they differ**: While a Median filter removes noise by looking at neighboring pixels, a Diffusion model removes noise by "predicting" the underlying structure.
- **Iterative Nature**: Like Richardson-Lucy, Diffusion is iterative. However, instead of iterating toward a mathematical convergence, it iterates toward a high-probability "image" defined by the model's training distribution.

**The "Hallucination" Gap**

A classical filter will never add a mountain to a landscape if it wasn't there. A modern model might, if it thinks a mountain "belongs" in that composition. This makes classical filters the gold standard for **scientific and legal evidence** (like forensics or medical imaging), while modern models dominate **creative and consumer** tech (like photo upscaling on your phone).

**Sources:**
- https://www.mathworks.com/help/images/deblurring-images-using-the-lucy-richardson-algorithm.html
- https://www.mdpi.com/2072-4292/15/20/5062
- https://pubmed.ncbi.nlm.nih.gov/29870364/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC9523650/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC8204145/#:~:text=In%20the%20case%20of%20MRI,high%2Dfrequency%20noise%20and%20hallucinations
- https://pmc.ncbi.nlm.nih.gov/articles/PMC8017406/
- https://scale.com/guides/diffusion-models-guide
- https://arxiv.org/html/2502.14944v1

### Prompt 3:
Explain the Math behind Weiner Filter in detail

### AI Response:
The Wiener filter is most elegant in the Fourier (frequency) domain because convolution becomes simple multiplication. To derive the Wiener filter, we treat it as an optimization problem where we want to find a filter $w(t)$ that produces an estimate $\hat{s}(t)$ as close as possible to the original signal $s(t)$.

**1. The Setup**

We start with our observed signal $y(t)$, which is the original signal $s(t)$ convolved with a blur kernel $h(t)$, plus some additive noise $\eta(t)$:$$y(t) = (h * s)(t) + \eta(t)$$Our goal is to create a filter $w(t)$ such that the reconstructed signal $\hat{s} = w * y$ minimizes the Mean Square Error (MSE):$$J = E[(s(t) - \hat{s}(t))^2]$$

**2. Moving to the Frequency Domain**

Calculus with convolutions is difficult, so we move to the frequency domain using the Fourier Transform.
- Let $S(f)$, $Y(f)$, and $H(f)$ be the Fourier transforms of the signal, observation, and blur.
- Our estimate becomes: $\hat{S}(f) = W(f)Y(f)$.

The error we want to minimize at each frequency component is:$$E[|S(f) - W(f)Y(f)|^2]$$

**3. Minimizing the Error**

To find the optimal $W(f)$, we take the derivative of the error with respect to $W(f)$ and set it to zero. Using the principle of **orthogonality** (the error should be uncorrelated with the data), we arrive at:$$W(f) = \frac{E[S(f)Y^*(f)]}{E[Y(f)Y^*(f)]}$$

Where $Y^*(f)$ is the complex conjugate. Now, we substitute $Y(f) = H(f)S(f) + N(f)$ into this expression.

**4. The Final Form**

Assuming the signal $s$ and noise $\eta$ are uncorrelated (meaning their cross-power is zero), the terms simplify beautifully:

**1. Numerator**: $E[S(H^*S^* + N^*)] = H^* E[|S|^2] = H^* P_{ss}(f)$

**2. Denominator**: $E[(HS+N)(H^*S^*+N^*)] = |H|^2 P_{ss}(f) + P_{\eta\eta}(f)$

Plugging these back in, we get the **Wiener Filter formula**:$$W(f) = \frac{H^*(f) P_{ss}(f)}{|H(f)|^2 P_{ss}(f) + P_{\eta\eta}(f)}$$

**5. Why this works (The Ratio)**

If we divide both the numerator and denominator by $P_{ss}(f)$, we get the practical version:$$W(f) = \frac{1}{H(f)} \left[ \frac{|H(f)|^2}{|H(f)|^2 + \frac{1}{SNR(f)}} \right]$$
- **When SNR is high**: The term in the brackets $\approx 1$. You are basically doing $1/H(f)$ (Inverse Filtering).
- **When SNR is low**: The denominator becomes large, making $W(f)$ small. This "mutes" the frequency so the noise doesn't blow up.

**Summary of the Logic**
- The numerator ($H^ P_{ss}$):* Tries to restore the signal strength and correct the phase shift caused by blur.
- The denominator ($|H|^2 P_{ss} + P_{\eta\eta}$): Acts as a normalization factor that accounts for the total power (signal + noise) at that frequency.

### Prompt 4:
Similarly explain the Math behind Richardson-Lucy (RL) Algorithm

### AI Response:
The Richardson-Lucy (RL) algorithm is different from the Wiener filter because it doesn't just apply a single mathematical "fix" and stop. Instead, it is an iterative refiner—it makes a guess, checks how wrong it is, and then fixes that guess over and over again.

The math behind the **Richardson-Lucy (RL) algorithm** is based on **Bayesian statistics** and **Poisson distributions**. While the Wiener filter uses a single step, RL is an iterative process that treats the image as a collection of light particles (photons).

Here is the breakdown of the formula and the steps to write in your notes:

**1. The Core Formula**

The update rule for the next guess ($\hat{s}_{t+1}$) looks like this:$$\hat{s}_{t+1} = \hat{s}_t \cdot \left[ \frac{y}{\hat{s}_t * h} * \hat{h} \right]$$

**The Variables:**
- $\hat{s}_t$: Your current "guess" of the sharp image.
- $y$: The actual blurry, noisy photo you took.
- $h$: The blur kernel (the Point Spread Function).
- $\hat{h}$: The "adjoint" or flipped version of the blur kernel.
- $*$: The symbol for convolution (smearing).

**2. Step-by-Step Logic**

**Step A: The Prediction ($\hat{s}_t * h$)**

The algorithm takes its current guess and blurs it. It is essentially saying: "If my guess is right, what would the blurry version look like?"

**Step B: The Ratio ($\frac{y}{\text{Prediction}}$)**

It compares the real blurry photo ($y$) to its prediction.
- If the ratio is **1**, the prediction is perfect.
- If the ratio is **greater than 1**, the guess was too dark in that spot.
- If the ratio is **less than 1**, the guess was too bright.

**Step C: The Back-Projection ($* \hat{h}$)**

This is the most "math-heavy" part. Since the error (the ratio) is in the "blurry" space, the algorithm smears that error back through the flipped blur kernel ($\hat{h}$). This "votes" on which original pixels were likely responsible for the mistake.

**Step D: The Update ($\hat{s}_t \cdot [\dots]$)**

Finally, it multiplies the old guess by this correction factor. Because it uses **multiplication** rather than addition, the pixel values can never become negative, which is physically realistic for light.

### Prompt 5:
Help me generate a custom linear motion blur Point Spread Function (PSF) kernel in Python using OpenCV and NumPy, given a specific kernel size and angle? I need to ensure the kernel is properly rotated and mathematically normalized so image brightness is maintained during deconvolution. Describe it and send me a sample of the code.

### AI Response:
Here is the code sample and a description of exactly what it is doing:
```python
def generate_motion_psf(size, angle):
    kernel = np.zeros((size, size))
    center = size // 2
    cv2.line(kernel, (0, center), (size, center), 1, thickness=1)

    rotation_matrix = cv2.getRotationMatrix2D((center, center), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rotation_matrix, (size, size))

    # Normalize so it sums to 1 to maintain image brightness
    return kernel / np.sum(kernel)
```
**How it works:**

* `np.zeros`: Initializes a square matrix of zeros as a blank canvas.
* `center`: Calculates the exact middle coordinate of the grid.
* `cv2.line`: Draws a 1-pixel thick horizontal line across the center, representing a baseline 0-degree motion blur.
* `cv2.getRotationMatrix2D` & `cv2.warpAffine`: Calculates the mathematical matrix to pivot the line and physically rotates it to the target angle.
* `np.sum(kernel)`: Normalizes the matrix by dividing the kernel by its total sum. This critical step ensures the final matrix values equal exactly 1.0, guaranteeing the image maintains its original brightness during deconvolution.

### Prompt 6:
Explain PSNR and SSIM metrics and send me links where I can learn more about them.

### AI Response:
Here is a brief breakdown of exactly what these two metrics are some excellent resources where you can dive deeper into the math, theory, and real-world applications of PSNR and SSIM.

**1. PSNR (Peak Signal-to-Noise Ratio)**
- **What it is:** It calculates the absolute, pixel-by-pixel mathematical difference between your ground truth (sharp) image and your restored image. It is fundamentally based on the Mean Squared Error (MSE).

- **The Math:**$$PSNR = 10 \cdot \log_{10} \left( \frac{MAX^2}{MSE} \right)$$
- **How to read it:** It is measured in decibels (dB). A **higher** number is better because it means you have more "signal" (accurate image data) and less "noise" (blur, artifacts, or error).
- **The Catch:** PSNR is a brute-force mathematical calculation. It doesn't actually care if the image looks good to a human or an AI; it only cares if the raw pixel numbers match up.

**2. SSIM (Structural Similarity Index Measure)**

- **What it is:** This is a much "smarter" metric. Instead of just looking at raw pixel values, SSIM was designed to mimic how the human visual system actually perceives quality. It measures the degradation of **luminance** (brightness), **contrast**, and **structure** (edges and patterns).
- **How to read it:** It outputs a score ranging from -1 to 1 (though usually, you'll see it as 0.0 to 1.0). A score of 1.0 means the images are perfectly identical. **Higher** is better.
- **The Catch:** Because it looks at structure (like the sharp edges that YOLOv8 relies on to draw bounding boxes), SSIM is widely considered a much better indicator of true image quality than PSNR.

Since you are looking to learn and understand these concepts on a deeper level, I have included some visual aids to help conceptualize them!

**1. PSNR (Peak Signal-to-Noise Ratio)**
- [Wikipedia: Peak Signal-to-Noise Ratio:](https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio) This is the best place to see the exact mathematical formulas, including how it uses Mean Squared Error (MSE) under the hood. It also provides standard industry benchmarks, noting that typical PSNR values for 8-bit image compression fall between 30 and 50 dB.
- [What Is PSNR in Image Processing? (PatSnap)](https://eureka.patsnap.com/article/what-is-psnr-in-image-processing-a-simple-guide-to-peak-signal-to-noise-ratio): A highly readable guide that breaks down the difference between the "signal" (the data you want to preserve) and the "noise" (unwanted variations). It provides a great cheat sheet for interpreting values: High (30-50 dB), Medium (20-30 dB), and Low (10-20 dB).

**2. SSIM (Structural Similarity Index Measure)**
- [Wikipedia: Structural Similarity Index Measure](https://en.wikipedia.org/wiki/Structural_similarity_index_measure): This covers the history and theory behind SSIM, explaining how it was designed as a "perception-based model" that considers luminance, contrast, and structure to mimic human vision.
- [Making Sense of PSNR, SSIM, VMAF (Visionular)](https://visionular.ai/vmaf-ssim-psnr-quality-metrics/): A great deep-dive from a video encoding company that explains why SSIM often outperforms MSE/PSNR in visual tests. It explains how SSIM captures blurring artifacts and measures the subjective loss of coding, making it correlate much better with actual human viewing.

**3. Comparing PSNR and SSIM (The "Aha!" Moment)**
- [PSNR vs. SSIM: Comparing Image Quality Metrics](https://imageupsize.com/blog/psnr-vs-ssim-comparing-image-quality-metrics): This article is perfect for understanding the exact trade-offs you explored in your project. It summarizes that PSNR focuses on pixel-level technical accuracy, while SSIM evaluates structural consistency, aligning more closely with how humans actually perceive visuals. It provides a great rule of thumb: use PSNR for quick technical evaluations (like compression analysis) and SSIM for assessing visual appeal (like AI-enhanced images).

### Prompt 7:
How can I write a Python function using the Ultralytics YOLOv8 library to run object detection on an image, draw the bounding boxes, and extract the total number of detections along with their average confidence score? Please describe it and send me a sample of the code.

### AI Response:
Here is the code sample and a simple description of exactly what it is doing:
```python
import cv2
from ultralytics import YOLO

# Load the model once globally so it doesn't reload for every single image
model = YOLO('yolov8n.pt')

def run_object_detection(image):
    # 1. Run Inference
    results = model(image, verbose=False)
    
    # 2. Draw Bounding Boxes
    annotated_bgr = results[0].plot()
    
    # 3. Format for Visualization
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    
    # 4. Extract Math/Metrics
    boxes = results[0].boxes
    num_detections = len(boxes)
    
    if num_detections > 0:
        avg_conf = float(boxes.conf.cpu().numpy().mean())
    else:
        avg_conf = 0.0
        
    stats = {
        "count": num_detections,
        "avg_confidence": avg_conf
    }
    
    return annotated_rgb, stats
```
**How it works:**
- `YOLO('yolov8n.pt')`: This loads the pre-trained YOLOv8 "nano" model. Loading it globally (outside the function) ensures your code doesn't waste time reloading the heavy AI model for every single image in a batch.
- `results = model(...)`: This passes your image into the neural network to find the objects.
- `results[0].plot()`: YOLO has a built-in feature that automatically draws the bounding boxes and class labels directly onto the image array.
- `cv2.cvtColor`: OpenCV processes images in BGR color format by default, but libraries like Matplotlib expect RGB. This swaps the color channels so your final images don't look blue!
- `boxes.conf.cpu().numpy().mean()`: This grabs the raw confidence scores (how sure the AI is that it found an object) from the GPU tensor, moves them to the CPU, converts them to a standard NumPy array, and calculates the average score for the whole image.

**Resource to learn more:**
- [Official Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/): The ultimate guide for all YOLOv8 features, parameters, and python usage.

### Prompt 8:
I wanted to switch from the GoPro dataset to the COCO dataset, how do I parse the COCO `instances_val2017.json` file to find the primary object class for each image, and perform a stratified 70/15/15 train/val/test split? Describe it and send me a sample of the code."

### AI Response:
Here is the code sample and a simple description of exactly what it is doing:
```python
import json
from collections import defaultdict
import random

def create_dataset_split(ann_file, val_ratio=0.15, test_ratio=0.15):
    # 1. Load the COCO Annotations
    with open(ann_file, 'r') as f:
        coco_data = json.load(f)
    
    # 2. Map images to all their object categories
    image_categories = defaultdict(list)
    for ann in coco_data['annotations']:
        image_categories[ann['image_id']].append(ann['category_id'])
    
    # 3. Group images by their most frequent (primary) category
    stratified_groups = defaultdict(list)
    for img_meta in coco_data['images']:
        img_id = img_meta['id']
        cats = image_categories.get(img_id, [])
        
        # Find the category that appears the most times in this image
        primary_cat = max(set(cats), key=cats.count) if cats else 0 
        stratified_groups[primary_cat].append(img_meta['file_name'])
        
    # 4. Perform the Stratified Split
    random.seed(42)
    splits = {"train": [], "val": [], "test": []}

    for cat, filenames in stratified_groups.items():
        random.shuffle(filenames)
        total = len(filenames)
        test_size = int(total * test_ratio)
        val_size = int(total * val_ratio)
        
        # Slice the array into the 70/15/15 buckets
        splits["test"].extend(filenames[:test_size])
        splits["val"].extend(filenames[test_size:test_size + val_size])
        splits["train"].extend(filenames[test_size + val_size:])
        
    return splits
```

**How it works:**
- `json.load(f)`: This parses the massive COCO JSON file and converts it into a standard Python dictionary so you can easily loop through the data.
- `defaultdict(list)`: This creates a dictionary that automatically starts with an empty list if a key doesn'/t' exist yet. It maps every single image_id to a giant list of every category_id (object) found inside that image.
- `max(set(cats), key=cats.count)`: This is a brilliant Python one-liner. It looks at the list of objects in an image (e.g., [car, car, car, person, dog]), counts them up, and sets the "primary" category to whatever appeared the most (in this case, car).
- `random.shuffle(filenames)`: Before splitting the data, it randomizes the order of the images within each category so your AI doesn't accidentally learn patterns based on alphabetical file names!
- `filenames[:test_size]`: This uses Python array slicing to mathematically chop the shuffled list into perfectly proportioned 70% Train, 15% Validation, and 15% Test buckets for every single object class.

**Resources to learn more:**
- [COCO Data Format Documentation](https://www.google.com/search?q=https://cocodataset.org/%23format-data): The official guide explaining how bounding boxes, categories, and image IDs are structured inside the COCO JSON files.
- [Stratified Sampling in Machine Learning](https://en.wikipedia.org/wiki/Stratified_sampling): A breakdown of why dividing datasets by class distribution (stratification) prevents AI models from becoming biased toward overly common objects.

### Prompt 9:
I am using YOLOv8. How can I extract the raw bounding box coordinates and write a custom function to calculate Intersection over Union (IoU), Precision, and Recall by comparing the detections on restored images against the sharp ground truth? Describe it and send me a sample of the code.

### AI Response:
Here is the code sample and a simple description of exactly what it is doing:

```python
def calculate_iou(boxA, boxB):
    # Determine the (x, y)-coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # Compute the area of intersection
    interArea = max(0, xB - xA) * max(0, yB - yA)
    
    # Compute the area of both bounding boxes
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    # Compute the intersection over union
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

def get_detection_metrics(truth_boxes, test_boxes, iou_threshold=0.5):
    true_positives = 0
    matched_truth = set()

    truth_coords = truth_boxes.xyxy.cpu().numpy()
    test_coords = test_boxes.xyxy.cpu().numpy()

    for t_box in test_coords:
        best_iou = 0
        best_truth_idx = -1
        
        for idx, gt_box in enumerate(truth_coords):
            if idx in matched_truth: continue # Don't double-count ground truth
            
            iou = calculate_iou(t_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_truth_idx = idx
                
        if best_iou >= iou_threshold:
            true_positives += 1
            matched_truth.add(best_truth_idx)

    false_positives = len(test_boxes) - true_positives
    false_negatives = len(truth_boxes) - true_positives

    precision = true_positives / (true_positives + false_positives + 1e-6)
    recall = true_positives / (true_positives + false_negatives + 1e-6)

    return {"precision": precision, "recall": recall}
```

**How it works:**
- `calculate_iou`: Calculates the exact mathematical overlap of two boxes by finding their overlapping area and dividing it by their total combined area.
`truth_coords.xyxy`: Pulls the standard [x1, y1, x2, y2] pixel coordinates out of YOLO's tensor format.
- `matched_truth = set()`: This is a crucial fail-safe. If the AI detects two boxes overlapping the exact same ground-truth car, this prevents both from being counted as "True Positives."
- `iou_threshold=0.5`: An industry-standard threshold; the boxes must overlap by at least 50% to be considered a successful match.
- **Precision/Recall Math**: Calculates Precision (how many of the AI's detections were actually correct) and Recall (how many of the actual objects the AI managed to find).Resources to learn more:

**Resources to learn more:**
- [Intersection over Union (IoU) for object detection (PyImageSearch)](https://pyimagesearch.com/2016/11/07/intersection-over-union-iou-for-object-detection/): An excellent visual breakdown of how the overlapping math works for bounding boxes.
- [Precision vs. Recall (Towards Data Science)](https://www.google.com/search?q=https://towardsdatascience.com/precision-vs-recall-386cf9f89488): A clear explanation of what these two metrics mean in the context of machine learning.

### Prompt 10:
Write an automated batch pipeline that performs a Grid Search for the Point Spread Function (PSF). It needs to test multiple kernel sizes and angles using a fast Wiener filter, select the optimal PSF based on the highest SSIM score, and then apply that optimal PSF for the final Richardson-Lucy restoration. Describe it and send me a sample of the code.

### AI Response:
Here is the code sample and a simple description of exactly what it is doing:
```python
# ... (inside pipeline loop) ...
best_ssim = -1
best_psf = None
best_size = 0
best_angle = 0

print("  Running PSF Grid Search...")
# Brute-force test combinations of size and angle
for size in [15, 30, 45]:
    for angle in [0, 45, 90, 135]:
        # Generate the test kernel
        test_psf = generate_motion_psf(size=size, angle=angle)
        
        # Apply a fast Wiener filter to test the kernel
        test_img, _ = evaluate_filter(apply_wiener_filter, blur_img, test_psf, balance=0.01)
        
        # Calculate how well this kernel restored the image structurally
        metrics = calculate_metrics(sharp_img, test_img)
        
        # Keep track of the highest SSIM score
        if metrics['ssim'] > best_ssim:
            best_ssim = metrics['ssim']
            best_psf = test_psf
            best_size = size
            best_angle = angle
            
print(f"  Best PSF found: Size={best_size}, Angle={best_angle} (SSIM={best_ssim:.4f})")

# Final Evaluation with Best PSF
rl_img, rl_time = evaluate_filter(apply_rl_filter, blur_img, best_psf, iterations=15)
# ... (continue with detection) ...
```

**How it works:**
- **Nested Loops** (`for size... for angle...`): This creates a "Grid Search." The script systematically tests 12 different combinations of blur kernels (e.g., Size 15 at 0°, Size 15 at 45°, etc.).
- **Wiener Filter as a Proxy**: Richardson-Lucy is slow. Instead of running RL 12 times per image, the script uses the much faster Wiener filter to quickly estimate which kernel works best.
- **SSIM as the Fitness Function**: It compares the restored image to the sharp ground truth using SSIM. The highest SSIM score dictates the "winning" variables.
- **Applying the Winner**: Once the loops finish, the optimal `best_psf` is passed into the heavier `apply_rl_filter` for the final rigorous evaluation.

**Resources to learn more:**
- [Hyperparameter Optimization (Grid Search)](https://www.google.com/search?q=https://en.wikipedia.org/wiki/Hyperparameter_optimization%23Grid_search): Explains the concept of systematically scanning through a manually specified subset of parameter spaces.

### Prompt 11:
How do I read a CSV file of pipeline results and generate side-by-side bar charts for PSNR and Recall using matplotlib to compare the original blurry image with the restored images? Describe it and send me a sample of the code.

### AI Response:
Here is the code sample and a simple description of exactly what it is doing:

```python
import csv
import numpy as np
import matplotlib.pyplot as plt

def plot_pipeline_metrics(csv_path="pipeline_results.csv"):
    filenames, wiener_psnr, rl_psnr = [], [], []

    # 1. Read the CSV Data
    with open(csv_path, mode='r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            filenames.append(row['Filename'][-8:-4]) # Slice for clean labels
            wiener_psnr.append(float(row['Wiener_PSNR']))
            rl_psnr.append(float(row['RL_PSNR']))

    # 2. Setup Bar Offsets
    x = np.arange(len(filenames))
    width = 0.25

    # 3. Plot PSNR Comparison
    plt.figure(figsize=(12, 5))
    plt.bar(x - width/2, wiener_psnr, width, label='Wiener PSNR', color='skyblue')
    plt.bar(x + width/2, rl_psnr, width, label='RL PSNR', color='salmon')
    
    # 4. Format and Save
    plt.ylabel('PSNR (dB)')
    plt.title('Restoration Quality: Wiener vs. Richardson-Lucy')
    plt.xticks(x, filenames, rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig('psnr_comparison.png')
```

**How it works:**
- `csv.DictReader`: This automatically maps the data in your CSV to a dictionary using your headers. It prevents you from having to look up data by raw column index numbers.
- `row['Filename'][-8:-4]`: COCO filenames are very long (e.g., `000000000632.jpg`). This string slice grabs just the 4 significant digits before the `.jpg` so your graph labels aren't overlapping.
- `np.arange` & **Bar Widths**: To place two bars side-by-side for the exact same image, the script calculates a center point (`x`), then shifts the Wiener bar slightly to the left (`x - width/2`) and the RL bar slightly to the right (`x + width/2`).
- `plt.savefig`: Instead of popping up a UI window that requires the user to manually click "Save," this renders the chart invisibly in the background and writes it directly to a `.png` file.

**Resources to learn more:**
- [Matplotlib Grouped Bar Charts](https://matplotlib.org/stable/gallery/lines_bars_and_markers/barchart.html): The official documentation showing how to offset X-axis positions to create grouped visual comparisons.
- [Python CSV Module](https://docs.python.org/3/library/csv.html): Documentation on reading and writing tabular data in Python.