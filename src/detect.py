import cv2
from ultralytics import YOLO

# Load the model once globally so it doesn't reload for every single image
model = YOLO('yolov8n.pt')

def run_object_detection(image):
    """
    Runs YOLOv8 object detection on a given image.
    
    Args:
        image (np.ndarray): The input image (RGB format).
        
    Returns:
        tuple: (annotated_image, detection_stats)
            - annotated_image: Image with bounding boxes drawn (RGB).
            - detection_stats: Dictionary containing count and average confidence.
    """
    results = model(image, verbose=False)
    
    # Return a BGR numpy array with the boxes drawn
    annotated_bgr = results[0].plot()
    
    # Convert back to RGB for matplotlib visualization
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    
    # Extract metrics
    boxes = results[0].boxes
    num_detections = len(boxes)
    
    if num_detections > 0:
        avg_conf = float(boxes.conf.cpu().numpy().mean())
    else:
        avg_conf = 0.0
        
    stats = {
        "count": num_detections,
        "avg_confidence": avg_conf,
        "raw_boxes": boxes
    }
    
    return annotated_rgb, stats

def calculate_iou(boxA, boxB):
    """Calculates Intersection over Union (IoU) between two bounding boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

def get_detection_metrics(truth_boxes, test_boxes, iou_threshold=0.5):
    """
    Calculates Precision and Recall using the sharp image detections as pseudo-ground truth.
    """
    if len(truth_boxes) == 0:
        return {"precision": 0.0, "recall": 0.0}
    if len(test_boxes) == 0:
        return {"precision": 0.0, "recall": 0.0}

    true_positives = 0
    matched_truth = set()

    # Convert YOLO boxes to standard lists [x1, y1, x2, y2]
    truth_coords = truth_boxes.xyxy.cpu().numpy()
    test_coords = test_boxes.xyxy.cpu().numpy()

    for t_box in test_coords:
        best_iou = 0
        best_truth_idx = -1
        
        for idx, gt_box in enumerate(truth_coords):
            if idx in matched_truth:
                continue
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