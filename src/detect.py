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
        "avg_confidence": avg_conf
    }
    
    return annotated_rgb, stats