import tensorflow as tf
import cv2
import os
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

labels = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter',
    'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
    'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana',
    'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

MODEL = "ssd_mobilenet_v2_fpnlite_640x640_coco17_tpu-8"
image_path = "R (2).jpeg.jpg"

def prepare_image(image_path):
    uploaded = Image.open(image_path)
    image = uploaded.convert("RGB")
    image_np = np.array(image)
    input_tensor = tf.convert_to_tensor(np.expand_dims(image_np, 0), dtype=tf.uint8)
    
    return image_np, input_tensor

def detection(model, input_tensor):
    detections = model(input_tensor) 
    boxes = detections['detection_boxes'].numpy()
    classes = detections['detection_classes'].numpy().astype(np.int32)
    scores = detections['detection_scores'].numpy()
    
    return boxes, classes, scores

def visualize(image_np, boxes, classes, scores, labels, confidence_threshold=0.5):
    h, w, _ = image_np.shape 
    for i in range(boxes.shape[1]):
        if scores[0, i] >= confidence_threshold:
            box = boxes[0, i]
            class_id = classes[0, i]
            score = scores[0, i]
            ymin, xmin, ymax, xmax = box
            (left, right, top, bottom) = (xmin * w, xmax * w, ymin * h, ymax * h)
            cv2.rectangle(image_np, (int(left), int(top)), (int(right), int(bottom)), (0, 255, 0), 2)
            label = f"{labels[class_id]}: {score * 100}%"
            cv2.putText(image_np, label, (int(left), int(top) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    plt.figure(figsize=(12,8))
    plt.imshow(image_np)
    plt.axis('off')
    plt.show()
    
def display_image(image_np):
    plt.figure(figsize=(12, 8))
    plt.imshow(image_np)
    plt.axis('off')
    plt.show()

def main():
    model = tf.saved_model.load(os.path.join(MODEL, "saved_model"))
    image_np, input_tensor = prepare_image(image_path)
    boxes, classes, scores = detection(model, input_tensor)
    visualize(image_np, boxes, classes, scores, labels)
    
    display_image(image_np)
    
if __name__ == "__main__": # Entry point
    main()
