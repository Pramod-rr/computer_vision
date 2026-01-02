# Object Detection with TensorFlow and SSD MobileNet V2
This project implements object detection using TensorFlow's pre-trained SSD MobileNet V2 FPNLite model on COCO dataset. It detects and visualizes objects in images with bounding boxes and confidence scores.

## Features
Object Detection: Detects 80 different object categories from the COCO dataset

Visualization: Draws bounding boxes with labels and confidence scores

Configurable Confidence Threshold: Filter detections based on confidence level

Easy-to-use: Simple pipeline for loading, processing, and visualizing results

## Prerequisites
Required Libraries
Install the following Python packages: 
tensorflow
opencv-python 
pillow 
matplotlib 
numpy

## Model Setup
bash pip install tensorflow opencv-python pillow matplotlib numpy
Model Setup
Download the SSD MobileNet V2 FPNLite model from TensorFlow Model Zoo:

Model: [ssd_mobilenet_v2_fpnlite_640x640_coco17_tpu-8](https://huggingface.co/STMicroelectronics/ssd_mobilenet_v2_fpnlite)

TensorFlow 2 Detection Model Zoo

Place the downloaded model folder in your project directory, or update the MODEL variable in the code with the correct path.
