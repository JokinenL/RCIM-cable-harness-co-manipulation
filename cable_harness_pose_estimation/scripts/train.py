#! /usr/bin/python3
from ultralytics import YOLO
import argparse

def main(weights, data, epochs):

    model = YOLO(weights)  # load a pretrained model (recommended for training)


    model.train(
    data=data,
    epochs=epochs,
    imgsz=640,
    translate=0.2,  # Increase translation randomness
    scale=0.3,  # Limit excessive scaling
    fliplr=0.5,  # Keep horizontal flip at 50%
    flipud=0.2,  # Enable vertical flip (20% chance)
    hsv_h=0.02, hsv_s=0.6, hsv_v=0.5  # Adjust color augmentations
    )
                
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", help="Path to pretrained starting weights", default="yolo11n-pose.pt",type=str)
    parser.add_argument("--data", help="Path to YAML file that specifies the dataset details", default="data/cable_harness_pose_train.yaml",type=str)
    parser.add_argument("--epochs", help="Desired number of epochs", default="100",type=int)
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args.weights, args.data, args.epochs)