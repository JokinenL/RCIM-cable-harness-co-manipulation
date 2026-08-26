#! /usr/bin/python3
from ultralytics import YOLO
import argparse
import yaml
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2

OUTPUT_NAME_PREFIX = "gt_vs_pred_close_dist_"
OUTPUT_NAME_SUUFFIX = ".png"


# Distance tolerance thresholds for PCK values (in pixels)
T1 = 33
T2 = 66

TAU = 0.9

# Confidence tolerance thresholds
tau1 = 0.25 # YOLO default
tau2 = 0.5
tau3 = 0.8
tau4 = 0.85
tau5 = 0.9 # The one used in the current system implementation
tau6 = 0.95

# Colors for different T values
COLOR_T1 = (0, 255, 0) # For T1
COLOR_T2 = (0, 0, 255) # For T2

# Custom markers
MARKER_X = 0
MARKER_O_FILLED = 1
MARKER_O_EMPTY = 2

# Constants for drawing keypoints
KP_RADIUS = 3

## Green and red dots ##
GT_COLOR = (0, 255, 0) # Green for GT keypoints
GT_MARKER = MARKER_O_FILLED # Marker for GT keypoints
PRED_COLOR = (0, 0, 255) # Red for predicted keypoints
PRED_MARKER = MARKER_O_FILLED # Marker for predicted keypoints

KP_INDEX_COLOR = (255, 0, 0) # Blue for keypoint index text

FONT_SCALE = 0.675

T1_LABEL = "T1"
T2_LABEL = "T2"


###################################################
### ->->-> Prediction legend box styling ->->-> ###
LEGEND_BACKGROUND_COLOR = (150, 150, 150)
LEGEND_BOX_BORDER_COLOR = (0, 0, 0)
LEGEND_BOX_BORDER_THICKNESS = 1
LEGEND_FONT_COLOR = (0, 0, 0)
LEGEND_FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
LEGEND_FONT_SCALE = 0.65
LEGEND_FONT_THICKNESS = 1
LEGEND_BOX_INTERNAL_PADDING = 6
IMG_BORDER_TO_LEGEND_BOX_PADDING = 10
LEGEND_SYMBOL_TO_TEXT_PADDING = 10
LEGEND_LINESPACE_TO_TEXT_HEIGHT_RATIO = 1.5

# Symbol types
LINE = 0
CIRCLE = 1
VALID_SYMBOL_TYPES = [LINE, CIRCLE]

# Descender letters
DESCENDER_LETTERS = {"q", "y", "p", "g", "j"}

### <-<-<- Prediction legend box styling <-<-<- ###
###################################################


    

class LegendSymbol():
    def __init__(self, symbol_type, color, thickness, circle_radius=None, line_length=None, line_ending_height=None):
        if symbol_type not in VALID_SYMBOL_TYPES:
            raise Exception(f"Invalid symbol_type: {symbol_type}. Must be in {VALID_SYMBOL_TYPES}.")
        
        self.type = symbol_type
        self.color = color
        self.thickness = thickness
        if symbol_type == LINE:
            self.line_length = line_length
            self.line_ending_height = line_ending_height
            self.width = int(line_length + 2*(thickness // 2))
            self.height = int(line_ending_height)
            self.box_to_symbol_offset_x = int(LEGEND_BOX_INTERNAL_PADDING + self.thickness // 2 + self.line_length)
            self.symbol_to_text_offset_x = int(self.thickness // 2 + LEGEND_SYMBOL_TO_TEXT_PADDING)
        elif symbol_type == CIRCLE:        
            self.radius = circle_radius
            if thickness >= 1:
                self.width = int(2 * circle_radius + 1 + 2*(thickness // 2))
                self.height = int(2 * circle_radius + 1 + 2*(thickness // 2))
            else:
                self.width = int(2 * circle_radius + 1)
                self.height = int(2 * circle_radius + 1)
            self.box_to_symbol_offset_x = int(self.width // 2 + LEGEND_BOX_INTERNAL_PADDING)
            self.symbol_to_text_offset_x = int(self.width // 2 + LEGEND_SYMBOL_TO_TEXT_PADDING)

SYMBOLS = [
            LegendSymbol(symbol_type=LINE, color=COLOR_T1, thickness=1, line_length=T1, line_ending_height=8),
            LegendSymbol(symbol_type=LINE, color=COLOR_T2, thickness=1, line_length=T2, line_ending_height=8),
            LegendSymbol(symbol_type=CIRCLE, color=GT_COLOR, thickness=-1, circle_radius=KP_RADIUS),
            LegendSymbol(symbol_type=CIRCLE, color=PRED_COLOR, thickness=-1, circle_radius=KP_RADIUS)
          ]
LEGEND_TEXTS = ["T1",
                "T2",
                "Ground truth",
                "Prediction"]

class LegendBoxDrawer():
    def get_legend_box_origin(self, img):
        w_img, h_img = self.get_img_shape(img=img)
        bottom_left_x = IMG_BORDER_TO_LEGEND_BOX_PADDING
        bottom_left_y = h_img - IMG_BORDER_TO_LEGEND_BOX_PADDING
        bottom_left = (bottom_left_x, bottom_left_y)
        w_box, h_box = self.get_legend_box_size()
        top_left_x = bottom_left_x
        top_left_y = bottom_left_y - h_box

        return (int(top_left_x), int(top_left_y))
    
    def get_img_shape(self, img):
        h, w = img.shape[:2]
        return w, h
    
    def get_linespace(self):
        max_text_height = 0
        for text in LEGEND_TEXTS:
            text_height = cv2.getTextSize(text, LEGEND_FONT_FACE, LEGEND_FONT_SCALE, LEGEND_FONT_THICKNESS)[0][1]
            if text_height > max_text_height:
                max_text_height = text_height
        linespace = LEGEND_LINESPACE_TO_TEXT_HEIGHT_RATIO*max_text_height
        return linespace
    
    def get_legend_box_size(self):
        max_text_width = 0
        box_height = 0 # Initialization
        linespace = self.get_linespace()
        for i, text in enumerate(LEGEND_TEXTS):
            if i == 0:
                box_height += LEGEND_BOX_INTERNAL_PADDING # Top padding
                text_height = cv2.getTextSize(text, LEGEND_FONT_FACE, LEGEND_FONT_SCALE, LEGEND_FONT_THICKNESS)[0][1]
                box_height += text_height
            else:
                box_height += linespace
            
            if i == len(LEGEND_TEXTS) - 1:
                if any(ch in DESCENDER_LETTERS for ch in text):
                    text_baseline = cv2.getTextSize(text, LEGEND_FONT_FACE, LEGEND_FONT_SCALE, LEGEND_FONT_THICKNESS)[1]
                    box_height += text_baseline
                box_height += LEGEND_BOX_INTERNAL_PADDING # Bottom padding

            text_width = cv2.getTextSize(text, LEGEND_FONT_FACE, LEGEND_FONT_SCALE, LEGEND_FONT_THICKNESS)[0][0]
            if text_width > max_text_width:
                max_text_width = text_width

        common_box_to_symbol_offset_x = self.get_common_box_to_symbol_offset_x()
        common_symbol_to_text_offset_x = self.get_common_symbol_to_text_offset_x()
        box_width = common_box_to_symbol_offset_x + common_symbol_to_text_offset_x + max_text_width + LEGEND_BOX_INTERNAL_PADDING


        return int(box_width), int(box_height)
    
    def draw_prediction_legend_background(self, img):

        box_top_left_x, box_top_left_y = self.get_legend_box_origin(img)
        box_width, box_height = self.get_legend_box_size()

        
        box_bottom_right_x = box_top_left_x + box_width
        box_bottom_right_y = box_top_left_y + box_height

        print(f"box_top_left_x: {box_top_left_x}, box_top_left_y: {box_top_left_y}, box_bottom_right_x: {box_bottom_right_x}, box_bottom_right_y: {box_bottom_right_y}")

        cv2.rectangle(img, (box_top_left_x, box_top_left_y), (box_bottom_right_x, box_bottom_right_y), LEGEND_BACKGROUND_COLOR, thickness=-1)
        cv2.rectangle(img, (box_top_left_x, box_top_left_y), (box_bottom_right_x, box_bottom_right_y), LEGEND_BOX_BORDER_COLOR, LEGEND_BOX_BORDER_THICKNESS)

    def get_common_box_to_symbol_offset_x(self):
        max_symbol_width = 0
        widest_symbol = None
        for i, symbol in enumerate(SYMBOLS):
            if symbol.width > max_symbol_width:
                max_symbol_width = symbol.width
                widest_symbol = symbol
        return widest_symbol.box_to_symbol_offset_x
    
    def get_common_symbol_to_text_offset_x(self):
        max_symbol_to_text_offset = 0
        for i, symbol in enumerate(SYMBOLS):
            if symbol.symbol_to_text_offset_x > max_symbol_to_text_offset:
                max_symbol_to_text_offset = symbol.symbol_to_text_offset_x
        return max_symbol_to_text_offset

    
    def display_legends(self, img):
        self.draw_prediction_legend_background(img)

        ## Drawing the actual legends ##
        x_box, y_box = self.get_legend_box_origin(img) # Top-left origin of the box
        y_text = y_box # Initialization
        linespace = self.get_linespace()
        box_to_symbol_offset_x = self.get_common_box_to_symbol_offset_x()
        symbol_to_text_offset_x = self.get_common_symbol_to_text_offset_x()

        if len(SYMBOLS) != len(LEGEND_TEXTS):
            raise(f"The number of symbols and legend texts need to match! "
                   "Now the lengths are: {len(symbols)} (symbols) and {len(LEGEND_TEXTS)} (legends)")
        
        for i, symbol in enumerate(SYMBOLS):
            text = LEGEND_TEXTS[i]
            text_height = cv2.getTextSize(text, LEGEND_FONT_FACE, LEGEND_FONT_SCALE, LEGEND_FONT_THICKNESS)[0][1]
            if i == 0:
                y_text += LEGEND_BOX_INTERNAL_PADDING
                y_text += text_height
            else:
                y_text += linespace
            y_text = int(y_text)
            y_symbol = int(y_text - text_height // 2)
            x_symbol = int(x_box + box_to_symbol_offset_x)
            x_text = int(x_symbol + symbol_to_text_offset_x)

            if symbol.type == LINE:
                x_line_right = x_symbol
                x_line_left = x_symbol - symbol.line_length
                cv2.line(img, (x_line_left, y_symbol), (x_line_right, y_symbol), color=symbol.color, thickness=symbol.thickness, lineType=cv2.LINE_AA)
                cv2.line(img, (x_line_left, y_symbol - symbol.line_ending_height // 2), (x_line_left, y_symbol + symbol.line_ending_height // 2), color=symbol.color, thickness=symbol.thickness, lineType=cv2.LINE_AA)
                cv2.line(img, (x_line_right, y_symbol - symbol.line_ending_height // 2), (x_line_right, y_symbol + symbol.line_ending_height // 2), color=symbol.color, thickness=symbol.thickness, lineType=cv2.LINE_AA)
            elif symbol.type == CIRCLE:
                cv2.circle(img, (x_symbol, y_symbol), radius=symbol.radius, color=symbol.color, thickness=symbol.thickness)

            cv2.putText(img, text, (x_text, y_text), LEGEND_FONT_FACE, LEGEND_FONT_SCALE, LEGEND_FONT_COLOR, LEGEND_FONT_THICKNESS, lineType=cv2.LINE_AA)
        return img
    


class ImageWithLabel():
    def __init__(self, id, img, label):
        self.id = id
        self.img = img
        self.label = label

class CustomYoloPoseModelEvaluator():
    def __init__(self, weights, data, img_name, display_legends):
        self.model = YOLO(weights)
        self.data = data
        self.img_name = img_name
        self.display_legends = display_legends
        self.sample = self.get_img_label_pair()
        self.results = self.get_results()
        self.num_of_keypoints = self.get_num_of_keypoints()
        self.legend_box_drawer = LegendBoxDrawer()
        self.output_dir = self.get_output_dir()

    def get_output_dir(self):
        with open(self.data, "r") as f:
            self.data = yaml.safe_load(f)
        
        output_dir = self.data["output_dir"]
        return output_dir


    def draw_marker(self, img, x, y, marker, color):

        center = (int(x), int(y))
        if marker == MARKER_X:
            cv2.drawMarker(img, center, color=color, markerType=cv2.MARKER_TILTED_CROSS, markerSize=8, thickness=2, line_type=cv2.LINE_AA)
        elif marker == MARKER_O_FILLED:
            cv2.circle(img, center, radius=KP_RADIUS, color=color, thickness=-1)
        elif marker == MARKER_O_EMPTY:
            cv2.circle(img, center, radius=KP_RADIUS, color=color, thickness=1)
        else:
            raise ValueError(f"Unknown marker type: {marker}")

       
                
    def draw_keypoints(self, tau=TAU):
        print(f"\nComputing and displaying results...")
        kps_pred, obj_conf, img_shape = self.get_keypoint_predictions()
        print(f"kps_pred (x, y, confidence):\n----------\n{kps_pred}\n----------\n")
        h, w = img_shape
        kps_gt = self.get_yolo_label_data_as_keypoint_list(self.sample.label)
        cv_img = cv2.imread(self.sample.img)
        for i, kp_gt in enumerate(kps_gt):
            kp_pred = kps_pred[i]
            x_gt = kp_gt[0]*w
            y_gt = kp_gt[1]*h
            visible_gt = (kp_gt[2] != 0) # 0 -> invisible; 1 -> occluded; 2 -> completely visible
            x_pred, y_pred, kp_conf = kp_pred
            inside_visible_area = (0 <= x_pred <= w) and (0 <= y_pred <= h) and not (x_pred == 0 and y_pred == 0)
            visible_pred = (kp_conf >= tau) and inside_visible_area
            if visible_gt:
                # KP itself
                self.draw_marker(cv_img, x_gt, y_gt, GT_MARKER, GT_COLOR)
                # cv2.putText(img=cv_img, text=str(i), org=(int(x_gt), int(y_gt)), color=KP_INDEX_COLOR, fontFace=1, fontScale=1, thickness=1)
                # Tolerance areas
                cv2.circle(cv_img, (int(x_gt), int(y_gt)), radius=T1, color=COLOR_T1, lineType=cv2.LINE_AA, thickness=1)
                cv2.circle(cv_img, (int(x_gt), int(y_gt)), radius=T2, color=COLOR_T2, lineType=cv2.LINE_AA, thickness=1)
            if visible_pred:
                self.draw_marker(cv_img, x_pred, y_pred, PRED_MARKER, PRED_COLOR)
                # cv2.putText(img=cv_img, text=str(i), org=(int(x_pred), int(y_pred)), color=KP_INDEX_COLOR, fontFace=1, fontScale=1, thickness=1)
        
        if self.display_legends:
            cv_img = self.legend_box_drawer.display_legends(cv_img)

        cv2.imshow(f"Sample ID: {self.sample.id} | tau: {tau}", cv_img)
        # Produces output paths like "<path_to_output_directory>/gt_vs_pred_close_dist_13_Color.png"
        output_path = os.path.join(self.output_dir, f"{OUTPUT_NAME_PREFIX}{self.sample.id}{OUTPUT_NAME_SUUFFIX}")
        cv2.imwrite(output_path, cv_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        
    def get_num_of_keypoints(self):
        kp_list = self.get_yolo_label_data_as_keypoint_list(label=self.sample.label)
        num_of_keypoints = len(kp_list)       
        return num_of_keypoints
    
    def get_best_conf_with_id(self, results):
        boxes = results.boxes
        best_conf = 0
        best_id = 0
        for i in range(len(boxes.conf.numpy())):
            conf = boxes.conf.numpy()[i]
            if conf > best_conf:
                best_conf = conf
                best_id = i
        return best_conf, best_id

    def get_keypoint_predictions(self):
        img_shape = self.results.orig_shape
        keypoint_arrays = self.results.keypoints.data.numpy()
        obj_conf, i = self.get_best_conf_with_id(self.results)
        return keypoint_arrays[i], obj_conf, img_shape
        

    def get_yolo_label_data_as_keypoint_list(self, label):
        """
        The function assumes only one object per label! Return list of keypoints, where each keypoint is a list of [x, y, visibility].
            visibility == 0 => not visible
            visibility == 1 => occluded but present
            visibility == 2 => visible
        """
        f = open(label, "r")
        data = [float(val) for val in f.readline().split()]
        f.close()
        # print(f"data: '{data}'\n")
        keypoints = []
        
        for i in range(5, len(data), 3):
            keypoints.append([data[i], data[i+1], data[i+2]])
        # print(f"keypoints: '{keypoints}'\n")
        return keypoints
    
    def get_results(self):
        results = self.model.predict(self.sample.img)
        results = results[0].cpu()
        return results

    def get_2d_distance(self, p1, p2):
        x1, y1 = p1
        x2, y2 = p2
        distance = ((x1 - x2)**2 + (y1 - y2)**2)**0.5
        return distance

    
    
    def get_label_path_from_img_path(self, img_path):
        label_path = img_path.replace('images', 'labels').split('.')[0] + '.txt'
        return label_path

    def get_img_label_pair(self):
            with open(self.data, "r") as f:
                data = yaml.safe_load(f)
    
            root = data["path"]

            img_path = os.path.join(root, 'images', self.img_name)
            label_path = self.get_label_path_from_img_path(img_path)
            id = self.img_name.split('.')[0]
            img_with_label = ImageWithLabel(id=id, img=img_path, label=label_path)
            return img_with_label

    
    def sort_by_id(self, img_paths):
        """
        Sorts the image paths by the ID number in the filename.
        """
        def get_id_from_filename(filename):
            # Assuming the filename format is '123_img.jpg', extract the number
            return int(filename.split('_')[0])

        sorted_img_paths = sorted(img_paths, key=get_id_from_filename)
        return sorted_img_paths

def main(weights, data, img_name, display_legends):
    print()
    evaluator = CustomYoloPoseModelEvaluator(weights=weights, data=data, img_name=img_name, display_legends=display_legends)
    
    evaluator.draw_keypoints()
                
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", help="Path to pretrained starting weights", default="yolo11n-pose.pt",type=str)
    parser.add_argument("--data", help="Path to YAML file that specifies the dataset details", default="data/cable_harness_pose.yaml",type=str)
    parser.add_argument("--img", help="Name of the image file to process, e.g., '13_Color.jpg'.", required=True, type=str)
    parser.add_argument("--display_legends", help="Boolean telling whether to display legends in the output image.", required=False, default=False, type=bool)
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args.weights, args.data, args.img, args.display_legends)