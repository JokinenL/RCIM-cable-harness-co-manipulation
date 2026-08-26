#! /usr/bin/python3
import cv2
from ultralytics import YOLO
import argparse
import yaml
import os
import numpy as np
import matplotlib.pyplot as plt


SAVE_OUTPUT = True
OUTPUT_NAME_PREFIX = "full_skeleton_estimation_"
OUTPUT_NAME_SUUFFIX = ".png"

HARNESS_SKELETON = [
    [0, 1], [1, 2], [2, 5], [3, 4], [4, 5],
    [5, 6], [6, 7], [6, 8], [7, 8], [7, 9], [8, 9], [9, 10]
]

DEFAULT_WEIGHTS = "runs/pose/train/subset_10_total/train2/weights/best.pt"

T1 = 33
T2 = 66

TAU_VALUES_FOR_PREDICTION = [0.25, 0.9] # Only visualizing the ground truth skeleton

KP_RADIUS = 4
PRED_KP_THICKNESS = 2
KP_GT_THICKNESS = -1
KP_GT_COLOR = (0, 0, 255)

# Keypoint ID text properties
KP_ID_COLOR = (255, 255, 255)
KP_ID_FONT_FACE = 2
KP_ID_FONT_SCALE = 0.7
KP_ID_THICKNESS = 1
KP_ID_BACKGROUND_COLOR = (50, 50, 50)
KP_ID_ORG_OFFSET = (5, 5)  # Offset for the text org relative to the keypoint center
KP_ID_BACKGROUND_BORDER_THICKNESS = 2

# Constant origin specifications
BOTTOM_LEFT = 0
BOTTOM_RIGHT = 1
TOP_LEFT = 2
TOP_RIGHT = 3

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

SYMBOLS_PRED = [
           LegendSymbol(color=(0, 255, 0), symbol_type=CIRCLE, circle_radius=KP_RADIUS, thickness=PRED_KP_THICKNESS),
           LegendSymbol(color=(0, 255, 255), symbol_type=CIRCLE, circle_radius=KP_RADIUS, thickness=PRED_KP_THICKNESS),
           LegendSymbol(color=(0, 0, 255), symbol_type=CIRCLE, circle_radius=KP_RADIUS, thickness=PRED_KP_THICKNESS)
          ]
SYMBOLS_GT = [LegendSymbol(color=KP_GT_COLOR, symbol_type=CIRCLE, circle_radius=KP_RADIUS, thickness=KP_GT_THICKNESS)]

LEGEND_TEXTS_PRED = ["d <= T1",
                    "T1 < d <= T2",
                    "d >= T2"]
LEGEND_TEXTS_GT = ["Ground truth"]

class LegendBoxDrawer():
    def __init__(self):
        self.symbols = SYMBOLS_GT
        self.legend_texts = LEGEND_TEXTS_GT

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
        for text in self.legend_texts:
            text_height = cv2.getTextSize(text, LEGEND_FONT_FACE, LEGEND_FONT_SCALE, LEGEND_FONT_THICKNESS)[0][1]
            if text_height > max_text_height:
                max_text_height = text_height
        linespace = LEGEND_LINESPACE_TO_TEXT_HEIGHT_RATIO*max_text_height
        return linespace
    
    def get_legend_box_size(self):
        max_text_width = 0
        box_height = 0 # Initialization
        linespace = self.get_linespace()
        for i, text in enumerate(self.legend_texts):
            if i == 0:
                box_height += LEGEND_BOX_INTERNAL_PADDING # Top padding
                text_height = cv2.getTextSize(text, LEGEND_FONT_FACE, LEGEND_FONT_SCALE, LEGEND_FONT_THICKNESS)[0][1]
                box_height += text_height
            else:
                box_height += linespace
            
            if i == len(self.legend_texts) - 1:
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
        for i, symbol in enumerate(self.symbols):
            if symbol.width > max_symbol_width:
                max_symbol_width = symbol.width
                widest_symbol = symbol
        return widest_symbol.box_to_symbol_offset_x
    
    def get_common_symbol_to_text_offset_x(self):
        max_symbol_to_text_offset = 0
        for i, symbol in enumerate(self.symbols):
            if symbol.symbol_to_text_offset_x > max_symbol_to_text_offset:
                max_symbol_to_text_offset = symbol.symbol_to_text_offset_x
        return max_symbol_to_text_offset

    
    def display_legends(self, img, ground_truth_legend=False):
        self.draw_prediction_legend_background(img)

        ## Drawing the actual legends ##
        x_box, y_box = self.get_legend_box_origin(img) # Top-left origin of the box
        y_text = y_box # Initialization
        linespace = self.get_linespace()
        box_to_symbol_offset_x = self.get_common_box_to_symbol_offset_x()
        symbol_to_text_offset_x = self.get_common_symbol_to_text_offset_x()

        if len(self.symbols) != len(self.legend_texts):
            raise(f"The number of symbols and legend texts need to match! "
                   "Now the lengths are: {len(symbols)} (symbols) and {len(LEGEND_TEXTS)} (legends)")
        
        for i, symbol in enumerate(self.symbols):
            text = self.legend_texts[i]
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
    

class Keypoint():
    def __init__(self, x, y, is_visible):
        self.x = x
        self.y = y
        self.is_visible = is_visible

    def print(self):
        print(f"Keypoint(x={self.x}, y={self.y}, is_visible={self.is_visible})")

class YoloSkeletonDrawer():
    def __init__(self, weights=DEFAULT_WEIGHTS, display_legends=False):
        self.model = YOLO(weights)
        self.display_legends = display_legends
        if self.display_legends:
            self.legend_box_drawer = LegendBoxDrawer()
        self.legend_box_already_drawn = False

    def draw_keypoint_id_label(self, img, kp_pixel, id_str, origin=BOTTOM_LEFT):
        text_size, _ = cv2.getTextSize(id_str, fontFace=KP_ID_FONT_FACE, fontScale=KP_ID_FONT_SCALE, thickness=KP_ID_THICKNESS)
        text_width, text_height = text_size

        if origin == BOTTOM_LEFT:
            label_org = (kp_pixel[0] + KP_ID_ORG_OFFSET[0], kp_pixel[1] - KP_ID_ORG_OFFSET[1])
        elif origin == BOTTOM_RIGHT:
            label_org = (kp_pixel[0] - text_width - KP_ID_ORG_OFFSET[0], kp_pixel[1] - KP_ID_ORG_OFFSET[1])
        elif origin == TOP_LEFT:
            label_org = (kp_pixel[0] + KP_ID_ORG_OFFSET[0], kp_pixel[1] + text_height + KP_ID_ORG_OFFSET[1])
        elif origin == TOP_RIGHT:
            label_org = (kp_pixel[0] - text_width - KP_ID_ORG_OFFSET[0], kp_pixel[1] + text_height + KP_ID_ORG_OFFSET[1])
        else:
            label_org = (kp_pixel[0] + KP_ID_ORG_OFFSET[0], kp_pixel[1] - KP_ID_ORG_OFFSET[1])

        text_background_top_left = (label_org[0] - KP_ID_BACKGROUND_BORDER_THICKNESS, label_org[1] - text_height - KP_ID_BACKGROUND_BORDER_THICKNESS)
        text_background_bottom_right = (label_org[0] + text_width + KP_ID_BACKGROUND_BORDER_THICKNESS, label_org[1] + KP_ID_BACKGROUND_BORDER_THICKNESS)
        cv2.rectangle(img, text_background_top_left, text_background_bottom_right, KP_ID_BACKGROUND_COLOR, -1)
        cv2.putText(img=img, text=id_str, org=label_org, color=KP_ID_COLOR, fontFace=KP_ID_FONT_FACE, fontScale=KP_ID_FONT_SCALE, thickness=KP_ID_THICKNESS)

    def get_cv_img(self, img_path):
        return cv2.imread(img_path)
    

    def get_gt_skeleton_img(self, label_path, img, kp_id_origin_positions=None):
        """
        Docstring for get_gt_skeleton_img
        
        Returns the input image with the ground truth skeleton drawn on it.
        """
        w, h = self.get_img_shape(img)
        keypoints = self.get_yolo_label_data_as_keypoint_list(label_path, w, h)
        return self.draw_skeletons_gt(keypoints, img, kp_id_origin_positions=kp_id_origin_positions)
    
    def get_pred_skeleton_img(self, label_path, img, tau=None, kp_id_origin_positions=None):
        keypoints_pred = self.get_pred_keypoints_as_keypoint_list(img, tau=tau)
        w, h = self.get_img_shape(img)
        keypoints_gt = self.get_yolo_label_data_as_keypoint_list(label_path, w, h)
        return self.draw_skeletons_pred(keypoints_pred, keypoints_gt, img, kp_id_origin_positions=kp_id_origin_positions)
    
    def get_pred_keypoints_as_keypoint_list(self, img, tau=None):
        if tau is None:
            tau = 0.25
        results = self.model.predict(source=img)
        pred_keypoints = results[0].cpu().keypoints.data.numpy()[0] # Assuming only one object detected, otherwise we would need to loop through the results
        w, h = self.get_img_shape(img)
        keypoints = []
        for yolo_kp in pred_keypoints:
            x_pred, y_pred, kp_conf = yolo_kp
            inside_visible_area = (0 <= x_pred <= w) and (0 <= y_pred <= h) and not (x_pred == 0 and y_pred == 0)
            visible_pred = (kp_conf >= tau) and inside_visible_area
            kp = Keypoint(x=x_pred, y=y_pred, is_visible=visible_pred)
            kp.print()
            keypoints.append(kp)
        return keypoints
        
    def draw_skeletons_gt(self, keypoints, img, skeleton=HARNESS_SKELETON, kp_id_origin_positions=None):
        """
        Docstring for draw_skeletons
        
        Draws skeletons on the input image based on the provided keypoints data and skeleton structure.
        """
        if not keypoints: # empty list or None value
            return img
        
        if len(keypoints) < max(max(pair) for pair in skeleton) + 1: # not enough keypoints for the given skeleton
            print(f"[harness_pose_estimation_node] (draw_skeletons) The number of the keypoints do not match the given skeleton structure. "
                f"Check your input arguments!\n"
                f"    number of keypoints: {len(keypoints)}\n"
                f"    assumed minimum number of keypoints: {max(max(pair) for pair in skeleton) + 1}\n")
            return img
        
        # Draw skeleton lines
        for i1, i2 in skeleton:
            kp_1, kp_2 = keypoints[i1], keypoints[i2]
            if not (kp_1.is_visible and kp_2.is_visible):
                continue
            kp_pixel_1 = (int(kp_1.x), int(kp_1.y))
            kp_pixel_2 = (int(kp_2.x), int(kp_2.y))
            cv2.line(img, kp_pixel_1, kp_pixel_2, (0, 255, 0), 2)
                
        # Draw keypoints
        for id, kp in enumerate(keypoints):
            if not kp.is_visible:
                continue
            kp_pixel = (int(kp.x), int(kp.y))
            cv2.circle(img, kp_pixel, KP_RADIUS, KP_GT_COLOR, -1)
            id_str = str(id)
            if kp_id_origin_positions and id < len(kp_id_origin_positions):
                origin = kp_id_origin_positions[id]
            else:
                origin = BOTTOM_LEFT
            self.draw_keypoint_id_label(img, kp_pixel, id_str, origin=origin)

        if self.display_legends:
            img = self.legend_box_drawer.display_legends(img)
            self.legend_box_drawer.symbols = SYMBOLS_PRED
            self.legend_box_drawer.legend_texts = LEGEND_TEXTS_PRED

        return img
    
    def draw_skeletons_pred(self, keypoints_pred, keypoints_gt, img, skeleton=HARNESS_SKELETON, kp_id_origin_positions=None):
        """
        Docstring for draw_skeletons
        
        Draws skeletons on the input image based on the provided keypoints data and skeleton structure.
        """
        for kp_list in [keypoints_pred, keypoints_gt]:
            if not kp_list: # empty list or None value
                return img
            
            if len(kp_list) < max(max(pair) for pair in skeleton) + 1: # not enough keypoints for the given skeleton
                print(f"[harness_pose_estimation_node] (draw_skeletons) The number of the keypoints do not match the given skeleton structure. "
                    f"Check your input arguments!\n"
                    f"    number of keypoints: {len(kp_list)}\n"
                    f"    assumed minimum number of keypoints: {max(max(pair) for pair in skeleton) + 1}\n")
                return img
        
        
        # Draw skeleton lines
        for i1, i2 in skeleton:
            kp_1_pred, kp_2_pred = keypoints_pred[i1], keypoints_pred[i2]
            if not (kp_1_pred.is_visible and kp_2_pred.is_visible):
                continue
            kp_pixel_1_pred = (int(kp_1_pred.x), int(kp_1_pred.y))
            kp_pixel_2_pred = (int(kp_2_pred.x), int(kp_2_pred.y))
            cv2.line(img, kp_pixel_1_pred, kp_pixel_2_pred, (0, 255, 0), 2)
                
        # Draw keypoints
        for id, kp_1_pred in enumerate(keypoints_pred):
            if not kp_1_pred.is_visible:
                continue
            kp_gt = keypoints_gt[id]
            error = self.get_2d_distance((kp_1_pred.x, kp_1_pred.y), (kp_gt.x, kp_gt.y))
            if error <= T1:
                color = (0, 255, 0) # green for good predictions
                thickness = PRED_KP_THICKNESS
            elif error <= T2:
                color = (0, 255, 255) # yellow for moderate predictions
                thickness = PRED_KP_THICKNESS
            else:
                color = (0, 0, 255) # red for bad predictions
                thickness = PRED_KP_THICKNESS

            kp_pixel_pred = (int(kp_1_pred.x), int(kp_1_pred.y))
            cv2.circle(img, kp_pixel_pred, KP_RADIUS, color, thickness)
            id_str = str(id)
            if kp_id_origin_positions and id < len(kp_id_origin_positions):
                origin = kp_id_origin_positions[id]
            else:
                origin = BOTTOM_LEFT
            self.draw_keypoint_id_label(img, kp_pixel_pred, id_str, origin=origin)

        if self.display_legends and not self.legend_box_already_drawn:
            img = self.legend_box_drawer.display_legends(img)
            self.legend_box_already_drawn = True

        return img
    
    def get_2d_distance(self, p1, p2):
        x1, y1 = p1
        x2, y2 = p2
        distance = ((x1 - x2)**2 + (y1 - y2)**2)**0.5
        return distance
    
    def get_yolo_label_data_as_keypoint_list(self, label_path, w, h):
        """
        The function assumes only one object per label! Return list of keypoints, where each keypoint is a Keypoint object.
            visibility == 0 => not visible
            visibility == 1 => occluded but present
            visibility == 2 => visible
        """
        f = open(label_path, "r")
        data = [float(val) for val in f.readline().split()]
        f.close()
        # print(f"data: '{data}'\n")
        keypoints = []
        
        for i in range(5, len(data), 3):
            # keypoints.append([data[i], data[i+1], data[i+2]])
            kp = Keypoint(x=data[i] * w, y=data[i+1] * h, is_visible=data[i+2] > 0)
            kp.print()
            keypoints.append(kp)
        # print(f"keypoints: '{keypoints}'\n")
        return keypoints
    
    def get_img_shape(self, img):
        h, w = img.shape[:2]
        return w, h
    

def main(weights, data, img_name, display_legends):
    print()
    drawer = YoloSkeletonDrawer(weights, display_legends)
    img_path = get_img_path(data, img_name)
    label_path = get_label_path_from_img_path(img_path)
    sample_id = get_sample_id_from_img_name(img_name)
    if SAVE_OUTPUT:
        output_dir = get_output_dir(data)
    else:
        output_dir = None

    # Using bottom left positioning for the keypoint IDs in the output image by dafault
    kp_id_origin_positions = [BOTTOM_LEFT for _ in range(11)]

    # Manually adjusting the keypoint ID positioning for the selected examples presented in the paper soslely for better readability.
    # This is not relevant considering the results per se; feel free to adjust the values below freely or omit the manual adjusting of
    # label positioning altogether.
    if img_name == "74_Color.jpg":
        kp_id_origin_positions[1] = TOP_RIGHT
        kp_id_origin_positions[2] = TOP_RIGHT
        kp_id_origin_positions[5] = BOTTOM_RIGHT  # Keypoint 5 (index 5) will have its ID displayed using bottom right origin for the label, etc.
        kp_id_origin_positions[6] = BOTTOM_RIGHT
        # kp_id_origin_positions[8] = TOP_RIGHT
    elif img_name == "75_Color.jpg":
        kp_id_origin_positions[0] = BOTTOM_RIGHT
        kp_id_origin_positions[1] = BOTTOM_RIGHT
        kp_id_origin_positions[6] = TOP_LEFT
        kp_id_origin_positions[7] = BOTTOM_RIGHT
        kp_id_origin_positions[8] = TOP_RIGHT
        kp_id_origin_positions[9] = TOP_RIGHT
        kp_id_origin_positions[10] = TOP_RIGHT
    elif img_name == "98_Color.jpg":
        kp_id_origin_positions[0] = BOTTOM_RIGHT
        kp_id_origin_positions[1] = TOP_LEFT
        kp_id_origin_positions[2] = BOTTOM_RIGHT # Better for the ground truth
        # kp_id_origin_positions[2] = BOTTOM_LEFT # Better for the predictions
        kp_id_origin_positions[5] = BOTTOM_RIGHT
        kp_id_origin_positions[7] = TOP_RIGHT
        kp_id_origin_positions[8] = TOP_RIGHT
    elif img_name == "95_Color.jpg":
        kp_id_origin_positions[0] = BOTTOM_RIGHT
        kp_id_origin_positions[1] = BOTTOM_RIGHT
        kp_id_origin_positions[5] = BOTTOM_RIGHT
        kp_id_origin_positions[7] = TOP_LEFT
        kp_id_origin_positions[8] = TOP_LEFT
        kp_id_origin_positions[9] = TOP_LEFT
        kp_id_origin_positions[10] = BOTTOM_RIGHT

    cv_img = drawer.get_cv_img(img_path)
    img_gt = drawer.get_gt_skeleton_img(label_path, cv_img.copy(), kp_id_origin_positions=kp_id_origin_positions)
    for tau in TAU_VALUES_FOR_PREDICTION:
        print(f"Drawing predicted skeleton with tau={tau}...")
        img_pred = drawer.get_pred_skeleton_img(label_path, cv_img.copy(), tau=tau, kp_id_origin_positions=kp_id_origin_positions)
        if SAVE_OUTPUT:
            # Produces paths like "<path_to_output_directory>/full_skeleton_estimation_74_Color_pred_tau_0.25.png"
            output_path = os.path.join(output_dir, f"{OUTPUT_NAME_PREFIX}{sample_id}_pred_tau_{tau}{OUTPUT_NAME_SUUFFIX}")
            print(f"Saving predicted output with tau = {tau} to '{output_path}'.")
            cv2.imwrite(output_path, img_pred)
        cv2.imshow(f"Skeleton Visualization - Prediction (tau={tau})", img_pred)
    if SAVE_OUTPUT:
        # Produces paths like "<path_to_output_directory>/full_skeleton_estimation_74_Color_gt.png"
        output_path = os.path.join(output_dir, f"{OUTPUT_NAME_PREFIX}{sample_id}_gt{OUTPUT_NAME_SUUFFIX}")
        print(f"Saving gt output to '{output_path}'.")
        cv2.imwrite(output_path, img_gt)
    cv2.imshow("Skeleton Visualization - Ground Truth", img_gt)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", help="Path to pretrained starting weights", default="yolo11n-pose.pt",type=str)
    parser.add_argument("--data", help="Path to YAML file that specifies the dataset details", default="data/cable_harness_pose.yaml",type=str)
    parser.add_argument("--img", help="Name of the image file to process, e.g., '13_Color.jpg'.", required=True, type=str)
    parser.add_argument("--display_legends", help="Boolean telling whether to display legends in the output image.", required=False, default=False, type=bool)
    args = parser.parse_args()
    return args

def get_label_path_from_img_path(img_path):
        label_path = img_path.replace('images', 'labels').split('.')[0] + '.txt'
        return label_path

def get_img_name_from_path(img_path):
    return os.path.basename(img_path)

def get_sample_id_from_img_name(img_name):
    sample_id = img_name.split('.')[0]
    return sample_id

def get_img_path(data, img_name):
    with open(data, "r") as f:
        data = yaml.safe_load(f)

    root = data["path"]

    img_path = os.path.join(root, 'images', img_name)
    return img_path

def get_output_dir(data):
    with open(data, "r") as f:
            data = yaml.safe_load(f)
    
    output_dir = data["output_dir"]
    return output_dir

if __name__ == "__main__":
    args = parse_args()
    main(args.weights, args.data, args.img, args.display_legends)