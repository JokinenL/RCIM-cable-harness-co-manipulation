#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO
from custom_msgs.msg import Keypoint, DetectionWithKeypoints
import cv2
from utilities_common.constants import(
    EE_IMAGE_TOPIC,
    CABLE_HARNESS_ID
)
import rospkg
import os
import traceback


from utilities_common.constants import HARNESS_SKELETON

KP_CONF_THRESH = 0.9
OBJ_CONF_THRESH = 0.5
MODEL_PATH_RELATIVE = "models/harness_subset_10_total_best.pt"

class HarnessPoseEstimator:
    """
    Docstring for HarnessPoseEstimator

    This class implements a ROS node for harness pose estimation using a YOLO model. It subscribes to an image topic, processes
    the images to detect keypoints, and publishes the detected poses and images with drawn skeletons.
    """
    def __init__(self):
        rospy.init_node("harness_pose_estimation_node")

        # Load model
        model_path = self.get_path(pkg_name="computer_vision", item_path_relative=MODEL_PATH_RELATIVE)
        self.model = YOLO(model_path)  # pose model

        # Set up image subscriber
        self.image_sub = rospy.Subscriber(EE_IMAGE_TOPIC, Image, self.image_callback, queue_size=1, buff_size=2**24)
        self.detection_pub = rospy.Publisher("/harness_pose_estimation/keypoints_2D", DetectionWithKeypoints, queue_size=1)
        self.image_pub = rospy.Publisher("/harness_pose_estimation/image_with_detections", Image, queue_size=10)
        self.bridge = CvBridge()
        rospy.loginfo("Harness pose estimator node initialized.")
    
    def get_path(self, pkg_name, item_path_relative):
        rospack = rospkg.RosPack()
        pkg_path = rospack.get_path(pkg_name)
        item_path_absolute = os.path.join(pkg_path, item_path_relative)
        return item_path_absolute

    
    def draw_skeletons(self, image, keypoints, skeleton):
        """
        Docstring for draw_skeletons
        
        Draws skeletons on the input image based on the provided keypoints data and skeleton structure.

        :param image:
            Description: Input image on which to draw the skeletons.
            Type: numpy.ndarray

        :param keypoints_data:
            Description: Keypoints data containing the coordinates of detected keypoints.
            Type: ultralytics.yolo.engine.results.Keypoints

        :param skeleton:
            Description: Skeleton structure defining the connections between keypoints.
            Type: list of lists of int (lists of pairs of keypoint indices for every two keypoints to be connected with a line)
        """
        if not keypoints: # empty list or None value
            return image
        
        if len(keypoints) < max(max(pair) for pair in skeleton) + 1: # not enough keypoints for the given skeleton
            rospy.logerr(f"[harness_pose_estimation_node] (draw_skeletons) The number of the keypoints do not match the given skeleton structure. "
                         f"Check your input arguments!\n"
                         f"    number of keypoints: {len(keypoints)}\n"
                         f"    assumed minimum number of keypoints: {max(max(pair) for pair in skeleton) + 1}\n")
            return image
        
        # Draw skeleton lines
        for i1, i2 in skeleton:
            kp_1, kp_2 = keypoints[i1], keypoints[i2]
            if not (kp_1.is_visible and kp_2.is_visible):
                continue
            kp_pixel_1 = (int(kp_1.x), int(kp_1.y))
            kp_pixel_2 = (int(kp_2.x), int(kp_2.y))
            cv2.line(image, kp_pixel_1, kp_pixel_2, (0, 255, 0), 2)
                
        # Draw keypoints
        for id, kp in enumerate(keypoints):
            if not kp.is_visible:
                continue
            kp_pixel = (int(kp.x), int(kp.y))
            color = (0, 0, 255)
            cv2.circle(image, kp_pixel, 4, color, -1)
            id_str = str(id)
            text_color = (255, 0, 0)
            cv2.putText(img=image, text=id_str, org=kp_pixel, color=text_color, fontFace=1, fontScale=1, thickness=1)

        return image


    def image_callback(self, img_msg):
        """
        Docstring for image_callback
        
        Callback function for processing incoming images. It performs pose estimation using the YOLO model,
        draws skeletons on the images (via draw_skeletons method), and publishes the detected keypoints (as custom_msgs/PoseDetection)
        and images with drawn skeletons (as sensor_msgs/Image).

        :param msg:
            Description: Incoming image message.
            Type: sensor_msgs/Image
        """
        try:
            # Convert ROS image to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
            # print(cv_image.shape)

            # Run pose prediction
            results = self.model.predict(source=cv_image, verbose=False)
            results = results[0].cpu()
            # print(f"\nkeypoints:\n{results.keypoints}")
            detection = DetectionWithKeypoints()
            boxes = results.boxes
            i = self.get_detection_id_with_best_confidence(boxes=boxes, target_class_id=CABLE_HARNESS_ID)
            if i is None: # harness not detected, or best detection did not exceed the confidence thershold
                # Given that the cable harness id is 0 which also happens to be the initial value of int-type id in the detection message
                # a separate 'is_empty' parameter is used to detect empty detection messages unambiguosly in the receiving end of the message
                detection.is_empty = True
                self.detection_pub.publish(detection)
                self.image_pub.publish(img_msg) # input image with no skeleton structure drawed on it
                return
            
            class_id = int(boxes.cls.numpy()[i])  
            detection.class_id = class_id
            detection.class_name = results.names[class_id]
            detection.confidence = boxes.conf.numpy()[i]
            detection.bbox = boxes.xywh.numpy()[i]
            keypoints = results.keypoints.data.numpy()[i] # YOLO-format keypoints

            for j in range(len(keypoints)):
                kp = Keypoint() # custom_msgs/Keypoint-format keypoint (not the same as YOLO format)
                if (keypoints[j][0] == 0 and keypoints[j][1] == 0
                    or keypoints[j][2] < KP_CONF_THRESH):
                    kp.is_visible = False
                else:
                    kp.is_visible = True
                    kp.x = keypoints[j][0]
                    kp.y = keypoints[j][1]
                    kp.confidence = keypoints[j][2]
                detection.keypoints.append(kp)

            # Drawing skeleton to the image being published
            frame = cv_image.copy()
            skeleton_frame = self.draw_skeletons(image=frame, keypoints=detection.keypoints, skeleton=HARNESS_SKELETON)
            img_out = self.bridge.cv2_to_imgmsg(cvim=skeleton_frame, encoding='bgr8')
            self.image_pub.publish(img_out)

            self.detection_pub.publish(detection)            
                
        except Exception as e:
            rospy.logerr(f"[harness_pose_estimation_node] (image_callback) Error processing image: '{e}'."
                             f"\n----------\n{traceback.format_exc()}----------\n")

    def get_detection_id_with_best_confidence(self, boxes, target_class_id, conf_thresh=OBJ_CONF_THRESH):
        best = None
        best_id = None
        for i in range(len(boxes.cls.numpy())):
            class_id = int(boxes.cls.numpy()[i])
            if class_id != target_class_id:
                continue 
            conf = boxes.conf.numpy()[i]
            if conf < conf_thresh:
                continue
            if best is None or conf > best:
                best = conf
                best_id = i
        return best_id



    def run(self):
        rospy.spin()

if __name__ == '__main__':
    try:
        HarnessPoseEstimator().run()
    except rospy.ROSInterruptException:
        pass