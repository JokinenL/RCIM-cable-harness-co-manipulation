from custom_msgs.msg import(
    DetectionWithKeypoints,
    Keypoint,
)
from cv_bridge import CvBridge
from ultralytics import YOLO
from utilities_common import CoordinateComputationClient
from utilities_common.constants import(
    ST_CAM_ID,
)
import rospy
import numpy as np
import cv2
import rospkg
import os

MODEL_PATH_RELATIVE = "models/yolo11n-pose.pt"
SWITCH_TRACKED_PERSON_BUFFER_SIZE = 10 # Number of consecutive frames that the new person needs to be detected as the closest one before switching the user track ID to that person.


class HumanKeypointDetector:
    """
    Docstring for HumanKeypointDetector

    This class implements the keypoint detection at the low level. This is imported as a helper class in the GestureDetector
    and HumanFrameCalibrator classes, which are then used in the human pose estimation node which is responsible of handling the
    complete pose estimation scheme on high level. The keypoints are detected using a YOLO-based pose estimation model. The operator
    is assumed to be the closest person to the camera, and the keypoints of that person are returned. The class also includes
    a mechanism to maintain tracking of the same person across frames, even if another person appears closer to the camera for
    a short period of time.
    """
    def __init__(self, conf_thresh=0.25):
        self.bridge = CvBridge()
        model_path = self.get_path(pkg_name="computer_vision", item_path_relative=MODEL_PATH_RELATIVE)
        self.model = YOLO(model_path)
        self.coordinate_computation_client = CoordinateComputationClient()
        self.user_track_id = None
        self.conf_thresh = conf_thresh
        self.switch_tracked_person_buffer = {} # {<person_id>: <number of consecutive frames that this person has been detected as the closest one>}

    def get_path(self, pkg_name, item_path_relative):
        rospack = rospkg.RosPack()
        pkg_path = rospack.get_path(pkg_name)
        item_path_absolute = os.path.join(pkg_path, item_path_relative)
        return item_path_absolute

    def get_operator_keypoints(self, img_msg):
        """
        Docstring for get_operator_keypoints
        
        Returns the keypoints of the operator detected in the image message. The operator is assumed to be the closest person to the camera
        (i.e., the one appearing largest in the image).

        :param img_msg: 
            Description: ROS Image message containing the image data
            Type: sensor_msgs.msg.Image

        :return detection:
            Description: DetectionWithKeypoints message containing the detected keypoints and related information
            Type: custom_msgs.msg.DetectionWithKeypoints
        """

        # Convert ROS image to OpenCV format
        cv_image = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        # Run pose prediction
        results = self.model.track(source=cv_image, persist=True, verbose=False, conf=self.conf_thresh)
        results = results[0].cpu()
        boxes = results.boxes
        keypoints_arrays = results.keypoints.data.numpy()
        detection = DetectionWithKeypoints()
        
        i = self.find_id_of_detection_with_user(boxes=boxes, keypoint_arrays=keypoints_arrays)

        if i is not None:
            class_id = int(boxes.cls.numpy()[i])
            detection.class_id = class_id
            detection.class_name = results.names[class_id]
            detection.confidence = boxes.conf.numpy()[i]
            detection.bbox = boxes.xywh.numpy()[i]
            keypoints = results.keypoints.data.numpy()[i]

            for j in range(len(keypoints)):
                kp = Keypoint()
                if keypoints[j][0] == 0 and keypoints[j][1] == 0:
                    kp.is_visible = False
                else:
                    kp.is_visible = True
                    kp.x = keypoints[j][0]
                    kp.y = keypoints[j][1]
                    kp.confidence = keypoints[j][2]
                detection.keypoints.append(kp)

        return detection
    
    def get_user_id_to_track(self, boxes, keypoint_arrays):
        closest_person_id = None
        dist_of_closest_person = None
        currently_tracked_user_visible = False
        for detection_id in range(len(boxes.cls.numpy())):
            person_id = int(boxes.id.numpy()[detection_id])
            if self.user_track_id == person_id:
                currently_tracked_user_visible = True
            keypoints = keypoint_arrays[detection_id]
            dist = self.get_dist_of_detected_person(keypoints) # distance of the detected person from the camera
            if dist is None: # no keypoints were detected
                continue
            if dist_of_closest_person is None or dist < dist_of_closest_person:
                dist_of_closest_person = dist
                closest_person_id = person_id

        if closest_person_id is None: # if no person was detected
            self.switch_tracked_person_buffer.clear()
            self.user_track_id = None
            return self.user_track_id
        
        if self.user_track_id is None or currently_tracked_user_visible == False:
            self.user_track_id = closest_person_id
            self.switch_tracked_person_buffer.clear()
        elif closest_person_id != self.user_track_id:
            if closest_person_id in self.switch_tracked_person_buffer:
                self.switch_tracked_person_buffer[closest_person_id] += 1
                if self.switch_tracked_person_buffer[closest_person_id] >= SWITCH_TRACKED_PERSON_BUFFER_SIZE:
                    self.user_track_id = closest_person_id
                    self.switch_tracked_person_buffer.clear()
            else:
                self.switch_tracked_person_buffer.clear()
                self.switch_tracked_person_buffer[closest_person_id] = 1
        return self.user_track_id

    def find_id_of_detection_with_user(self, boxes, keypoint_arrays):
        if not boxes.is_track:
            return None
        
        user_id_to_track = self.get_user_id_to_track(boxes, keypoint_arrays)
        if user_id_to_track is None: # if no person was detected
            return None
        for detection_id in range(len(boxes.cls.numpy())):
                person_id = int(boxes.id.numpy()[detection_id])
                if person_id == user_id_to_track:
                    return detection_id
        return None
        
    def get_dist_of_detected_person(self, keypoints, method="mean"):
        distances = []
        for kp_yolo in keypoints:
            # kp_yolo is in yolo format NOT in custom_msgs/Keypoint format
            pixel = (kp_yolo[0], kp_yolo[1])
            if pixel[0] == 0 and pixel[1] == 0:
                # Invisible keypoint
                continue
            point_CF = self.coordinate_computation_client.from_pixel_to_3D_point_in_CF(pixel, ST_CAM_ID) # 3D point in camera frame
            if point_CF is None: # When valid converison cannot be made (e.g., when missing the depth map value of the pixel)
                continue
            origin_CF = np.zeros(3) # Origin of the camera frame
            dist = self.get_distance_3d(origin_CF, point_CF)
            distances.append(dist)
        if method == "mean":
            return np.mean(distances)
        elif method == "median":
            return np.median(distances)
        else:
            rospy.logerr(f"[human_keypoint_detector] (get_dist_of_detected_person) Invalid value '{method}' for the input argument 'method'. Valid values are 'mean' and 'median'.\n")
        

        
    def draw_skeletons(self, image, keypoints, skeleton):
        """
        Docstring for draw_skeletons

        Draws human skeletons on the provided image based on detected keypoints (which correspond human joints). I.e.,
        lines are drawn between connected joints (such as left elbow and left shoulder) as defined by the skeleton
        structure.

        :param image:
            Description: Image on which to draw the skeletons.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8

        :param keypoints:
            Description: List of the detected keypoints of the human operator in predefined order.
            Type: list of custom_msgs/DetectionWithKeypoints, length = 17

        :param skeleton:
            Description: Skeleton structure defining connections between keypoints.
            Type: list of lists, where each inner list contains two integers representing connected keypoint indices

        :return image:
            Description: Image with drawn skeletons.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8
        """
        if not keypoints:
            return image

        if len(keypoints) < max(max(pair) for pair in skeleton) + 1:
            print("Not enough keypoints to draw the defined skeleton.")
            return image
        # Draw skeleton lines
        for i1, i2 in skeleton:
            kp1, kp2 = keypoints[i1], keypoints[i2]
            if kp1.is_visible and kp2.is_visible:
                pt1 = (int(kp1.x), int(kp1.y))
                pt2 = (int(kp2.x), int(kp2.y))
                cv2.line(image, pt1, pt2, (0, 255, 0), 2)

        # Draw keypoints
        for idx, kp in enumerate(keypoints):
            if kp.is_visible:
                pt = (int(kp.x), int(kp.y))
                color = (0, 0, 255)
                cv2.circle(image, pt, 4, color, -1)
                idx_str = str(idx)
                text_color = (255, 0, 0)
                cv2.putText(img=image, text=idx_str, org=pt, color=text_color, fontFace=1, fontScale=1, thickness=1)              

        return image
    
    def get_distance_3d(self, p1, p2):
        """
        Docstring for get_distance_3d
        
        Computes the Euclidean distance between two 3D points.

        :param p1:
            Description: First 3D point.
            Type: numpy.ndarray of shape (3,), dtype=float

        :param p2:
            Description: Second 3D point.
            Type: numpy.ndarray of shape (3,), dtype=float

        :return distance:
            Description: Euclidean distance between the two points.
            Type: float
        """
        vec_p2_to_p1 = p2 - p1
        x, y, z = vec_p2_to_p1
        distance = np.sqrt(x**2 + y**2 + z**2)
        return distance