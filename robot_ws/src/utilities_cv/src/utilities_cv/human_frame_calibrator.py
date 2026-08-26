from collections import deque
from custom_msgs.msg import CalibrateHumanFrameFeedback
from cv_bridge import CvBridge
from utilities_common import CoordinateComputationClient
import numpy as np
from utilities_common.constants import ST_CAM_ID
from utilities_cv import HumanKeypointDetector
import cv2
import rospy
# Keypoint IDs and human skeleton structure (defining the connections between keypoints for drawing the skeleton)
from utilities_common.constants import (
    NOSE,
    LEFT_EYE,
    RIGHT_EYE,
    LEFT_EAR,
    RIGHT_EAR,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
    HUMAN_SKELETON,
)

# Process phases
NO_PERSON_DETECTED = -1
IDLE = 0
WAITING_FOR_THE_INITIAL_TURN = 1
FACING_CAMERA_1 = 2
TURNING_LEFT = 3
FACING_LEFT = 4
TURNING_BACK_TO_CAMERA_1 = 5
FACING_CAMERA_2 = 6
TURNING_RIGHT = 7
FACING_RIGHT = 8
TURNING_BACK_TO_CAMERA_2 = 9
CALIBRATION_FINISHED = 10
# Time to hold each pose (in seconds)
SETTLING_TIME = 5.0

# Threshold factors (for determining if the user is facing the camera or turned to the side)
FACING_CAMERA_THRESHOLD_FACTOR = 0.9
FACING_SIDEWAYS_THRESHOLD_FACTOR = 0.33

# Buffer size for outlier filtering
OUTLIER_FILTER_BUFFER_SIZE = 20
FILTERING_METHOD = 'median'  # Options: 'mean', 'median'
VALID_FILTERING_METHODS = ['mean', 'median']

# Time to wait before instructing the user to face the camera when first starting the calibration
# (the instruction is skipped if the user is already facing the camera)
INITIAL_WAITING_TIME = 5.0
REPEAT_INSTRUCTIONS_INTERVAL = 10.0

# Threshold for consecutive frames with no detected person before triggering the no-person-detected phase
EMPTY_DETECTIONS_THRESHOLD = 25

# Helper class for gaining robusteness against outlier values in the stream of shoulder width measurements
class OutlierFilter:
    def __init__(self, buffer_size=10, method='mean'):
        if method not in VALID_FILTERING_METHODS:
            raise ValueError(f"Invalid filtering method: {method}. Valid methods are: {VALID_FILTERING_METHODS}")
        self.buffer = deque(maxlen=buffer_size)
        self.method = method

    def reset(self):
        self.buffer.clear()

    def get_filtered_value(self):
        if not self.buffer:
            return 0.0
        
        if self.method == 'mean':
            return np.mean(self.buffer)
        elif self.method == 'median':
            return np.median(self.buffer)
        else:
            print(f"Warning: Unknown filtering method: {self.method}. Returning 0.0 as filtered value.\n")
            return 0.0
    
    def add_to_buffer(self, value):
        self.buffer.append(value)


class HumanFrameCalibrator:
    """
    Docstring for HumanFrameCalibrator
    
    This class implements the calibration of user-specific body dimensions (currently, only the shoulder width but the calibration
    process could be easily extended to other body dimensions in the future if needed). The calibration process is structured in several
    phases, where the user turns to different orientations (facing the camera, turned left, turned right) in front of the camera to allow
    the system to gain a comprehensive understanding of the user's true body dimensions given that raw measurments from different angles can vary
    significantly. The class provides feedback messages to guide the user through the calibration process and also implements some helper methods
    for displaying information on the camera feed.
    """
    def __init__(self, conf_thresh=0.25):
        self.keypoint_detector = HumanKeypointDetector(conf_thresh=conf_thresh)
        self.bridge = CvBridge()
        self.coordinate_computation_client = CoordinateComputationClient()
        self.set_phase(IDLE)
        self.max_shoulder_width = 0.0
        self.filter = OutlierFilter(buffer_size=OUTLIER_FILTER_BUFFER_SIZE, method=FILTERING_METHOD)
        self.empty_detection_count = 0

    def reset(self):
        self.set_phase(IDLE)
        self.max_shoulder_width = 0.0
        self.empty_detection_count = 0
        self.filter.reset()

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
    
    def display_shoulder_width(self, img, shoulder_width):
        """
        Docstring for display_shoulder_width

        :param img:
            Description: Image where to display the shoulder width.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8

        :param shoulder_width:
            Description: Shoulder width to display.
            Type: float

        :return img_out:
            Description: Image with displayed shoulder width.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8
        """
        img_out = img.copy()
        text = f"Shoulder width: {shoulder_width:.2f} m"
        org = (10, 30)
        font_face = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        color = (255, 0, 0)
        thickness = 2
        cv2.putText(img=img_out, text=text, org=org, fontFace=font_face, fontScale=font_scale, color=color, thickness=thickness)
        return img_out
    
    def display_max_shoulder_width(self, img):
        """
        Docstring for display_max_shoulder_width

        :param img:
            Description: Image where to display the maximum shoulder width.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8

        :return img_out:
            Description: Image with displayed maximum shoulder width.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8
        """
        img_out = img.copy()
        text = f"Max shoulder width: {self.max_shoulder_width:.2f} m"
        org = (10, 60)
        font_face = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        color = (0, 0, 255)
        thickness = 2
        cv2.putText(img=img_out, text=text, org=org, fontFace=font_face, fontScale=font_scale, color=color, thickness=thickness)
        return img_out
    
    def display_instructions(self, img, text):
        """
        Docstring for display_instructions

        :param img:
            Description: Image where to display the instructions.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8

        :param text:
            Description: Instruction text to display.
            Type: str

        :return img_out:
            Description: Image with displayed instructions.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8
        """
        img_out = img.copy()
        org = (10, img.shape[0] - 20)
        font_face = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        color = (0, 255, 255)
        thickness = 2
        cv2.putText(img=img_out, text=text, org=org, fontFace=font_face, fontScale=font_scale, color=color, thickness=thickness)
        return img_out

    def get_CF_point(self, keypoints, kp_id):
        """
        Docstring for get_CF_point

        Computes the 3D coordinates of a given keypoint in the camera frame (CF).
        
        :param keypoints:
            Description: List of detected keypoints.
            Type: list of custom_msgs/Keypoint, length = 17

        :param kp_id:
            Description: ID of the keypoint to retrieve.
            Type: int

        :return point_CF:
            Description: 3D point in camera frame corresponding to the keypoint.
            Type: numpy.ndarray of shape (3,), dtype=float or None if the keypoint is not visible or the 3D point cannot be computed for some other reason.
        """
        if kp_id >= len(keypoints):
            return None
        kp = keypoints[kp_id]
        if not kp.is_visible:
            return None
        point_CF = self.coordinate_computation_client.from_pixel_to_3D_point_in_CF((kp.x, kp.y), ST_CAM_ID)
        if point_CF is None:
            return None
        return point_CF
    
    def facing_camera(self, keypoints):

        shoulder_width = self.get_filtered_shoulder_width(keypoints)
        if shoulder_width < self.max_shoulder_width*FACING_CAMERA_THRESHOLD_FACTOR:
            return False
        left_ear_CF = self.get_CF_point(keypoints, LEFT_EAR)
        right_ear_CF = self.get_CF_point(keypoints, RIGHT_EAR)
        left_eye_CF = self.get_CF_point(keypoints, LEFT_EYE)
        right_eye_CF = self.get_CF_point(keypoints, RIGHT_EYE)
        nose_CF = self.get_CF_point(keypoints, NOSE)
        if left_ear_CF is None or right_ear_CF is None or left_eye_CF is None or right_eye_CF is None or nose_CF is None:
            return False
        return True
    
    def facing_left(self, keypoints):
        shoulder_width = self.get_filtered_shoulder_width(keypoints)
        if shoulder_width > self.max_shoulder_width*FACING_SIDEWAYS_THRESHOLD_FACTOR:
            return False
        left_ear_CF = self.get_CF_point(keypoints, LEFT_EAR)
        right_ear_CF = self.get_CF_point(keypoints, RIGHT_EAR)
        if left_ear_CF is not None:
            return False
        if right_ear_CF is None:
            return False
        return True
    
    def facing_right(self, keypoints):
        shoulder_width = self.get_filtered_shoulder_width(keypoints)
        if shoulder_width > self.max_shoulder_width*FACING_SIDEWAYS_THRESHOLD_FACTOR:
            return False
        left_ear_CF = self.get_CF_point(keypoints, LEFT_EAR)
        right_ear_CF = self.get_CF_point(keypoints, RIGHT_EAR)
        if right_ear_CF is not None:
            return False
        if left_ear_CF is None:
            return False
        return True
    
    def get_raw_shoulder_width(self, keypoints):
        left_shld_CF = self.get_CF_point(keypoints, LEFT_SHOULDER)
        right_shld_CF = self.get_CF_point(keypoints, RIGHT_SHOULDER)
        if left_shld_CF is None or right_shld_CF is None:
            return 0.0
        shoulder_width = self.get_distance_3d(left_shld_CF, right_shld_CF)
        return shoulder_width
    
    def get_filtered_shoulder_width(self, keypoints):
        shoulder_width = self.get_raw_shoulder_width(keypoints)
        self.filter.add_to_buffer(shoulder_width)
        filtered_shoulder_width = self.filter.get_filtered_value()
        return filtered_shoulder_width
    
    def format_feedback_message(self, user_instructions=""):
        feedback = CalibrateHumanFrameFeedback()
        feedback.user_instructions = user_instructions
        return feedback

    def set_phase(self, phase_id):
        self.phase = phase_id
        self.phase_starting_time = rospy.get_time()
    
    def process_frame(self, img_msg):

        done = False
        feedback = None
        img_out = img_msg
        shoulder_width = 0.0

        keypoint_detection = self.keypoint_detector.get_operator_keypoints(img_msg)
        keypoints = keypoint_detection.keypoints
        if not keypoints and self.phase != NO_PERSON_DETECTED: # Empty detection
            self.empty_detection_count += 1
            if self.empty_detection_count >= EMPTY_DETECTIONS_THRESHOLD:
                feedback = self.format_feedback_message(user_instructions="No person detected. Please ensure that you are visible to the camera.")
                self.set_phase(NO_PERSON_DETECTED)
                cv_img = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
                cv_img = self.display_instructions(cv_img, "No person detected. Please step into view.")
                img_out = self.bridge.cv2_to_imgmsg(cvim=cv_img, encoding='bgr8')
                return img_out, done, feedback, shoulder_width
        else:
            self.empty_detection_count = 0

        shoulder_width = self.get_filtered_shoulder_width(keypoints)
        cv_img = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        cv_img = self.keypoint_detector.draw_skeletons(image=cv_img, keypoints=keypoints, skeleton=HUMAN_SKELETON)
        
        # Comment/uncomment the following lines to display the shoulder width and the maximum shoulder width on the camera feed
        # cv_img = self.display_shoulder_width(cv_img, shoulder_width)
        # cv_img = self.display_max_shoulder_width(cv_img)
        

        if self.phase == IDLE:
            if self.facing_camera(keypoints):
                feedback = self.format_feedback_message(user_instructions="Keep facing the camera")
                self.set_phase(FACING_CAMERA_1)
            else:
                elapsed_time = rospy.get_time() - self.phase_starting_time
                if elapsed_time >= INITIAL_WAITING_TIME:
                    feedback = self.format_feedback_message(user_instructions="Start the calibration process by facing the camera")
                    self.set_phase(WAITING_FOR_THE_INITIAL_TURN)
                cv_img = self.display_instructions(cv_img, "Start the calibration process by facing the camera")

        elif self.phase == CALIBRATION_FINISHED:
            cv_img = self.display_instructions(cv_img, "Calibration finished. Please wait for a few seconds...")
            if rospy.get_time() - self.phase_starting_time >= SETTLING_TIME:
                done = True
        
        elif self.phase == NO_PERSON_DETECTED:
            if keypoints:
                self.set_phase(IDLE)
            else:
                cv_img = self.display_instructions(cv_img, "No person detected. Please step into view.")
                elapsed_time = rospy.get_time() - self.phase_starting_time
                if elapsed_time >= REPEAT_INSTRUCTIONS_INTERVAL:
                    feedback = self.format_feedback_message(user_instructions="No person detected. Please ensure that you are visible to the camera.")
                    self.phase_starting_time = rospy.get_time()

        else:
            if shoulder_width > self.max_shoulder_width:
                self.max_shoulder_width = shoulder_width

            if self.phase == WAITING_FOR_THE_INITIAL_TURN:        
                if self.facing_camera(keypoints):
                    feedback = self.format_feedback_message(user_instructions="Keep facing the camera")
                    self.set_phase(FACING_CAMERA_1)
                else:
                    cv_img = self.display_instructions(cv_img, "Start the calibration process by facing the camera")
                    elapsed_time = rospy.get_time() - self.phase_starting_time
                    if elapsed_time >= REPEAT_INSTRUCTIONS_INTERVAL:
                        feedback = self.format_feedback_message(user_instructions="Please face the camera such that your face and both shoulders are completely visible")
                        self.phase_starting_time = rospy.get_time()

            elif self.phase == FACING_CAMERA_1:
                cv_img = self.display_instructions(cv_img, "Keep facing the camera")
                if rospy.get_time() - self.phase_starting_time >= SETTLING_TIME:
                    feedback = self.format_feedback_message(user_instructions="Turn left")
                    self.set_phase(TURNING_LEFT)

            elif self.phase == TURNING_LEFT:
                if self.facing_left(keypoints):
                    feedback = self.format_feedback_message(user_instructions="Keep facing left")
                    self.set_phase(FACING_LEFT)
                else:
                    cv_img = self.display_instructions(cv_img, "Turn left")
                    elapsed_time = rospy.get_time() - self.phase_starting_time
                    if elapsed_time >= REPEAT_INSTRUCTIONS_INTERVAL:
                        feedback = self.format_feedback_message(user_instructions="Please turn left such that your right side faces the camera")
                        self.phase_starting_time = rospy.get_time()

            elif self.phase == FACING_LEFT:
                if rospy.get_time() - self.phase_starting_time >= SETTLING_TIME:
                    feedback = self.format_feedback_message(user_instructions="Turn back towards the camera")
                    self.set_phase(TURNING_BACK_TO_CAMERA_1)
                else:
                    cv_img = self.display_instructions(cv_img, "Keep facing left")
            
            elif self.phase == TURNING_BACK_TO_CAMERA_1:
                if self.facing_camera(keypoints):
                    feedback = self.format_feedback_message(user_instructions="Keep facing the camera")
                    self.set_phase(FACING_CAMERA_2)
                else:
                    cv_img = self.display_instructions(cv_img, "Turn back towards the camera")
                    elapsed_time = rospy.get_time() - self.phase_starting_time
                    if elapsed_time >= REPEAT_INSTRUCTIONS_INTERVAL:
                        feedback = self.format_feedback_message(user_instructions="Please turn back towards the camera such that your face and both shoulders are completely visible")
                        self.phase_starting_time = rospy.get_time()
                
            elif self.phase == FACING_CAMERA_2:
                if rospy.get_time() - self.phase_starting_time >= SETTLING_TIME:
                    feedback = self.format_feedback_message(user_instructions="Turn right")
                    self.set_phase(TURNING_RIGHT)
                else:
                    cv_img = self.display_instructions(cv_img, "Keep facing the camera")

            elif self.phase == TURNING_RIGHT:
                if self.facing_right(keypoints):
                    feedback = self.format_feedback_message(user_instructions="Keep facing right")
                    self.set_phase(FACING_RIGHT)
                else:
                    cv_img = self.display_instructions(cv_img, "Turn right")
                    elapsed_time = rospy.get_time() - self.phase_starting_time
                    if elapsed_time >= REPEAT_INSTRUCTIONS_INTERVAL:
                        feedback = self.format_feedback_message(user_instructions="Please turn right such that your left side faces the camera")
                        self.phase_starting_time = rospy.get_time()
                
            elif self.phase == FACING_RIGHT:
                if rospy.get_time() - self.phase_starting_time >= SETTLING_TIME:
                    feedback = self.format_feedback_message(user_instructions="Turn back towards the camera")
                    self.set_phase(TURNING_BACK_TO_CAMERA_2)
                else:
                    cv_img = self.display_instructions(cv_img, "Keep facing right")

            elif self.phase == TURNING_BACK_TO_CAMERA_2:
                
                if self.facing_camera(keypoints):
                    feedback = self.format_feedback_message(user_instructions="Calibration finished. Please wait for a few seconds...")
                    self.set_phase(CALIBRATION_FINISHED)
                else:
                    cv_img = self.display_instructions(cv_img, "Turn back towards the camera")
                    elapsed_time = rospy.get_time() - self.phase_starting_time
                    if elapsed_time >= REPEAT_INSTRUCTIONS_INTERVAL:
                        feedback = self.format_feedback_message(user_instructions="Please turn back towards the camera such that your face and both shoulders are completely visible")
                        self.phase_starting_time = rospy.get_time()              

        img_out = self.bridge.cv2_to_imgmsg(cvim=cv_img, encoding='bgr8')
        return img_out, done, feedback, shoulder_width

        