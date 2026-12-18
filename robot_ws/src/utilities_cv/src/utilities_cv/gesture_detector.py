import traceback
from custom_msgs.msg import(
    GestureDetection,
)
from cv_bridge import CvBridge
from utilities_common import CoordinateComputationClient
from utilities_common.constants import(
    ST_CAM_ID,
    DEFAULT_SHOULDER_WIDTH,
)
import rospy
import numpy as np
import cv2
from utilities_cv import HumanKeypointDetector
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
    ST_CAMERA_TF_FRAME,
    ROBOT_TF_FRAME
)

# Third value in addition to True or False for gesture detection state
UNDEFINED = -1


class GestureDetector:
    """
    Docstring for GestureDetector
    
    This class detects whether the human operator is making the handover gesture (holding out their hand) based on the detected
    keypoints obtained from the pose estimation model. The method first converts the 2D keypoints to 3D points in the camera frame
    using a coordinate computation service. Then, it defines the human coordinate frame based on the detected keypoints (mainly 
    considering the shoulder and hip positions) and evaluates whether either of the arms is extended forward and upwards enough 
    to be considered a handover gesture.

    """
    def __init__(self,
                 shoulder_width=DEFAULT_SHOULDER_WIDTH,
                 conf_thresh=0.25,
                 wrist_location_publishing_frame=ROBOT_TF_FRAME,
                 omit_shoulder_correction=False):
        self.bridge = CvBridge()
        self.coordinate_computation_client = CoordinateComputationClient()
        self.keypoint_detector = HumanKeypointDetector(conf_thresh=conf_thresh)
        self.set_shoulder_width(shoulder_width)
        self.external_reset_during_ongoing_process = False
        if wrist_location_publishing_frame not in [ST_CAMERA_TF_FRAME, ROBOT_TF_FRAME]:
            rospy.logerr(f"Invalid wrist_location_publishing_frame: {wrist_location_publishing_frame}! "
                         f"Must be either ROBOT_TF_FRAME='{ROBOT_TF_FRAME}' (default for using the full system) "
                         f"or ST_CAMERA_TF_FRAME='{ST_CAMERA_TF_FRAME}' (only for isolated testing of the gesture detector). "
                         f"Changing back to default (ROBOT_TF_FRAME='{ROBOT_TF_FRAME}').\n")
            wrist_location_publishing_frame = ROBOT_TF_FRAME
        elif wrist_location_publishing_frame == ST_CAMERA_TF_FRAME:
            rospy.logwarn("Publishing wrist location in the camera frame. Note that this should be done only during isolated testing of "
                          "the gesture detector. For full system use, the robot frame should always be used.")
        self.wrist_location_publishing_frame = wrist_location_publishing_frame
        self.omit_shoulder_correction = omit_shoulder_correction
        if omit_shoulder_correction:
            rospy.logwarn("[gesture_detector] Shoulder correction disabled.\n")
        else:
            rospy.loginfo("[gesture_detector] Shoulder correction enabled.\n")
        self.initialize_class_variables()
        
    def initialize_class_variables(self):
        self.height_thresh = None
        self.frontal_thresh = None
        self.T_CF_to_HF = None
        self.T_HF_to_CF = None
        self.keypoints_CF = None
        self.left_side_to_camera = False
        self.right_side_to_camera = False
        self.using_correct_shoulder = False
        self.gesture_detected = False
        self.wrist_location = None
        self.gesture_detected_flt = False
        self.wrist_location_flt = None
        self.display_filtered_gesture_detection = True
        self.display_raw_gesture_detection = False
        self.display_wrist_positions = False
        self.cond_height = False
        self.cond_frontal = False

    def reset(self):
        self.external_reset_during_ongoing_process = True
        self.set_shoulder_width(DEFAULT_SHOULDER_WIDTH)
        self.initialize_class_variables()

    def update_filtered_gesture_detection(self, gesture_detected, wrist_location):
        self.gesture_detected_flt = gesture_detected
        self.wrist_location_flt = wrist_location

    def set_shoulder_width(self, shoulder_width):
        self.shoulder_width = shoulder_width
        self.min_valid_shoulder_width = 0.9 * self.shoulder_width
        rospy.loginfo(f"[gesture_detector] Shoulder width set to {self.shoulder_width:.3f} m. Minimum valid shoulder width set to {self.min_valid_shoulder_width:.3f} m.\n")

        
    def transform_to_human_frame(self, point_CF):
        """
        Docstring for transform_to_human_frame
        
        Transforms a 3D point from the camera frame to the human frame.

        :param point_CF:
            Description: 3D point in camera frame.
            Type: numpy.ndarray of shape (3,), dtype=float  

        :return point_HF:
            Description: 3D point in human frame.
            Type: numpy.ndarray of shape (3,), dtype=float
        """
        if point_CF is None:
            return None
        if self.T_CF_to_HF is None:
            rospy.logwarn("[transform_to_human_frame] The transformation matrices have not been initialized yet!")
            return None
        point_CF_homogenous = np.append(point_CF, 1)
        point_HF_homogenous = self.T_CF_to_HF @ point_CF_homogenous
        point_HF = point_HF_homogenous[:3]
        return point_HF
    
    def normalize(self, vector_3d):
        """
        Docstring for normalize
        
        Normalizes a 3D vector to have unit length.

        :param vector_3d:
            Description: 3D vector to normalize.
            Type: numpy.ndarray of shape (3,), dtype=float

        :return normalized_vector:
            Description: Normalized 3D vector with unit length.
            Type: numpy.ndarray of shape (3,), dtype=float
        """
        x, y, z = vector_3d
        length = np.sqrt(x**2 + y**2 + z**2)
        x_n = x/length
        y_n = y/length
        z_n = z/length
        normalized_vector = np.array([x_n, y_n, z_n])
        return normalized_vector
    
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
    
    def fix_shoulder_detection(self, shl_valid, shl_to_fix):
        """
        Docstring for fix_shoulder_detection

        Estimates the position of the shoulder with compromised visibility based on the position of the other shoulder and
        a default shoulder width. E.g., if the operator is standing sideways, the right shoulder to the camera, the left shoulder
        is the one being re-estimated. The shoulder to re-estimate might be detected already, in which case its distance from the
        camera center is adjusted such that the default shoulder width will be the distance between the two shoulders. If there
        is no detection obtained from the shoulder to re-estimate at all, it is assumed to be fully blocked by the other shoulder
        (corresponding to the case where the operator is rotated exactly +-90 degrees compared to the situation where they are
        facing the camera) and thus the position estimation is calculated by setting the shoulder to estimate at a shared line
        going through the camera center and the detected shoulder and then adjusting its position on that line such that the
        distance betwen the two shoulders equals the default shoulder width.

        :param shl_valid:
            Description: 3D position of the properly detected shoulder.
            Type: numpy.ndarray of shape (3,), dtype=float

        :param shl_to_fix:
            Description: 3D position of the shoulder to be re-estimated (None if not detected).
            Type: numpy.ndarray of shape (3,), dtype=float or None

        :return shl_fixed:
            Description: Adjusted 3D position of the shoulder with compromised visibility.
            Type: numpy.ndarray of shape (3,), dtype=float
        """
        x1, y1, z1 = shl_valid

        if shl_to_fix is None:
            self.using_correct_shoulder = False
            shl_to_fix = shl_valid.copy()
        else:
            self.using_correct_shoulder = True
        x2, y2, z2 = shl_to_fix
        D = self.shoulder_width

        # Solve for a in the equation ||shl_valid - a*shl_to_fix|| = D. Theoretically, there are two solutions for this equation
        # but in this case, the one presented below (being >= 1) is always the correct one since the shoulder to re-estimate
        # is always "deeper" in the image than the other shoulder blocking it.
        a = (x1*x2 + y1*y2 + z1*z2 + np.sqrt(D**(2)*x2**(2) + D**(2)*y2**(2) + D**(2)*z2**(2)
              - x1**(2)*y2**(2) - x1**(2)*z2**(2) + 2*x1*x2*y1*y2 + 2*x1*x2*z1*z2 - x2**(2)*y1**(2) 
              - x2**(2)*z1**(2) - y1**(2)*z2**(2) + 2*y1*y2*z1*z2 - y2**(2)*z1**(2)))/(x2**(2) + y2**(2) + z2**(2))
        
        
        shl_fixed = a*shl_to_fix
        return shl_fixed
    
    def get_mid_point(self, p1, p2):
        """
        Docstring for get_mid_point
        
        Computes the midpoint between two 3D points.

        :param p1:
            Description: First 3D point.
            Type: numpy.ndarray of shape (3,), dtype=float

        :param p2:
            Description: Second 3D point.
            Type: numpy.ndarray of shape (3,), dtype=float
        """
        mid_point = (p1 + p2) / 2
        return mid_point
    
    def get_tf_matrices(self):
        """
        Docstring for get_tf_matrices
        
        Method for defining the coordinate frame of the human operator based on the detected keypoints and computing the
        transformation matrices between the human frame and the camera frame. The human frame is constructed such that the
        origin is set at the midpoint of the shoulders, x-axis pointing towards the left shoulder, y-axis pointing upwards,
        and z-axis pointing forwards (the direction where the human is facing). Set of heuristic rules are used for concluding
        whether the human is rotated such that only one side of the body (either left or right) and for improving/adjusting
        the original keypoint detections if that is the case (e.g. re-estimating the position of one shoulder if it seems that
        it is blocked by the other).

        :return T_CF_to_HF:
            Description: The transformation matrix from camera frame (CF) to human frame (HF).
            Type: numpy.ndarray of shape (4, 4), dtype=float or None

        :return T_HF_to_CF:
            Description: The transformation matrix from human frame (HF) to camera frame (CF).
            Type: numpy.ndarray of shape (4, 4), dtype=float or None
        """
        left_wrist = self.keypoints_CF[LEFT_WRIST]
        right_wrist = self.keypoints_CF[RIGHT_WRIST]
        left_shoulder = self.keypoints_CF[LEFT_SHOULDER]
        right_shoulder = self.keypoints_CF[RIGHT_SHOULDER]
        left_hip = self.keypoints_CF[LEFT_HIP]
        right_hip = self.keypoints_CF[RIGHT_HIP]
        left_eye = self.keypoints_CF[LEFT_EYE]
        right_eye = self.keypoints_CF[RIGHT_EYE]
        left_ear = self.keypoints_CF[LEFT_EAR]
        right_ear = self.keypoints_CF[RIGHT_EAR]
        nose = self.keypoints_CF[NOSE]

        self.left_side_to_camera = False
        self.right_side_to_camera = False

        if left_shoulder is not None and right_shoulder is not None:
            shoulder_width_eval = self.get_distance_3d(left_shoulder, right_shoulder)
            if shoulder_width_eval < self.min_valid_shoulder_width:
                if left_ear is not None and right_ear is None:
                    self.left_side_to_camera = True

                elif right_ear is not None and left_ear is None:
                    self.right_side_to_camera = True
                
                elif left_shoulder[2] < right_shoulder[2]:
                    self.left_side_to_camera = True
                        
                else: # if right_shoulder[2] <= left_shoulder[2]:
                    self.right_side_to_camera = True

        elif self.omit_shoulder_correction:
            # print("Cannot compute the trasformation matrix since at one of the shoulders is not detected and the shoulder correction is turned off!\n")
            return None, None
        elif left_shoulder is not None:
            self.left_side_to_camera = True
        elif right_shoulder is not None:
            self.right_side_to_camera = True
        else:
            # print(f"Neither of the shoulders were detected: cannot compute the transformation matrix!")
            return None, None
        
        if self.left_side_to_camera and left_hip is None:
            self.left_side_to_camera = False
            # print("The transformation matrix couldn't be computed!\n"
            #       "It seems that the left side of the detected human is facing to the camera but the left hip is not detected.\n")
            return None, None
        if self.right_side_to_camera and right_hip is None:
            self.right_side_to_camera = False
            # print("The transformation matrix couldn't be computed!\n"
            #       "It seems that the right side of the detected human is facing to the camera but the right hip is not detected.\n")
            return None, None
        
        if self.right_side_to_camera and not self.omit_shoulder_correction:
            # To compute x axis of the human frame, let's assume based on the above that left shoulder is
            # behind the right shoulder in the image (deeper into the image in camera frame). The x axis
            # should be horizontally alined with the body in such way that it grows from right shoulder to left shoulder.
            left_shoulder = self.fix_shoulder_detection(shl_valid=right_shoulder, shl_to_fix=left_shoulder)
            # Since this approximation is closer to the truth than the original detection, let's replace the original detection in
            # the shared keypoint list with it
            self.keypoints_CF[LEFT_SHOULDER] = left_shoulder
            x_HF = self.normalize(left_shoulder - right_shoulder)
            # y axis of human frame should be vertically alined with the body
            y_HF = self.normalize(right_shoulder - right_hip)

        elif self.left_side_to_camera and not self.omit_shoulder_correction:
            # To compute x axis of the human frame, let's assume based on the above that right shoulder is
            # behind the left shoulder in the image (deeper into the image in camera frame). The x axis
            # should be horizontally alined with the body in such way that it grows from right shoulder to left shoulder.
            right_shoulder = self.fix_shoulder_detection(shl_valid=left_shoulder, shl_to_fix=right_shoulder)
            # Since this approximation is closer to the truth than the original detection, let's replace the original detection in
            # the shared keypoint list with it
            self.keypoints_CF[RIGHT_SHOULDER] = right_shoulder
            x_HF = self.normalize(left_shoulder - right_shoulder)
            # y axis of human frame should be vertically aligned with the body
            y_HF = self.normalize(left_shoulder - left_hip)

        else:
            # No need to approximate either of the shoulders since they are both validly detected (or the shoulder correction is manually turned off)
            x_HF = self.normalize(left_shoulder - right_shoulder)
            if right_shoulder is not None and right_hip is not None:
                # y axis of human frame should be vertically aligned with the body
                y_HF = self.normalize(right_shoulder - right_hip)
            elif left_shoulder is not None and left_hip is not None:
                # y axis of human frame should be vertically aligned with the body
                y_HF = self.normalize(left_shoulder - left_hip)
            else:
                # print("Cannot compute the trasformation matrix since neither of the shoulder-hip pairs is detected!\n")
                return None, None

            
        # The z axis of human frame should point in the direction where the human is facing
        z_HF = self.normalize(np.cross(x_HF, y_HF))

        # Either x or y axis needs to be re-orthogonalized to ensure all the axis are orthogonal to each other.
        # The vector from one shoulder to another gives more accurate definition to x axis (completely horizontal)
        # than the vector from hip to shoulder gives to y axis (often not completely vertical). Thus the one to be
        # corrected is the y axis.
        y_HF = self.normalize(np.cross(z_HF, x_HF))

        # When the rotation vectors are computed, the rest of the process of computing the transformation matrix is relatively simple
            
        #  3 x 3 rotation matrix
        R_HF_in_CF = np.column_stack((x_HF, y_HF, z_HF))
        # Translation vector
        t_HF_in_CF = self.get_mid_point(left_shoulder, right_shoulder)
        if t_HF_in_CF is None:
            # print("Couldn't compute origin for the HF.")
            return None, None
        # Homogenous transform matrix presenting the human frame in camera frame
        T_HF_in_CF = np.eye(4)
        T_HF_in_CF[:3, :3] = R_HF_in_CF
        T_HF_in_CF[:3, 3] = t_HF_in_CF
        # Homogenous transformation matrix transforming points from human frame to camera frame
        T_CF_to_HF = np.linalg.inv(T_HF_in_CF)

        return T_CF_to_HF, T_HF_in_CF
    
    def detect_gesture_from_keypoint_detection(self, detection_with_keypoints):
        """
        Docstring for detect_gesture_from_detection
        
        Method for detecting whether the human operator is making the handover gesture (holding out their hand) based
        on the detected 2D keypoints obtained from the pose estimation model. The method first converts the 2D keypoints
        to 3D points in the camera frame using a coordinate computation service. Then, it defines the human frame based on
        the detected keypoints (by calling self.get_tf_matrices()) and evaluates whether either of the arms is extended
        forward and upwards enough to be considered as making the handover gesture. If the gesture is detected, the 3D
        location of the wrist in robot frame is stored for further use. Note that the gesture detection status is stored in
        class variable self.gesture_detected (like a state variable) and can have three possible values: True (gesture detected),
        False (gesture not detected), and UNDEFINED (cannot determine whether the gesture is made due to insufficient keypoint
        visibility). That is, the method do not return any value but instead modifies the class variable directly.

        :param detection:
            Description: Detection containing keypoints for gesture detection.
            Type: custom_msgs/DetectionWithKeypoints
        """
        # Note: In the frame of the camera where the coordinates of the 3D keypoints above exist
        # x and y are zeros at the center of the image, x grows right, y grows down, z grows away
        # from the POV of the camera

        # Converting 2D keypoints to 3D points in camera frame (CF)
        self.keypoints_CF = []
        for kp_2D in detection_with_keypoints.keypoints:
            if not kp_2D.is_visible:
                point_3D = None
            else:
                pixel = (kp_2D.x, kp_2D.y)
                point_3D = self.coordinate_computation_client.from_pixel_to_3D_point_in_CF(pixel, ST_CAM_ID)
            self.keypoints_CF.append(point_3D)

        self.T_CF_to_HF, self.T_HF_to_CF = self.get_tf_matrices()
        if not self.human_frame_defined():
            self.gesture_detected = UNDEFINED
            return

        # Concluding whether the gesture is made
        arm_visible = False
        if self.left_side_to_camera:
            arms = [[LEFT_WRIST, LEFT_ELBOW, LEFT_SHOULDER], [RIGHT_WRIST, RIGHT_ELBOW, RIGHT_SHOULDER]]
        else:
            arms = [[RIGHT_WRIST, RIGHT_ELBOW, RIGHT_SHOULDER], [LEFT_WRIST, LEFT_ELBOW, LEFT_SHOULDER]]
            
        # Uncomment the lines below (and comment the ones inside the loop) to use fixed default arm lengths instead of
        # detection-based ones.
        #
        # forearm_len = DEFAUL_FOREARM_LEN
        # upper_arm_len = DEFAULT_UPPER_ARM_LEN
        # arm_len = upper_arm_len + forearm_len
        # self.height_tresh = -arm_len*0.8
        # self.frontal_tresh = arm_len*0.3
        
        for i, arm in enumerate(arms):
            wrist_CF = self.keypoints_CF[arm[0]]
            elbow_CF = self.keypoints_CF[arm[1]]
            shoulder_CF = self.keypoints_CF[arm[2]]
            if wrist_CF is not None and elbow_CF is not None and shoulder_CF is not None:
                arm_visible = True
                # Using detection-based arm length. Switch to fixed default values by commenting these lines out
                # and uncommenting the ones above the loop.
                forearm_len = self.get_distance_3d(wrist_CF, elbow_CF)
                upper_arm_len = self.get_distance_3d(elbow_CF, shoulder_CF)
                arm_len = upper_arm_len + forearm_len
                self.height_thresh = -arm_len*0.8
                self.frontal_thresh = arm_len*0.3
                
                wrist_HF = self.transform_to_human_frame(wrist_CF)
                wrist_y = wrist_HF[1]
                wrist_z = wrist_HF[2]
                self.cond_height = wrist_y > self.height_thresh
                self.cond_frontal = wrist_z > self.frontal_thresh
                if self.cond_height and self.cond_frontal:
                    self.gesture_detected = True
                    if self.wrist_location_publishing_frame == ROBOT_TF_FRAME:
                        wrist_RF = self.coordinate_computation_client.from_CF_to_RF(wrist_CF, ST_CAM_ID)
                        if wrist_RF is None:
                            rospy.logwarn("Received 'None' when converting the detected wrist coordinates to robot frame. " \
                            "Disregarding the detected gesture to avoid triggering false robot motions.")
                            self.gesture_detected = False
                        self.wrist_location = wrist_RF
                    elif self.wrist_location_publishing_frame == ST_CAMERA_TF_FRAME:
                        self.wrist_location = wrist_CF
                    return
                
        if not arm_visible:
            rospy.loginfo("[detect_gesture_from_detection] Neither of the arms is completely visible, cannot determine whether the gesture is made!")
            self.gesture_detected = UNDEFINED
        else:
            self.gesture_detected = False
    
    def human_frame_defined(self):
        """
        Docstring for completely_detected

        Tells whether the human pose has been sufficiently detected, i.e., whether the transformation
        matrices between the camera frame and the human frame have been initialized successfully. Will
        return False if critical keypoints of the human skeleton (such as both shoulders) are not
        detected.

        :return:
            Description: True if sufficient human keypoints have been detected, False otherwise.
            Type: bool
        """
        return self.T_CF_to_HF is not None and self.T_HF_to_CF is not None
    
    def transform_to_camera_frame(self, point_HF):
        """
        Docstring for transform_to_camera_frame

        Transforms a 3D point from the human frame to the camera frame.

        :param point_HF:
            Description: 3D point in human frame.
            Type: numpy.ndarray of shape (3,), dtype=float

        :return point_CF:
            Description: 3D point in camera frame.  
            Type: numpy.ndarray of shape (3,), dtype=float
        """
        if point_HF is None:
            return None
        if not self.human_frame_defined():
            # print("The transformation matrices have not been initialized yet")
            return None
        point_HF_homogenous = np.append(point_HF, 1)
        point_CF_homogenous = self.T_HF_to_CF @ point_HF_homogenous
        point_CF = point_CF_homogenous[:3]
        return point_CF
    
    def from_HF_to_img_pixel(self, point_HF, force_to_ints=True):
        """
        Docstring for from_HF_to_img_pixel
        
        Converts a 3D point in the human frame to a 2D pixel in the image. The HF-to-CF transformation
        is done internally, while the CF-to-pixel conversion is done via the CoordinateComputationClient.

        :param point_HF:
            Description: 3D point in human frame.
            Type: numpy.ndarray of shape (3,), dtype=float

        :param force_to_ints:
            Description: Whether to convert the returned pixel coordinates to integers.
            Type: bool

        :return pixel:
            Description: 2D pixel in image.
            Type: tuple of int if force_to_ints is True, else tuple of float, length 2
        """
        if point_HF is None:
            return None
        point_CF = self.transform_to_camera_frame(point_HF)
        pixel = self.coordinate_computation_client.from_3D_point_in_CF_to_pixel(point_CF, ST_CAM_ID)
        if pixel is None:
            rospy.logwarn("[gesture_detector] (from_HF_to_img_pixel) received None-value pixel from the coordinate_computation_client. This was likely caused by "
                          "external reset call in the middle of frame processing.\n")
            return None
        if force_to_ints:
            pixel = (int(pixel[0]), int(pixel[1]))
        return pixel
    
    def draw_coordinate_axes(self, image):
        """
        Docstring for draw_coordinate_axes

        Draws the coordinate axes of the human frame onto the provided image. The origin is placed at the midpoint of the
        shoulders, with the x-axis pointing to the left shoulder, the y-axis pointing upwards, and the z-axis pointing
        forwards from the human.

        :param image:
            Description: Image on which to draw the coordinate axes.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8

        :return image:
            Description: Image with drawn coordinate axes.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8
        """
        if not self.human_frame_defined():
            return image
        
        # Drawing the coordinate axes
        axis_len = 0.2
        origin = self.from_HF_to_img_pixel(np.array([0,0,0]))
        x = self.from_HF_to_img_pixel(np.array([axis_len, 0, 0]))
        y = self.from_HF_to_img_pixel(np.array([0, axis_len, 0]))
        z = self.from_HF_to_img_pixel(np.array([0, 0, axis_len]))
        labels = ["", "x", "y", "z"]
        for i, pt in enumerate([origin, x, y, z]):
            cv2.circle(image, pt, 4, (255,0,255), -1)
            label = labels[i]
            cv2.putText(img=image, text=label, org=pt, color=(0,0,255), fontFace=1, fontScale=2, thickness=3)
        cv2.line(image, origin, x, (255, 255, 0), 2)
        cv2.line(image, origin, y, (255, 255, 0), 2)
        cv2.line(image, origin, z, (255, 255, 0), 2)

        # Displaying wrist positions and thresholds
        if self.display_wrist_positions:
            left_wrist = self.transform_to_human_frame(self.keypoints_CF[LEFT_WRIST])
            right_wrist = self.transform_to_human_frame(self.keypoints_CF[RIGHT_WRIST])

            if left_wrist is not None:
                left_y = left_wrist[1]
                left_z = left_wrist[2]
                text_to_add = f"left_y: {left_y:.3f} vs {self.height_thresh:.3f}"
                if left_y > self.height_thresh:
                    color = (0,255,0)
                else:
                    color = (0,0,255)
                cv2.putText(img=image, text=text_to_add, org=(80,200), color=color, fontFace=1, fontScale=2, thickness=3)

                text_to_add = f"left_z: {left_z:.3f} vs {self.frontal_thresh:.3f}"
                if left_z > self.frontal_thresh:
                    color = (0,255,0)
                else:
                    color = (0,0,255)
                cv2.putText(img=image, text=text_to_add, org=(80,230), color=color, fontFace=1, fontScale=2, thickness=3)

            if right_wrist is not None:
                right_y = right_wrist[1]
                right_z = right_wrist[2]
                text_to_add = f"right_y: {right_y:.3f} vs {self.height_thresh:.3f}"
                if right_y > self.height_thresh:
                    color = (0,255,0)
                else:
                    color = (0,0,255)
                cv2.putText(img=image, text=text_to_add, org=(80,260), color=color, fontFace=1, fontScale=2, thickness=3)

                text_to_add = f"right_z: {right_z:.3f} vs {self.frontal_thresh:.3f}"
                if right_z > self.frontal_thresh:
                    color = (0,255,0)
                else:
                    color = (0,0,255)
                cv2.putText(img=image, text=text_to_add, org=(80,290), color=color, fontFace=1, fontScale=2, thickness=3)

        # Displaying whether the gesture is detected or not (both raw and filtered)
        if self.display_filtered_gesture_detection:
            if self.gesture_detected_flt:
                cv2.putText(img=image, text="GESTURE DETECTED", org=(130,40), fontFace=1, fontScale=2.5,
                            color=(0,255,0), thickness=2)
            else:
                cv2.putText(img=image, text="GESTURE NOT DETECTED", org=(80,40), fontFace=1, fontScale=2.5,
                            color=(0,0,255), thickness=2)
        if self.display_raw_gesture_detection:
            if self.gesture_detected == True:
                cv2.putText(img=image, text="RAW: GESTURE DETECTED", org=(70,80), fontFace=1, fontScale=2.5,
                            color=(0,255,0), thickness=2)
            else:
                cv2.putText(img=image, text="RAW: GESTURE NOT DETECTED", org=(20,80), fontFace=1, fontScale=2.5,
                            color=(0,0,255), thickness=2)
        return image

    def process_frame(self, img_msg):
        self.external_reset_during_ongoing_process = False
        gesture_detection = GestureDetection()
        try:
            keypoint_detection = self.keypoint_detector.get_operator_keypoints(img_msg=img_msg)
            if keypoint_detection.keypoints: # If not empty detection
                self.detect_gesture_from_keypoint_detection(detection_with_keypoints=keypoint_detection)
                if self.human_frame_defined():
                    gesture_detection.human_frame_detected = True
                if self.gesture_detected == True and self.wrist_location is not None:
                    gesture_detection.gesture_detected = True
                    gesture_detection.wrist_location = tuple(self.wrist_location.tolist())
                # Drawing skeleton to the image being published
                # Convert ROS image to OpenCV format
                cv_image = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
                cv_image = self.keypoint_detector.draw_skeletons(image=cv_image, keypoints=keypoint_detection.keypoints, skeleton=HUMAN_SKELETON)
                cv_image = self.draw_coordinate_axes(image=cv_image)
                img_out = self.bridge.cv2_to_imgmsg(cvim=cv_image, encoding='bgr8')
            else:
                img_out = img_msg
            return img_out, gesture_detection

        except Exception as e:
            if isinstance(e, (AttributeError, TypeError)) and self.external_reset_during_ongoing_process:
                # This happens when external rest call on parallel thread sets 'self.keypoints_CF' to None in the middle of the frame processing
                rospy.logwarn(f"[gesture_detector] (process_frame) Aborting frame processing due to external reset call.\n")
            else:
                rospy.logerr(f"[gesture_detector] (process_frame) Detected unexpected error: '{e}'."
                             f"\n----------\n{traceback.format_exc()}----------\n")
            return img_msg, gesture_detection
        
        