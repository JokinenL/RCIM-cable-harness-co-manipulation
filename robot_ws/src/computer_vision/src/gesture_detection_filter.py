#!/usr/bin/env python3
import rospy
from custom_msgs.msg import GestureDetection
from collections import deque
import numpy as np

# Number of stored detection messages in the buffer
BUFFER_SIZE = 5 # THE VALUE USED FOR THE PHYSICAL EXPERIMENT
# BUFFER_SIZE = 10 # ALTERNATIVE VALUE TO USE FOR ISOLATED TESTING TO HIGHLIGHT THE INSTABILITY OF THE NON-SHOULDER-CORRECTED DETECTION


DIST_THRESH = 0.1 # Greatest acceptable distance (m) between the last detection and any detection in the buffer
DETECTION_TRESH_RATIO = 0.9 # Minimum portion of the detection messages in the buffer where the gesture is detected
DETECTION_TRESH = DETECTION_TRESH_RATIO*BUFFER_SIZE


# Add a new incoming value (automatically discards the oldest if full)

class GestureDetectionFilter:
    """
    Docstring for GestureDetectionFilter

    This class filters raw gesture detection messages based on consistency over a buffer of recent messages. The main control logic
    should consider the output of this filter rather than the raw detection messages to obtain more reliable interpretations of
    whether a gesture is made by the operator. Particularly, the filter helps to reduce false positives in gesture detection by
    enforcing that a gesture must be consistently detected over a series of messages and that the detected wrist position does not
    vary significantly.

    Note that the 3D points (the wrist locations) are represented as numpy arrays internally for easier computation, while the
    communication with ROS messages uses tuples. Conversion methods are provided for this purpose.
    """
    def __init__(self):
        self.raw_detection_sub = rospy.Subscriber("/human_pose_estimation/gesture_detection/raw", GestureDetection, self.detection_cb)
        self.filtered_detection_pub = rospy.Publisher("/human_pose_estimation/gesture_detection/filtered", GestureDetection, queue_size=10)
        self.detection_buffer = deque(maxlen=BUFFER_SIZE)
        rospy.loginfo("Gesture Detection Filter initialized successfully.\n")

    def detection_cb(self, msg_in):
        """
        Docstring for detection_cb

        Implements the filtering logic for incoming raw gesture detection messages described in the class docstring. I.e., a gesture is
        considered detected and published if the following conditions are met:
        - A sufficient portion of the detection messages in the buffer indicate that a gesture is detected
            - e.g., 90 %
        - The variation in the detected wrist location among the messages in the buffer is within an acceptable limit
            - e.g., the deviation (3D distance) of each preceding wrist location in the buffer from the latest location is below a certain threshold
                - e.g., 10 cm
        
        :param msg_in:
            Description: Incoming raw gesture detection message including whether a gesture is detected (bool) and the wrist location
                         (as tuple of three floats) if the gesture is detected.
            Type: custom_msgs/GestureDetection
        """
        self.detection_buffer.append(msg_in)
        
        human_frame_detected_latest = msg_in.human_frame_detected
        gesture_detected_latest = msg_in.gesture_detected
        wrist_location_latest = self.from_tuple_to_np(msg_in.wrist_location)

        if not human_frame_detected_latest:
            msg_out = GestureDetection()
            msg_out.human_frame_detected = False
            msg_out.gesture_detected = False
            self.filtered_detection_pub.publish(msg_out)
            return
        
        if not gesture_detected_latest:
            msg_out = GestureDetection()
            msg_out.human_frame_detected = human_frame_detected_latest
            msg_out.gesture_detected = False
            self.filtered_detection_pub.publish(msg_out)
            return
        
        

        num_of_detected_gestures = 0
        dist_limit_violated = False
        for detection_msg in self.detection_buffer:
            gesture_detected = detection_msg.gesture_detected
            wrist_location = self.from_tuple_to_np(detection_msg.wrist_location)
            if gesture_detected:
                num_of_detected_gestures += 1
                dist = self.get_distance_3D(wrist_location_latest, wrist_location)
                if dist > DIST_THRESH:
                    dist_limit_violated = True
                    break
            else:
                continue
        
        msg_out = GestureDetection()
        if num_of_detected_gestures >= DETECTION_TRESH and not dist_limit_violated:
            msg_out.human_frame_detected = True
            msg_out.gesture_detected = True
            msg_out.wrist_location = self.from_np_to_tuple(wrist_location_latest)
        else:
            msg_out.human_frame_detected = human_frame_detected_latest
            msg_out.gesture_detected = False
        self.filtered_detection_pub.publish(msg_out)

            


    def get_distance_3D(self, p1, p2):
        """
        Docstring for get_distance_3D
        
        Computes the Euclidean distance between two 3D points.

        :param p1:
            Description: First 3D point.
            Type: numpy.ndarray of shape (3,), dtype=float
        :param p2:
            Description: Second 3D point.
            Type: numpy.ndarray of shape (3,), dtype=float

        :return distance:
            Description: Euclidean distance between the two 3D points.
            Type: float
        """
        vec_p2_to_p1 = p2 - p1
        x, y, z = vec_p2_to_p1
        distance = np.sqrt(x**2 + y**2 + z**2)
        return distance
            
    def from_tuple_to_np(self, tuple_array):
        """
        Docstring for from_tuple_to_np

        Converts a tuple to a numpy array (used for point datatype conversions between ROS messages and internal processing).
        
        :param tuple_array:
            Description: Tuple representing a point.
            Type: tuple of floats, length 3

        :return np_array:
            Description: Numpy array representing the same point.
            Type: numpy.ndarray of shape (3,), dtype=float
        """
        return np.array(tuple_array)
    
    def from_np_to_tuple(self, np_array):
        """
        Docstring for from_np_to_tuple
        
        Converts a numpy array to a tuple (used for point datatype conversions between internal processing and ROS messages).
        
        :param np_array:
            Description: Numpy array representing a point.
            Type: numpy.ndarray of shape (3,), dtype=float

        :return tuple_array:
            Description: Tuple representing the same point.
            Type: tuple of floats, length 3
        """
        return tuple(np_array.tolist())

    def spin(self):
        rospy.spin()

def main():
    try:
        rospy.init_node("gesture_detection_filter")
        detection_filter = GestureDetectionFilter()
        detection_filter.spin()
    except rospy.ROSInterruptException:
        pass

if __name__ == '__main__':
    main()