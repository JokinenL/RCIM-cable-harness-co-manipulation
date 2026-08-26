#!/usr/bin/env python3
import rospy
from utilities_cv import GestureDetector, HumanFrameCalibrator
import actionlib
from custom_msgs.msg import (
    CalibrateHumanFrameAction,
    CalibrateHumanFrameFeedback,
    CalibrateHumanFrameResult,
    GestureDetection,
)
from utilities_common.constants import(
    ST_IMAGE_TOPIC,
    )
from sensor_msgs.msg import Image
import numpy as np

# Node states
IDLE = 0
CALIBRATING = 1
RUNNING = 2

KEYPOINT_DETECTION_CONF_THRESH = 0.5



class HumanPoseEstimationNode:

    def __init__(self):
        rospy.init_node("human_pose_estimation_node")
        self.state = IDLE
        self.calibrator = HumanFrameCalibrator(conf_thresh=KEYPOINT_DETECTION_CONF_THRESH)
        self.gesture_detector = GestureDetector(conf_thresh=KEYPOINT_DETECTION_CONF_THRESH)

        # Action server for human frame calibration
        self.human_frame_calibration_server = actionlib.SimpleActionServer(
        "calibrate_human_frame",
        CalibrateHumanFrameAction,
        execute_cb=None,
        auto_start=False
        )
        self.human_frame_calibration_server.register_goal_callback(self.calibration_goal_cb)
        self.human_frame_calibration_server.register_preempt_callback(self.calibration_preempt_cb)
        self.human_frame_calibration_server.start()
        self.state_id_to_text = {
            IDLE: "IDLE",
            CALIBRATING: "CALIBRATING",
            RUNNING: "RUNNING",
        }

        # Subscribers and publishers
        self.image_sub = rospy.Subscriber(ST_IMAGE_TOPIC, Image, self.image_callback, queue_size=1, buff_size=2**24)
        self.gesture_detection_pub = rospy.Publisher("/human_pose_estimation/gesture_detection/raw", GestureDetection, queue_size=10)
        self.image_pub = rospy.Publisher("/human_pose_estimation/image", Image, queue_size=10)
        self.filtered_gesture_detection_sub = rospy.Subscriber("/human_pose_estimation/gesture_detection/filtered", GestureDetection, self.filtered_detections_cb)

        rospy.loginfo(f"[human_pose_estimation_node] Human Pose Estimation Node initialized successfully. The current state is '{self.state_id_to_text[self.state]}'.\n")

    def calibration_goal_cb(self):
        goal = self.human_frame_calibration_server.accept_new_goal()
        rospy.loginfo(f"[human_pose_estimation_node] New Human Frame Calibration Action goal received:\n----------\n{goal}\n----------\n")
        
        if goal.reset:
            self.gesture_detector.reset()
            self.calibrator.reset()
            result = CalibrateHumanFrameResult()
            result.reset = True
            self.human_frame_calibration_server.set_succeeded(result)
            self.state = IDLE
        elif goal.skip_calibration:
            shoulder_width = goal.shoulder_width
            self.gesture_detector.set_shoulder_width(shoulder_width)
            result = CalibrateHumanFrameResult()
            result.skipped = True
            self.human_frame_calibration_server.set_succeeded(result)
            self.state = RUNNING
        else: # Start normal calibration
            self.calibrator.reset()
            self.gesture_detector.reset()
            self.state = CALIBRATING

    def calibration_preempt_cb(self):
        self.gesture_detector.reset()
        self.calibrator.reset()
        result = CalibrateHumanFrameResult()
        self.human_frame_calibration_server.set_preempted(result)
        self.state = IDLE
        rospy.loginfo("[human_pose_estimation_node] Human Frame Calibration Action preempted.\n")
        

    def image_callback(self, msg):

        if self.state == CALIBRATING:
            img_out, done, feedback, shoulder_width = self.calibrator.process_frame(msg)
            self.image_pub.publish(img_out)
            if feedback is not None:
                self.human_frame_calibration_server.publish_feedback(feedback)
            if done:
                self.gesture_detector.set_shoulder_width(shoulder_width)
                result = CalibrateHumanFrameResult()
                result.calibrated_normally = True
                self.human_frame_calibration_server.set_succeeded(result)
                self.state = RUNNING
                
        elif self.state == RUNNING:
            img_out, gesture_detection = self.gesture_detector.process_frame(msg)
            self.gesture_detection_pub.publish(gesture_detection)
            self.image_pub.publish(img_out)



        else: # if self.state == IDLE
            img_out = msg
            self.image_pub.publish(img_out)

    def filtered_detections_cb(self, msg):
        gesture_detected = msg.gesture_detected
        wrist_location = np.array(msg.wrist_location)
        self.gesture_detector.update_filtered_gesture_detection(gesture_detected, wrist_location)

    def run(self):
        rospy.spin()

if __name__ == "__main__":
    try:
        node = HumanPoseEstimationNode()
        node.run()
    except rospy.ROSInterruptException:
        pass