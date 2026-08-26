from custom_msgs.msg import (CalibrateHumanFrameAction, CalibrateHumanFrameGoal)
import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus

INACTIVE_STATES = [GoalStatus.PREEMPTED, GoalStatus.SUCCEEDED, GoalStatus.ABORTED,
                   GoalStatus.REJECTED, GoalStatus.RECALLED, GoalStatus.LOST]
ACTIVE_STATES = [GoalStatus.PENDING, GoalStatus.ACTIVE, GoalStatus.PREEMPTING,
                 GoalStatus.RECALLING]

class HumanFrameCalibrationClient:

    def __init__(self, feedback_cb, done_cb):
        self.calibration_client = actionlib.SimpleActionClient("calibrate_human_frame", CalibrateHumanFrameAction)
        self.calibration_client.wait_for_server()
        self.feedback_cb = feedback_cb
        self.done_cb = done_cb
        rospy.loginfo("Human Frame Calibration Client initialized and connected to server.\n")
        

    def send_calibration_goal(self, goal_kwargs=None):
        """
        Docstring for send_calibration_goal
        
        Method to send a calibration goal to the human frame calibration action server.

        :return:
            Description: Result and state of the calibration action.
            Type: tuple(CalibrateHumanFrameResult, int)
        """
        if goal_kwargs:
            goal = CalibrateHumanFrameGoal(**goal_kwargs)
        else:
            goal = CalibrateHumanFrameGoal()
        self.calibration_client.send_goal(goal, feedback_cb=self.feedback_cb, done_cb=self.done_cb)
        rospy.loginfo("Calibration goal sent. Feedback and result will be passed to the parent node via the provided callbacks.\n")

    def get_calibration_state(self):
        """
        Docstring for get_calibration_state
        
        Method to get the current state of the calibration action.

        :return:
            Description: Current state of the calibration action.
            Type: int
        """
        return self.calibration_client.get_state()


    
    def abort_any_ongoing_calibration_action(self):
        if self.calibration_client.get_state() in ACTIVE_STATES:
            rospy.loginfo("[human_frame_calibration_client] Cancelling the goal...\n")
            self.calibration_client.cancel_goal()

    