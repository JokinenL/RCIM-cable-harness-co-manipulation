from custom_msgs.msg import (HandoverAction, HandoverGoal, PickupAction, PickupGoal,
                             LookAroundAction, LookAroundGoal, GoHomeAction, GoHomeGoal,
                             StopRobotAction, StopRobotGoal, ReleaseAction, ReleaseGoal)
from custom_msgs.srv import GetGripperState
import actionlib
import rospy
from functools import partial
from actionlib_msgs.msg import GoalStatus
from dataclasses import dataclass
from utilities_common.constants import GRIPPER_OPEN, GRIPPER_CLOSED, GRIPPER_UNDEFINED

# Division to active and inactive goal states
from utilities_common.constants import ACTIVE_STATES, INACTIVE_STATES
from utilities_common.constants import GOAL_STATUS_ID_TO_TEXT

# Action names
from utilities_common.constants import(
    GO_HOME,
    PICK_UP,
    STOP_ROBOT,
    RELEASE,
    HAND_OVER,
    LOOK_AROUND
)

@dataclass
class ActionSpec:
    client: actionlib.SimpleActionClient
    goal_type: type

class RobotControlClientAsync:
    """
    Docstring for RobotControlActionClient

    Class to handle action clients for robot control actions such as pickup, handover, look around, go home, stop robot, and release.
    It provides methods to send goals to these action servers and handle feedback and results. The class can be used for communication
    between the main control node and the robot control node.
    """
    def __init__(self, MCN_done_cb, MCN_feedback_cb):
        # ROS action clients (and related setup)
        self.pickup_client = actionlib.SimpleActionClient(PICK_UP, PickupAction)
        self.handover_client = actionlib.SimpleActionClient(HAND_OVER, HandoverAction)
        self.look_around_client = actionlib.SimpleActionClient(LOOK_AROUND, LookAroundAction)
        self.go_home_client = actionlib.SimpleActionClient(GO_HOME, GoHomeAction)
        self.stop_robot_client = actionlib.SimpleActionClient(STOP_ROBOT, StopRobotAction)
        self.release_client = actionlib.SimpleActionClient(RELEASE, ReleaseAction)
        self.actions = {
            PICK_UP: ActionSpec(client=self.pickup_client, goal_type=PickupGoal),
            HAND_OVER: ActionSpec(client=self.handover_client, goal_type=HandoverGoal),
            LOOK_AROUND: ActionSpec(client=self.look_around_client, goal_type=LookAroundGoal),
            GO_HOME: ActionSpec(client=self.go_home_client, goal_type=GoHomeGoal),
            STOP_ROBOT: ActionSpec(client=self.stop_robot_client, goal_type=StopRobotGoal),
            RELEASE: ActionSpec(client=self.release_client, goal_type=ReleaseGoal)
        }
        self.actions_to_stop = []
        for name, spec in self.actions.items():
            spec.client.wait_for_server()
        self.MCN_feedback_cb = MCN_feedback_cb
        self.MCN_done_cb = MCN_done_cb
        self.display_debug_prints = True

        # ROS service clients (and related setup)
        try:
            rospy.wait_for_service('get_gripper_state', timeout=5.0)
            self.get_gripper_state_client = rospy.ServiceProxy('get_gripper_state', GetGripperState)
        except rospy.ROSException as e:
            rospy.logerr(f"Service 'get_gripper_state' not available:\n'{e}'\nThe initialization of 'get_gripper_state_client' is not complete.")
            return

        rospy.loginfo("robot_control_client initialized.")
    
    def debug_print(self, msg, level="info"):
        if not self.display_debug_prints:
            return
        
        txt_to_log = f"[robot_control_client] {msg}\n"
        if level == "info":
            rospy.loginfo(txt_to_log)
        elif level == "warn":
            rospy.logwarn(txt_to_log)
        elif level == "err":
            rospy.logerr(txt_to_log)
        
    def send_goal(self, action_name, goal_kwargs=None):
        """
        Docstring for send_goal
        
        Method to send a goal to the specified action server.

        :param action_name:
            Description: Name of the action to which the goal is sent.
            Type: str

        :param goal:
            Description: Goal message to be sent to the action server.
            Type: ActionGoal

        :return:
            Description: None
        """
        spec = self.actions[action_name]
        if goal_kwargs:
            goal = spec.goal_type(**goal_kwargs)
        else:
            goal = spec.goal_type()
        client = spec.client
        self.debug_print(f"Sending '{action_name}' goal:\n----------\n{goal}\n----------\n")
        client.send_goal(goal, 
                         feedback_cb=partial(self._on_feedback, action_name=action_name),
                         done_cb=partial(self._on_done, action_name=action_name))

    def _on_done(self, status, result, action_name):
        """
        Docstring for _on_done
        
        :param action_name: Description
        :param status:
            Description: -
            Type: int (GoalStatus)
        :param result: 
            Description: -
            Type: ActionResult (HandoverResult, PickupResult, etc.)
        """
        # The main control logic does not need to consider all the actions that are aborted during stopping separately
        if self.actions_to_stop and action_name in self.actions_to_stop:
            self.actions_to_stop.remove(action_name)
            return
        self.MCN_done_cb(result.error_code, action_name)
    
    def _on_feedback(self, feedback, action_name):
        self.MCN_feedback_cb(feedback, action_name)

    def get_state(self, action_name):
        """
        Docstring for get_state
        
        Method to get the current state of the specified action.

        :param action_name:
            Description: Name of the action for which to get the state.
            Type: str

        :return:
            Description: Current state of the specified action.
            Type: int
        """
        spec = self.actions[action_name]
        client = spec.client
        return client.get_state()
    
    def stop_action(self, action_name):
        """
        Docstring for stop_action
        
        Method to cancel the current goal of the specified action.

        :param action_name:
            Description: Name of the action for which to cancel the goal.
            Type: str

        :return:
            Description: None
        """
        spec = self.actions[action_name]
        client = spec.client
        goal_state = client.get_state()
        if goal_state in ACTIVE_STATES:
            client.cancel_goal()
            rospy.loginfo(f"[robot_control_client] '{action_name}' goal cancelled.\n")
        else:
            rospy.logwarn(f"[robot_control_client] No active goals for '{action_name}' action (goal_state == '{GOAL_STATUS_ID_TO_TEXT[goal_state]}'). Nothing to cancel.\n")

    def stop_all_robot_actions(self):
        self.actions_to_stop = []
        for name, spec in self.actions.items():
            if name == "stop_robot":
                continue
            client = spec.client
            if client.get_state() in ACTIVE_STATES:
                self.actions_to_stop.append(name)
        self.send_goal("stop_robot")
        

    def get_gripper_state(self):
        try:
            gripper_state = self.get_gripper_state_client().gripper_state
            success = True
            return success, gripper_state
        except rospy.ServiceException as e:
            rospy.logerr(f"[robot_control_client] Service call to 'get_gripper_state' failed:\n'{e}'\n")
            success = False
            gripper_state = GRIPPER_UNDEFINED
            return success, gripper_state