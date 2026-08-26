#!/usr/bin/env python3


import rospy
import actionlib
from custom_msgs.msg import (HandoverAction, HandoverFeedback, HandoverResult,
                             PickupAction, PickupFeedback, PickupResult,
                             LookAroundAction, LookAroundFeedback, LookAroundResult,
                             GoHomeAction, GoHomeFeedback, GoHomeResult,
                             ReleaseAction, ReleaseFeedback, ReleaseResult,
                             StopRobotAction, StopRobotFeedback, StopRobotResult)
from custom_msgs.srv import GetGripperState, GetGripperStateResponse
from utilities_ctrl import MoveItControllerAsync
# from moveit_controller import MoveItController
import copy
import numpy as np
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation
from std_msgs.msg import String
from utilities_common.constants import (
    COMPLETED_SUCCESSFULLY,
    PLANNING_FAILED,
    EXECUTION_FAILED,
    UNKNOWN_FAULT,
    NON_STATIONARY_ROBOT,
    CLIENT_REQUESTED_CANCEL,
    ERROR_CODE_TO_TEXT
)
import math
from functools import partial
# Action names
from utilities_common.constants import(
    GO_HOME,
    PICK_UP,
    STOP_ROBOT,
    RELEASE,
    HAND_OVER,
    LOOK_AROUND
)
# Low-level action IDS
from utilities_common.constants import (
    OPENING_GRIPPER,
    GRASPING,
    STOPPING_GRIPPER,
    MOVING_ARM
)
# Values used for limiting velocity of the robot motion
from utilities_common.constants import (
    TRANSFER_SPEED,
    PICK_UP_SPEED,
    HAND_OVER_SPEED,
    HOMING_VELOCITY_SCALING_FACTOR,
    HOMING_ACCELERATION_SCALING_FACTOR,
    SCOUTING_VELOCITY_SCALING_FACTOR,
    SCOUTING_ACCELERATION_SCALING_FACTOR

)
PRE_GRASP_OFFSET = 0.1
PRE_HANDOVER_FRONTAL_OFFSET = 0.2
PRE_HANDOVER_HEIGHT_OFFSET = 0.05
# States
IDLE = 0
STOPPING = 2
STATIONARY = 3
PERFORMING_ACTION = 4
PREEMPTING_ACTION = 5

# Possible request types for stopping the robot
OVERALL_STOPPING = 0
SINGLE_ACTION_PREEMPTION = 1

HOME_POSE_JOINT_VALUES = [0.013068138238761509, -0.22052777584453662, 0.005887281670433764,
                          -1.3215835004605745, -0.010456146738020393, 1.0816750483777788,
                          0.7947352403220203]
LOWER_HOME_POSE_JOINT_VALUES = [0.00047553376489244565, -0.7853384603868452, 0.00017007534041382397,
                                -2.356527956239291, -0.00021567784251349555, 1.5703299591011468,
                                0.7857004382014274]
IMPOSSIBLE_POSE_JOINT_VALUES = [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0]
LOOK_AROUND_DETECTION_TIME = 0.5 # seconds

class ActionCall:
    def __init__(self, function_to_call, pre_action_feedback=None, speed_to_switch_to=None, kwargs=None):
        self.function_to_call = function_to_call
        self.pre_action_feedback = pre_action_feedback
        self.speed_to_switch_to = speed_to_switch_to
        self.kwargs = kwargs if kwargs is not None else {}

class ScoutingPose:
    def __init__(self, pose, pre_motion_msg=""):
        self.pose = pose
        self.pre_motion_msg = pre_motion_msg

class CoordinateCalculator:
    # Helper class for coordinate calculations

    def __init__(self):
        pass

    def pose_orientation_to_np_array(self, pose_orientation):
        return np.array([pose_orientation.x, pose_orientation.y, pose_orientation.z, pose_orientation.w], dtype=float)

    def pose_position_to_np_array(self, pose_position):
        return np.array([pose_position.x, pose_position.y, pose_position.z], dtype=float)

    def get_rotational_error_from_pose(self, pose1, pose2, return_degrees=False):
        q1 = self.pose_orientation_to_np_array(pose1.orientation)
        q2 = self.pose_orientation_to_np_array(pose2.orientation)
        n1 = np.linalg.norm(q1)
        n2 = np.linalg.norm(q2)
        if n1 == 0.0 or n2 == 0.0:
            raise ValueError("Zero-norm quaternion")
        q1 /= n1
        q2 /= n2

        dot = abs(np.dot(q1, q2))
        dot = min(1.0, max(-1.0, dot))  # numerical safety
        error_rad = 2.0 * math.acos(dot)
        error_deg = math.degrees(error_rad)
        if return_degrees:
            return error_deg
        else:
            return error_rad

    def get_positional_error_from_pose(self, pose1, pose2):
        p1 = self.pose_position_to_np_array(pose1.position)
        p2 = self.pose_position_to_np_array(pose2.position)
        return np.linalg.norm(p1 - p2)
    
    def get_pose_orientation_from_euler_angles(self, roll, pitch, yaw, degrees):
        """
        Docstring for get_orientation_from_euler

        Converts Euler angles to a quaternion orientation.

        :param roll:
            Description: Roll angle.
            Type: float

        :param pitch:
            Description: Pitch angle.
            Type: float

        :param yaw:
            Description: Yaw angle.
            Type: float

        :param degrees:
            Description: Whether the input angles are in degrees (if False, radians are assumed).
            Type: bool
        """
        rot = Rotation.from_euler('xyz', [roll, pitch, yaw], degrees=degrees)
        quat_values = rot.as_quat()

        pose = Pose()
        pose.orientation.x = quat_values[0]
        pose.orientation.y = quat_values[1]
        pose.orientation.z = quat_values[2]
        pose.orientation.w = quat_values[3]

        return pose.orientation

class RobotControlServer:
    """
    Docstring for RobotControlActionServer

    This class implements a ROS action server for controlling a robot to perform various tasks such as picking up objects,
    going to a home position, handing over objects, and looking around for objects. It utilizes custom class MoveItController
    offering MoveIt!-based motion planning and execution functionalities.
    """
    def __init__(self):
        # RCN -> 'Robot Control Node'
        # MCN -> 'Main Control Node'
        self.robot_controller = MoveItControllerAsync(RCN_motion_done_cb=self.RCN_motion_done_callback,
                                                      RCN_motion_feedback_cb=self.RCN_motion_feedback_callback)
        # Action servers
        self.pickup_action_server = actionlib.SimpleActionServer(
            PICK_UP,
            PickupAction,
            execute_cb=None,
            auto_start=False
        )
        self.pickup_action_server.register_goal_callback(self.pickup_goal_cb)

        self.go_home_action_server = actionlib.SimpleActionServer(
            GO_HOME,
            GoHomeAction,
            execute_cb=None,
            auto_start=False
        )
        self.go_home_action_server.register_goal_callback(self.go_home_goal_cb)

        self.stop_robot_action_server = actionlib.SimpleActionServer(
            STOP_ROBOT,
            StopRobotAction,
            execute_cb=None,
            auto_start=False
        )
        self.stop_robot_action_server.register_goal_callback(self.stop_robot_goal_cb)

        self.release_action_server = actionlib.SimpleActionServer(
            RELEASE,
            ReleaseAction,
            execute_cb=None,
            auto_start=False
        )
        self.release_action_server.register_goal_callback(self.release_goal_cb)

        self.handover_action_server = actionlib.SimpleActionServer(
            HAND_OVER,
            HandoverAction,
            execute_cb=None,
            auto_start=False
        )
        self.handover_action_server.register_goal_callback(self.handover_goal_cb)

        self.look_around_action_server = actionlib.SimpleActionServer(
            LOOK_AROUND,
            LookAroundAction,
            execute_cb=None,
            auto_start=False
        )
        self.look_around_action_server.register_goal_callback(self.look_around_goal_cb)

        self.action_servers = {
            PICK_UP: self.pickup_action_server,
            GO_HOME: self.go_home_action_server,
            STOP_ROBOT: self.stop_robot_action_server,
            RELEASE: self.release_action_server,
            HAND_OVER: self.handover_action_server,
            LOOK_AROUND: self.look_around_action_server
        }
        for action_name, server in self.action_servers.items():
            server.register_preempt_callback(partial(self.common_preempt_cb, action_name=action_name))
            server.start()


        # ROS services
        self.get_gripper_state_service = rospy.Service('get_gripper_state', GetGripperState, self.handle_get_gripper_state)

        self.system_state_id_to_text = {IDLE: "IDLE",
                                        STATIONARY: "STATIONARY",
                                        STOPPING: "STOPPING",
                                        PERFORMING_ACTION: "PERFORMING_ACTION",
                                        PREEMPTING_ACTION: "PREEMPTING_ACTION"
        }
        
        self.action_ids_to_text = {OPENING_GRIPPER: "OPENING_GRIPPER",
                                   GRASPING: "GRASPING",
                                   STOPPING_GRIPPER: "STOPPING_GRIPPER",
                                   MOVING_ARM: "MOVING_ARM"
        }

        self.coordinate_calculator = CoordinateCalculator()
        self.on_going_high_level_action = None
        self.state = STATIONARY
        self.pending_actions_in_current_sequence = []
        self.pending_scout_poses = []
        self.gripper_stopping_confirmed = False
        self.arm_stopping_confirmed = False
        self.display_debug_prints = True
        self.action_to_preempt = None
        self.forced_release_timer = rospy.Timer(rospy.Duration(0.01),
                                                lambda event: None,
                                                oneshot=True)
        rospy.loginfo("[RobotControlServer] RobotControlServer initialized.\n")

    def switch_state(self, new_state, action_to_perform=None):
        rospy.loginfo(f"[robot_control_node: switch_state] Switching states from '{self.system_state_id_to_text[self.state]}' "
                      f"to '{self.system_state_id_to_text[new_state]}'.\n")
        
        if new_state == PERFORMING_ACTION and action_to_perform:
            self.on_going_high_level_action = action_to_perform
        else:
            self.on_going_high_level_action = None

        if new_state == STOPPING:
            self.pending_actions_in_current_sequence.clear()
            self.pending_scout_poses.clear()
            self.gripper_stopping_confirmed = False
            self.arm_stopping_confirmed = False
        elif new_state == PREEMPTING_ACTION:
            self.pending_actions_in_current_sequence.clear()
            self.pending_scout_poses.clear()
        self.state = new_state
        
    def pickup_goal_cb(self):
        rospy.loginfo("[robot_control_node: pickup_goal_cb] New pickup goal received.\n")
        goal = self.pickup_action_server.accept_new_goal()
        if self.state not in [STATIONARY, IDLE]:
            rospy.logwarn("[robot_control_node: pickup_goal_cb] The robot is not stationary! Rejecting the incoming goal.\n")
            result = PickupResult()
            result.error_code = NON_STATIONARY_ROBOT
            self.pickup_action_server.set_aborted(result)
            return
        target_pose = goal.pose
        self.start_pickup_sequence(grasp_pose=target_pose)
        
    def start_pickup_sequence(self, grasp_pose):
        self.switch_state(PERFORMING_ACTION, action_to_perform=PICK_UP)
        pre_grasp_pose = copy.deepcopy(grasp_pose)
        pre_grasp_pose.position.z += PRE_GRASP_OFFSET
        reachable_pickup_pose = self.robot_controller.check_waypoint_reachability(waypoints=[pre_grasp_pose, grasp_pose])
        if not reachable_pickup_pose:
            self.debug_print(f"(start_pickup_sequence) Rejecting the pickup request due to unreachable grasping pose (based "
                             f"on robot_controller.check_waypoint_reachability() output).", level="warn")
            self.handle_pickup_sequence(error_code=PLANNING_FAILED)
            return

        self.pending_actions_in_current_sequence.append(ActionCall(function_to_call=self.robot_controller.go_to_ee_pose_target,
                                                                   pre_action_feedback="Going to grasp pose...",
                                                                   speed_to_switch_to=PICK_UP_SPEED,
                                                                   kwargs={'target_pose': grasp_pose}))
        self.pending_actions_in_current_sequence.append(ActionCall(function_to_call=self.robot_controller.grasp,
                                                                   pre_action_feedback="Closing gripper..."))
        self.pending_actions_in_current_sequence.append(ActionCall(function_to_call=self.robot_controller.go_to_ee_pose_target,
                                                                   pre_action_feedback="Returning to pre-grasp pose...",
                                                                   kwargs={'target_pose': pre_grasp_pose}))
        
        self.pickup_action_server.publish_feedback(PickupFeedback(msg="Going to pre-grasp pose..."))
        self.set_cartesian_speed(TRANSFER_SPEED)
        self.robot_controller.go_to_ee_pose_target(target_pose=pre_grasp_pose)

    def go_home_goal_cb(self):
        rospy.loginfo("[robot_control_node: go_home_goal_cb] New go_home goal received.\n")
        goal = self.go_home_action_server.accept_new_goal()
        if self.state not in [STATIONARY, IDLE]:
            rospy.logwarn("[robot_control_node: go_home_goal_cb] The robot is not stationary! Rejecting the incoming goal.\n")
            result = GoHomeResult()
            result.error_code = NON_STATIONARY_ROBOT
            self.go_home_action_server.set_aborted(result)
            return      
        use_lower_position = goal.use_lower_position
        self.start_go_home_sequence(use_lower_position=use_lower_position)

    def start_go_home_sequence(self, use_lower_position=False):
        self.switch_state(PERFORMING_ACTION, action_to_perform=GO_HOME)
        self.set_homing_speed()
        if use_lower_position:
            self.robot_controller.go_to_joint_value_target(LOWER_HOME_POSE_JOINT_VALUES)
        else:
            self.robot_controller.go_to_joint_value_target(HOME_POSE_JOINT_VALUES)

    def stop_robot_goal_cb(self):
        rospy.loginfo("[robot_control_node: stop_robot_goal_cb] New stop_robot goal received.\n")
        goal = self.stop_robot_action_server.accept_new_goal()
        self.start_stop_robot_sequence()

    def debug_print(self, msg, level="info"):
        if not self.display_debug_prints:
            return
        
        txt_to_log = f"[robot_control_node] {msg}\n"
        if level == "info":
            rospy.loginfo(txt_to_log)
        elif level == "warn":
            rospy.logwarn(txt_to_log)
        elif level == "err":
            rospy.logerr(txt_to_log)

    def stop_arm_only(self):
        self.switch_state(STOPPING)
        arm_moving, _ = self.robot_controller.stop(arm_only=True)
        if not arm_moving:
            self.handle_stopping_completed()
        
        

    def start_stop_robot_sequence(self, request_type=OVERALL_STOPPING, action_to_preempt=None):
        if request_type == OVERALL_STOPPING:
            self.switch_state(STOPPING)
        elif request_type == SINGLE_ACTION_PREEMPTION and action_to_preempt is not None:
            self.switch_state(PREEMPTING_ACTION)
            self.action_to_preempt = action_to_preempt
        else:
            rospy.logerr(f"[robot_control_node] (start_stop_robot_sequence) Invalid input arguments! The 'request_type' needs to be either 'OVERALL_STOPPING' ({OVERALL_STOPPING}) "
                         f" or 'SINGLE_ACTION_PREEMPTION' ({SINGLE_ACTION_PREEMPTION}) and in the latter case the 'action_to_preempt' needs to be specified (cannot be None). The given "
                         f"values were: 'request_type'={request_type}, 'action_to_preempt'={action_to_preempt}.\n)")
            return

        # Stopping the current motion on the moveit_controller level
        arm_moving, gripper_moving = self.robot_controller.stop()
        if not arm_moving:
            self.arm_stopping_confirmed = True
        if not gripper_moving:
            self.gripper_stopping_confirmed = True
        
        # If the robot was alread stationary, let's switch back to STATIONARY state immediately. Otherwise, callbacks will handle returning to STATIONARY state when both
        # arm and gripper stopping have been confirmed.
        if self.arm_stopping_confirmed and self.gripper_stopping_confirmed:
            self.handle_stopping_completed()

    def abort_ongoing_high_level_motion_sequences(self, actions_to_exclude=None):
        # The term 'high-level motion sequences' HERE refers to the following actions between the main_contorl_node and the robot_control_node:
        # GO_HOME, PICK_UP, RELEASE, HAND_OVER, LOOK_AROUND,
        if actions_to_exclude is None:
            actions_to_exclude = []
        actions_to_exclude.append(STOP_ROBOT) 
        for action_name, action_server in self.action_servers.items():
            if action_name not in actions_to_exclude and action_server.is_active():
                result = action_server.get_default_result()
                result.error_code=CLIENT_REQUESTED_CANCEL
                self.debug_print(f"(abort_ongoing_high_level_motion_sequences) Aborting '{action_name}' action.")
                action_server.set_aborted(result)

    def handle_stopping_completed(self):
        self.gripper_stopping_confirmed = False
        self.arm_stopping_confirmed = False
        if self.state == STOPPING:
            if self.stop_robot_action_server.is_active(): # Client-requested stopping of the robot
                self.abort_ongoing_high_level_motion_sequences() # Setting the actions (excluding 'STOP_ROBOT') between main_control_node and robot_control_node as aborted
                self.stop_robot_action_server.set_succeeded(StopRobotResult(error_code=COMPLETED_SUCCESSFULLY))
                self.switch_state(STATIONARY)
            elif self.forced_release_timer.is_alive(): # Stopping as the first part of the forced release sequence
                self.forced_release_timer.shutdown()
                self.abort_ongoing_high_level_motion_sequences(actions_to_exclude=[RELEASE]) # Setting the actions (excluding 'STOP_ROBOT' and 'RELEASE') between main_control_node and robot_control_node as aborted
                self.start_release_sequence() # Immediately switches the state to 'PERFORMING_ACTION'
        elif self.state == PREEMPTING_ACTION: # Client-requested preemption of a single action
            server = self.action_servers[self.action_to_preempt]
            result = server.get_default_result()
            result.error_code = CLIENT_REQUESTED_CANCEL
            server.set_preempted(result)
            self.action_to_preempt = None
            self.switch_state(STATIONARY)


    def release_goal_cb(self):
        rospy.loginfo("[robot_control_node: release_goal_cb] New release goal received.\n")
        goal = self.release_action_server.accept_new_goal()
        force = goal.force
        if self.state not in [STATIONARY, IDLE]:
            if force:
                # Time to wait for the stopping to complete normally and triggering the release action from the done callback.
                # If this does not happen during this time period, the release action call is sent manually, in a forced manner, regardless
                # of the state of any other process. The idea is to offer the user a pathway to get the gripper to open even in the case of
                # errors and inconsistencies in the system state/inter-node communication. This is done for general safety - to avoid situations
                # where an arbitrary object (or even the user's hand etc.) is left stuck in the middle of the gripper's fingers due to inconsistent
                # system states/erroneus inter-node communication. The fact that the timer below is alive works also as a signal in robot motion done
                # callback to trigger the release signal (and shut down the timer) as soon as the robot has stopped.
                max_waiting_time = 2.0
                self.forced_release_timer = rospy.Timer(rospy.Duration(max_waiting_time),
                                                        lambda event: self.start_release_sequence(),
                                                        oneshot=True)
                # We are only concerned about stopping the arm here; any gripper-closing action will be automatically stopped internally when calling 'open_gripper()' later,
                # and on the other hand, we don't even want to stop any ongoing gripper-opening action (since opening the gripper is what we are actually going for here); resending
                # new open_gripper() signal will have minimal inference on any potential ongoing gripper opening - compared to formally stopping the gripper first from this layer -
                # and is seen as the most suitable/simple approach here to ensure that the gripper ends up open as fast as possible
                self.stop_arm_only()
            else:
                rospy.logwarn("[robot_control_node: release_goal_cb] The robot is not stationary! Rejecting the incoming goal.\n")
                result = ReleaseResult()
                result.error_code = NON_STATIONARY_ROBOT
                self.release_action_server.set_aborted(result)
            return
            
        self.start_release_sequence()

    def start_release_sequence(self):
        self.debug_print("Starting the release sequence.")
        self.switch_state(PERFORMING_ACTION, action_to_perform="release")
        self.robot_controller.open_gripper()

    def handover_goal_cb(self):
        rospy.loginfo("[robot_control_node: handover_goal_cb] New handover goal received.\n")
        goal = self.handover_action_server.accept_new_goal()
        if self.state not in [STATIONARY, IDLE]:
            rospy.logwarn("[robot_control_node: handover_goal_cb] The robot is not stationary! Rejecting the incoming goal.\n")
            result = HandoverResult()
            result.error_code = NON_STATIONARY_ROBOT
            self.handover_action_server.set_aborted(result)
            return
        target_pose = goal.pose
        self.start_handover_sequence(handover_pose=target_pose)


    def start_handover_sequence(self, handover_pose):
        self.switch_state(PERFORMING_ACTION, action_to_perform="handover")
        pre_handover_pose = copy.deepcopy(handover_pose)
        pre_handover_pose.position.y -= PRE_HANDOVER_FRONTAL_OFFSET
        pre_handover_pose.position.z += PRE_HANDOVER_HEIGHT_OFFSET
        reachable_handover_pose = self.robot_controller.check_waypoint_reachability(waypoints=[pre_handover_pose, handover_pose])
        if not reachable_handover_pose:
            self.debug_print(f"(start_handover_sequence) Rejecting the handover request due to unreachable handover pose (based "
                             f"on robot_controller.check_waypoint_reachability() output).", level="warn")
            self.handle_handover_sequence(error_code=PLANNING_FAILED)
            return

        self.pending_actions_in_current_sequence.append(ActionCall(function_to_call=self.robot_controller.go_to_ee_pose_target,
                                                                   speed_to_switch_to=HAND_OVER_SPEED,
                                                                   pre_action_feedback="Going to handover pose...",
                                                                   kwargs={'target_pose': handover_pose}))
        self.pending_actions_in_current_sequence.append(ActionCall(function_to_call=self.robot_controller.open_gripper,
                                                                   pre_action_feedback="Opening gripper..."))
        self.pending_actions_in_current_sequence.append(ActionCall(function_to_call=self.robot_controller.go_to_ee_pose_target,
                                                                   pre_action_feedback="Returning to pre-handover pose...",
                                                                   kwargs={'target_pose': pre_handover_pose}))
        
        self.set_cartesian_speed(TRANSFER_SPEED)
        self.handover_action_server.publish_feedback(HandoverFeedback(msg="Going to pre-handover pose..."))
        self.robot_controller.go_to_ee_pose_target(target_pose=pre_handover_pose)

    def look_around_goal_cb(self):
        rospy.loginfo("[robot_control_node: look_around_goal_cb] New look_around goal received.\n")
        goal = self.look_around_action_server.accept_new_goal()
        if self.state not in [STATIONARY, IDLE]:
            rospy.logwarn("[robot_control_node: look_around_goal_cb] The robot is not stationary! Rejecting the incoming goal.\n")
            result = LookAroundResult()
            result.error_code = NON_STATIONARY_ROBOT
            self.look_around_action_server.set_aborted(result)
            return

        self.start_look_around_sequence()
    

    def start_look_around_sequence(self):
        self.switch_state(PERFORMING_ACTION, action_to_perform=LOOK_AROUND)
        self.pending_scout_poses = self.get_scouting_positions()
        self.set_homing_speed() # Moving to home pose is the first step if not already there
        # triggering the first iteration sets the whole sequence running
        self.perform_look_around_iteration()
            
    def common_preempt_cb(self, action_name):
        rospy.loginfo(f"[robot_control_node: common_preempt_cb] Preempt requested for action '{action_name}'.\n")
        self.start_stop_robot_sequence(request_type=SINGLE_ACTION_PREEMPTION, action_to_preempt=LOOK_AROUND)


    
    def get_scouting_positions(self):
        """
        Docstring for get_scouting_positions

        Get a list of scouting positions for the robot to look around. Idea is to cover a wide range of viewpoints
        by varying pitch and yaw angles while keeping roll constant. The robot starts and ends at the home pose.

        :return:
            Description: A list of scouting positions (poses) for the robot.
            Type: list of geometry_msgs/Pose
        """
        pitch_start = 0
        pitch_end = -30
        pitch_n = 3
        yaw_start = 60
        yaw_end = -60
        yaw_n = 3

        scouting_positions = []
        already_at_home = self.at_home_pose()
        self.debug_print(f"(get_scouting_positions) Already at home pose: '{already_at_home}'")
        if not already_at_home:
            scouting_positions.append(ScoutingPose(pose=self.get_home_pose()))

        roll = 180
        for yaw in np.linspace(yaw_start, yaw_end, yaw_n):
            for pitch in np.linspace(pitch_start, pitch_end, pitch_n):
                scouting_pose = self.get_home_pose()
                scouting_pose.orientation = self.coordinate_calculator.get_pose_orientation_from_euler_angles(roll, pitch, yaw, degrees=True)
                scouting_positions.append(ScoutingPose(pose=scouting_pose))

        num_of_poses = len(scouting_positions)

        for i, scouting_pose in enumerate(scouting_positions):
            if i == 0 and not already_at_home:
                scouting_pose.pre_motion_msg = f"Going to scouting position {i + 1}/{num_of_poses} (home position)..."
            else:
                scouting_pose.pre_motion_msg = f"Going to scouting position {i + 1}/{num_of_poses}..."

        scouting_positions.append(ScoutingPose(pose=self.get_home_pose(), pre_motion_msg="Target not found. Returning to home pose."))

        return scouting_positions

    def at_home_pose(self, tolerance_position=0.02, tolerance_orientation=2):
        """
        Docstring for at_home_pose

        Check if the robot is at the home pose.

        :param tolerance_position:
            Description: Positional error tolerance (in meters) to interpret the end effector being at home pose (i.e., the greatest distance the current position is
                         allowed to differ from the official home pose).
            Type: float

        :param tolerance_orientation:
            Description: Orientational error tolerance (in degrees) to interpret the end effector being at home pose (i.e., the greatest roataion the current position is
                         allowed to differ from the official home pose).
            Type: float

        :return:
            Description: True if the robot is at the home pose, False otherwise.
            Type: bool
        """
        current = self.robot_controller.get_current_pose()
        home = self.get_home_pose()

        position_error = self.coordinate_calculator.get_positional_error_from_pose(current, home)
        orientation_error = self.coordinate_calculator.get_rotational_error_from_pose(current, home, return_degrees=True)

        if position_error > tolerance_position or orientation_error > tolerance_orientation:
            rospy.loginfo(f"[at_home_pose] Returning False!\nPosition error: {position_error} (highest allowed: {tolerance_position})\n"
                          f"Orientation error: {orientation_error} (highest allowed: {tolerance_orientation})\n")
            return False

        return True

    def get_home_pose(self):
        """
        Docstring for get_home_pose

        Get the home pose of the robot.

        :return:
            Description: The home pose of the robot.
            Type: geometry_msgs/Pose
        """
        home_pose = Pose()
        home_pose.position.x = 0.4
        home_pose.position.y = 0.0
        home_pose.position.z = 0.7
        home_pose.orientation.x = -1.0
        home_pose.orientation.y = 0.0
        home_pose.orientation.z = 0.0
        home_pose.orientation.w = 0.0
        return home_pose

    def RCN_motion_done_callback(self, error_code, action_id):
        # Note, this is a custom done callback funciton which should not be directly set as 'done_cb' of ROS action.
        # The default format done callback function (taking <state, result> as input arguments) is separatley defined on the robot_controller layer.
        # The direct handling of ExecuteTrajectoryAction is done on that layer and the action states/results are interpretted there such that this
        # node here only needs to deal with custom error codes defined in utilities_common.constants.

        rospy.loginfo(f"[robot_control_node] Received motion execution result for action '{self.action_ids_to_text[action_id]}'.\n")
        if error_code == COMPLETED_SUCCESSFULLY:
            rospy.loginfo("[motion_done_callback] Motion planning and execution succeeded.\n")
        elif error_code == PLANNING_FAILED:
            rospy.logwarn("[motion_done_callback] Motion planning failed.\n")
        elif error_code == NON_STATIONARY_ROBOT:
            rospy.logwarn("[motion_done_callback] Motion request was rejected due to other on-going robot action.\n")
        elif error_code == CLIENT_REQUESTED_CANCEL:
            rospy.logwarn("[motion_done_callback] The on-going motion sequence was stopped due to user cancellation.\n")
        elif error_code == EXECUTION_FAILED:
            rospy.logwarn("[motion_done_callback] Motion execution failed. The control system might need a reset. However, if this "
                          "happend during the process of stopping the gripper, it is expected behavior and the reset is not necessarily needed.\n")
        elif error_code == UNKNOWN_FAULT:
            rospy.logerr("[motion_done_callback] Desired motion not completed due to unknown fault. The unknown fault occured at "
                         "moveit-controller layer and the communication between moveit_controller and robot_control_node functioned "
                         "as expected.\n")
        else:
            rospy.logerr(f"[motion_done_callback] Desired motion not completed due to unknown fault. The robot_contorl_node received unkonwn "
                         f"error code '{error_code}' from moveit_controller.\n")
            
        if self.state in [STOPPING, PREEMPTING_ACTION]:
            # Note that this catches all the action results that are received during stopping. The idea is to ignore everything but
            # the ones signaling that the stopping process has been completed appropriately (both the gripper and the arm are confirmed to
            # be stopped). This way action results that would otherwise seem erroneous (aborted by the server) but that are acceptable
            # during forced stopping do not cause confusion elsewhere in the code.
            self.handle_stop_sequence(error_code, action_id)

        elif self.state == PERFORMING_ACTION and self.on_going_high_level_action == PICK_UP and action_id in [GRASPING, MOVING_ARM]:
            self.handle_pickup_sequence(error_code)

        elif self.state == PERFORMING_ACTION and self.on_going_high_level_action == RELEASE and action_id == OPENING_GRIPPER:
            self.handle_release_sequence(error_code)

        elif self.state == PERFORMING_ACTION and self.on_going_high_level_action == GO_HOME and action_id == MOVING_ARM:
            self.handle_go_home_sequence(error_code)

        elif self.state == PERFORMING_ACTION and self.on_going_high_level_action == HAND_OVER and action_id in [OPENING_GRIPPER, MOVING_ARM]:
            self.handle_handover_sequence(error_code)

        elif self.state == PERFORMING_ACTION and self.on_going_high_level_action == LOOK_AROUND and action_id == MOVING_ARM:
            self.handle_look_around_sequence(error_code)


    def RCN_motion_feedback_callback(self, feedback, action_id):
        # rospy.loginfo(f"[motion_feedback_callback] Motion feedback:\n'{feedback}'\n")
        pass

    def handle_stop_sequence(self, error_code, action_id):
        if error_code == CLIENT_REQUESTED_CANCEL and action_id == MOVING_ARM:
            self.arm_stopping_confirmed = True
        elif error_code == COMPLETED_SUCCESSFULLY and action_id == STOPPING_GRIPPER:
            self.gripper_stopping_confirmed = True

        if self.arm_stopping_confirmed and self.gripper_stopping_confirmed:
            self.handle_stopping_completed()


    def handle_pickup_sequence(self, error_code):
        if error_code != COMPLETED_SUCCESSFULLY:
            self.debug_print(f"(handle_pickup_sequence) Aborting the ongoing pickup action due to failure '{ERROR_CODE_TO_TEXT[error_code]}' on the motion control level.")
            self.pickup_action_server.set_aborted(PickupResult(error_code=error_code))
            self.pending_actions_in_current_sequence.clear()
            self.switch_state(STATIONARY)
            return
        
        if self.pending_actions_in_current_sequence:
            next_action = self.pending_actions_in_current_sequence.pop(0)
            if next_action.pre_action_feedback:
                self.pickup_action_server.publish_feedback(PickupFeedback(msg=next_action.pre_action_feedback))
            if next_action.speed_to_switch_to:
                self.set_cartesian_speed(next_action.speed_to_switch_to)
            # Calling the next low-level action in the higher-level action sequence with rospy timer (since the action server requires this callback to be
            # fully completed before accepting new goals)
            rospy.Timer(rospy.Duration(0.01),
                        lambda event: next_action.function_to_call(**next_action.kwargs),
                        oneshot=True)
        else:
            self.pickup_action_server.set_succeeded(PickupResult(error_code=COMPLETED_SUCCESSFULLY))
            self.switch_state(STATIONARY)

    def handle_go_home_sequence(self, error_code):
        result_out = GoHomeResult()
        result_out.error_code = error_code
        self.go_home_action_server.set_succeeded(result_out)
        self.switch_state(STATIONARY)
    
    def handle_release_sequence(self, error_code):
        result_out = ReleaseResult()
        result_out.error_code = error_code
        self.release_action_server.set_succeeded(result_out)
        self.switch_state(STATIONARY)

    def handle_handover_sequence(self, error_code):
        if error_code != COMPLETED_SUCCESSFULLY:
            self.handover_action_server.set_aborted(HandoverResult(error_code=error_code))
            self.pending_actions_in_current_sequence.clear()
            self.switch_state(STATIONARY)
        elif self.pending_actions_in_current_sequence:
            next_action = self.pending_actions_in_current_sequence.pop(0)
            if next_action.pre_action_feedback:
                self.handover_action_server.publish_feedback(HandoverFeedback(msg=next_action.pre_action_feedback))
            if next_action.speed_to_switch_to:
                self.set_cartesian_speed(next_action.speed_to_switch_to)
            # Calling the next low-level action in the higher-level action sequence with rospy timer (since the action server requires this callback to be
            # fully completed before accepting new goals)
            rospy.Timer(rospy.Duration(0.01),
                        lambda event: next_action.function_to_call(**next_action.kwargs),
                        oneshot=True)
        else:
            self.handover_action_server.set_succeeded(HandoverResult(error_code=COMPLETED_SUCCESSFULLY))
            self.switch_state(STATIONARY)

            
    def set_cartesian_speed(self, speed):
        self.robot_controller.set_cartesian_speed(speed)

    def set_homing_speed(self):
        self.robot_controller.set_scaling_factors(vel=HOMING_VELOCITY_SCALING_FACTOR, acc=HOMING_ACCELERATION_SCALING_FACTOR)

    def set_high_joint_velocity_target_speed(self):
        self.robot_controller.set_scaling_factors(vel=1.0, acc=1.0)

    def set_scouting_speed(self):
        self.robot_controller.activate_cartesian_path_retiming(velocity_scaling_factor=SCOUTING_VELOCITY_SCALING_FACTOR,
                                                               acceleration_scaling_factor=SCOUTING_ACCELERATION_SCALING_FACTOR)
            
    def handle_look_around_sequence(self, error_code):
        if error_code != COMPLETED_SUCCESSFULLY:
            self.look_around_action_server.set_aborted(LookAroundResult(error_code=error_code))
            self.pending_actions_in_current_sequence.clear()
            self.pending_scout_poses.clear()
            self.switch_state(STATIONARY)
            return
        
        if self.pending_scout_poses:
            self.perform_look_around_iteration()
        else:
            self.look_around_action_server.set_succeeded(LookAroundResult(error_code=COMPLETED_SUCCESSFULLY))
            self.switch_state(STATIONARY)
        
    
    def perform_look_around_iteration(self):
        if not self.pending_scout_poses:
            rospy.logerr("[robot_control_node] (perform_look_around_iteration) The function was called from invalid system state! This function should only be called "
                         "when there are scouting position left in 'self.pending_scout_poses'.\n")
            return

        if self.at_home_pose():
            self.set_scouting_speed() # Switchig to scouting speed once the home pose is reached
        
        # Performing a single look-around iteration:
        # 1) publish feedback: 'Waiting for detections...'
        # 2) wait in stationary (but reactive) state for detection time interval
        # 3) publish feedback: 'Going to scouting position i/num_of_poses'
        # 4) go to position i
        next_scouting_pose = self.pending_scout_poses.pop(0)
        self.look_around_action_server.publish_feedback(LookAroundFeedback(msg="Waiting for detections..."))
        rospy.Timer(rospy.Duration(LOOK_AROUND_DETECTION_TIME),
                    lambda event: self.go_to_scouting_pose(next_scouting_pose),
                    oneshot=True)

    
    def go_to_scouting_pose(self, scouting_pose):
        if not (self.state == PERFORMING_ACTION and self.on_going_high_level_action == LOOK_AROUND):
            return
        self.look_around_action_server.publish_feedback(LookAroundFeedback(msg=scouting_pose.pre_motion_msg))
        self.robot_controller.go_to_ee_pose_target(scouting_pose.pose)


    def handle_get_gripper_state(self, req):
        response = GetGripperStateResponse()
        response.gripper_state = self.robot_controller.get_gripper_state()
        return response

    def spin(self):
        rospy.spin()


def main():
    rospy.init_node("robot_control_server")
    try:
        robot_control_server = RobotControlServer()
        robot_control_server.spin()
    except Exception as e:
        rospy.logerr(f"Error occurred: {e}")


if __name__ == "__main__":
    main()

