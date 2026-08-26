#!/usr/bin/env python3

# This is a simple LMPVC compatible robot controller implemented with MoveIt
import rospy
from std_msgs.msg import String
from utilities_main import  HumanFrameCalibrationClient, RobotControlClientAsync
from utilities_common import CoordinateComputationClient
from geometry_msgs.msg import Pose
from actionlib_msgs.msg import GoalStatus
from utilities_common.constants import (
    PLANNING_FAILED,
    EXECUTION_FAILED,
    COMPLETED_SUCCESSFULLY,
    UNKNOWN_FAULT,
    NON_STATIONARY_ROBOT,
    CLIENT_REQUESTED_CANCEL,
    GRASPING_POINT_1a_ID,
    GRASPING_POINT_1b_ID,
    GRASPING_POINT_2a_ID,
    GRASPING_POINT_2b_ID,
    CABLE_HARNESS_ID,
    MIN_Z,
    EE_CAM_ID,
    WRIST_TO_PALM_OFFSET,
    DEFAULT_SHOULDER_WIDTH,
    CABLE_ROBOT_GRIP_TO_HUMAN_GRIP_OFFSET,
    CABLE_HANDOVER_HEIGHT_OFFSET,
    START_HANDOVER_SEQUENCE_CMD,
    START_CALIBRATION_CMD,
    RESTART_CALIBRATION_CMD,
    SKIP_CALIBRATION_CMD,
    COMPLETE_HANDOVER_CMD,
    STOP_CMD,
    GO_HOME_CMD,
    HELLO_CMD,
    FULL_RESET_CMD,
    RELEASE_CMD,
    FORCE_RELEASE_CMD,
    CONTROLLERS_RESTARTED_CMD,
    SYSTEM_STATUS_CMD,
    HELP_CMD,
    YES_CMD,
    NO_CMD
)
# Gripper states
from utilities_common.constants import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    GRIPPER_UNDEFINED,
    GRIPPER_STATE_ID_TO_TEXT
)
# Action names
from utilities_common.constants import(
    GO_HOME,
    PICK_UP,
    STOP_ROBOT,
    RELEASE,
    HAND_OVER,
    LOOK_AROUND
)
from utilities_common.constants import GOAL_STATUS_ID_TO_TEXT
from custom_msgs.msg import SpeechDetection, GestureDetection, DetectionWithKeypoints


SPEECH_CONFIDENCE_THRESHOLD = 0.7
USE_MIN_Z_FOR_GP1 = False

# ROBOT STATES
INITIALIZING = 0
IDLE = 1
CALIBRATING = 2
READY = 3
LOOKING_FOR_GRASPING_POINT = 4
PICKING_UP_CABLE = 5
WAITING_FOR_GESTURE = 6
HANDING_OVER_CABLE = 7
HOMING = 8 # -> back to READY
STOPPING = 9
STOPPED = 10 # stopped in arbitrary pose due to user command
RELEASING_OBJECT = 11
RELEASING_OBJECT_FORCED = 12
RESETTING = 13
FAULT = 14


INITIAL_VISIBILITY_NOTE_TIME_THRESHHOLD = 5.0  # seconds
REPEAT_VISIBILITY_NOTE_INTERVAL = 20.0  # seconds
STOPPING_REQUEST_COOLDOWN_PERIOD = 3.0 # seconds
RELEASE_REQUEST_COOLDOWN_PERIOD = 0.0 # seconds
RETRY_HANDOVER_COOLDOWN_PERIOD = 12.0 # seconds

class GraspingPointTarget:
    def __init__(self, class_id, surrounding_keypoint_ids, grasping_point_id):
        self.class_id = class_id
        self.surrounding_kp_1_id = surrounding_keypoint_ids[0]
        self.surrounding_kp_2_id = surrounding_keypoint_ids[1]
        self.grasping_point_id = grasping_point_id

class ActionCall:
    def __init__(self, action_name, force=False, state_to_switch=None, heads_up_msg=None, goal_kwargs=None):
        self.action_name = action_name
        self.force = force
        self.state_to_switch = state_to_switch
        self.heads_up_msg = heads_up_msg
        self.goal_kwargs = goal_kwargs if goal_kwargs is not None else {}

class MainController:
    """
    This class implements the main control logic for the cable harness co-manipulation system. It is responsible for handling the user commands received from the speech interface,
    considering the visual detections obtained from the CV system, switching between different system states, and sending appropriate goals to the robot controller based on the
    current state and the received perception data. The main control node also handles the feedback and results received from the robot controller and switches the system state
    accordingly.
    """

    def __init__(self):
        self.state = INITIALIZING
        # Initialization of class attributes        
        self.unresolved_hardware_failure = False
        self.fault_msgs = []
        self.time_of_last_stop_request = None
        self.grasping_pose_to_use = None
        self.state_before_forced_release = None
        self.ready_for_harness_detection = False
        self.gp_target_to_find = None
        self.gesture_detected = False
        self.time_of_last_visibility_note = None
        self.silently_stopping = False
        self.time_of_triggering_last_release = None
        self.display_debug_prints = True
        self.time_of_last_complete_human_frame_detection = None
        self.time_of_unreachable_handover_pose_detection = None
        self.manipulated_object_id = CABLE_HARNESS_ID # The only object considered in the current implementation
        self.pickup_motion_started = False
        self.handover_motion_started = False


        self.speech_command_sub = rospy.Subscriber("/speech_commands", SpeechDetection, self.speech_command_callback, queue_size=1)
        self.robot_speech_pub = rospy.Publisher('/robot_speech', String, queue_size=10)
        self.harness_detection_sub = rospy.Subscriber("/harness_pose_estimation/keypoints_2D", DetectionWithKeypoints, self.harness_pose_estimation_callback, queue_size=1)
        self.gesture_detection_sub = rospy.Subscriber("/human_pose_estimation/gesture_detection/filtered", GestureDetection, self.gesture_detection_callback,queue_size=1)
        rospy.loginfo(f"[main_control_node] Initializing HumanFrameCalibrationClient\n")
        self.human_frame_calibration_client = HumanFrameCalibrationClient(feedback_cb=self.calibration_feedback_callback, done_cb=self.calibration_done_callback) 
        rospy.loginfo(f"[main_control_node] Initializing CoordinateComputationClient\n")
        self.coordinate_computation_client = CoordinateComputationClient()

        self.error_code_to_text = {
            COMPLETED_SUCCESSFULLY: "Completed successfully",
            PLANNING_FAILED: "Planning failed",
            EXECUTION_FAILED: "Execution failed",
            UNKNOWN_FAULT: "Unknown fault",
            NON_STATIONARY_ROBOT: "Non-stationary robot",
            CLIENT_REQUESTED_CANCEL: "Client requested cancel"
        }
        rospy.loginfo(f"[main_control_node] Initializing RobotControlClientAsync\n")
        self.robot_control_client = RobotControlClientAsync(MCN_done_cb=self.robot_action_done_cb,
                                                            MCN_feedback_cb=self.robot_action_feedback_cb)
        self.system_state_id_to_text = {FAULT: "FAULT",
                                        INITIALIZING: "INITIALIZING",
                                        IDLE: "IDLE",
                                        CALIBRATING: "CALIBRATING",
                                        READY: "READY",
                                        LOOKING_FOR_GRASPING_POINT: "LOOKING FOR GRASPING POINT",
                                        PICKING_UP_CABLE: "PICKING UP CABLE",
                                        WAITING_FOR_GESTURE: "WAITING FOR GESTURE",
                                        HANDING_OVER_CABLE: "HANDING OVER CABLE",
                                        HOMING: "HOMING",
                                        STOPPED: "STOPPED",
                                        RESETTING: "RESETTING",
                                        RELEASING_OBJECT: "RELEASING OBJECT",
                                        RELEASING_OBJECT_FORCED: "RELEASING OBJECT (FORCED)",
                                        STOPPING: "STOPPING"}
            
        print()
        rospy.logwarn("Initializing the system includes opening the gripper and moving the robot arm to its home position. Do you want to continue? (yes/no)")
        self.say(f"Initializing the system includes opening the gripper and moving the robot arm to its home position. Do you want to continue? Answer "
                 f" 'yes' or 'no'.")
        self.waiting_for_user_response = True
        # Rest of the initialization will be handeled via callbacks ance the user gives verificatiion for moving the robot
            
    def shutdown(self, shutdown_msg):
        rospy.logwarn(f"Shutting down the node! Reason: '{shutdown_msg}'")
        self.say(f"Shutting down the node! Reason: '{shutdown_msg}'")
        rospy.signal_shutdown(shutdown_msg)
        raise SystemExit(shutdown_msg)
    
    def update_manipulated_object(self, object_id):
        valid_object_ids = [CABLE_HARNESS_ID] # The only object considered in the current implementation
        if object_id not in valid_object_ids:
            rospy.logerr(f"[main_control_node] (update_manipulated_object) Invalid function call with 'object_id'='{object_id}'! Valid "
                         f"'object_id' values are {valid_object_ids}.\n")
            return
        self.manipulated_object_id = object_id
    
    def start_robot_initialization(self):
        self.say(f"Initializing the system. Please wait!")
        rospy.loginfo("[main_control_node] Initializing the system. Starting by opening the gripper...\n")
        self.robot_control_client.send_goal(RELEASE)

    def reset_attributes(self, soft_reset=False):
        self.grasping_pose_to_use = None
        self.ready_for_harness_detection = False
        self.gp_target_to_find = None
        self.gesture_detected = False
        self.waiting_for_user_response = False
        self.pickup_motion_started = False
        self.handover_motion_started = False
        if soft_reset:
            return
        self.unresolved_hardware_failure = False # Note that this should have already been reset from True to False via CONTROLLERS_RESTARTED_CMD command
        self.fault_msgs = []
        self.time_of_last_stop_request = None
        self.time_of_last_visibility_note = None
        self.time_of_last_complete_human_frame_detection = None
        self.time_of_unreachable_handover_pose_detection = None
        self.state_before_forced_release = None
        previous_val = self.silently_stopping
        self.silently_stopping = False
        self.debug_print(f"Switching from 'silently_stopping={previous_val}' to 'silently_stopping={self.silently_stopping}'.", importance_level="warn")
        self.time_of_triggering_last_release = None
        self.manipulated_object_id = CABLE_HARNESS_ID

    def calibration_feedback_callback(self, feedback):
        if self.state == CALIBRATING:
            rospy.loginfo(f"[calibration_feedback_callback] Received calibration feedback:\n---\n{feedback}\n---\n")
            self.say(feedback.user_instructions)
        else:
            rospy.logwarn(f"[calibration_feedback_callback] Received calibration feedback while while in inappropriate system state!\n"
                          f"    current system state: '{self.system_state_id_to_text[self.state]}'\n"
                          f"    received feedback:\n---\n{feedback}\n---\n")

    def calibration_done_callback(self, status, result):
        if self.state == CALIBRATING and result.calibrated_normally:
            self.say(f"The system is now ready to start a new task.")
            self.switch_state(READY)
        elif self.state == CALIBRATING and result.skipped:
            self.say(f"The system is now ready to start a new task.")
            self.switch_state(READY)
        elif self.state == RESETTING and result.reset:
            self.say(f"System reset completed successfully! The system is now in '{self.system_state_id_to_text[IDLE]}' state. Use the "
                     f"'{HELP_CMD}' command to obtain further instructions on how to proceed from here.")
            # Executing the full reset
            self.reset_attributes(soft_reset=False)
            self.switch_state(IDLE)
        elif self.state == FAULT and status == GoalStatus.PREEMPTED:
            rospy.logwarn(f"[calibration_done_callback] Calibration process was preempted during execution.\n")
        else:
            rospy.logwarn(f"[calibration_done_callback] Received unexpected result from human frame calibration server!\n"
                          f"    system state: '{self.system_state_id_to_text[self.state]}'\n"
                          f"    received goal status: '{GOAL_STATUS_ID_TO_TEXT[status]}'\n"
                          f"    received result:\n---\n{result}\n---\n")

    def robot_action_feedback_cb(self, feedback, action_name):
        rospy.loginfo(f"[main_control_node: robot_control_feedback_callback] Feedback received from action '{action_name}':\n{feedback}.\n")
        if action_name == LOOK_AROUND and self.state == LOOKING_FOR_GRASPING_POINT:
            # Look around feedback is provided each time the robot has reached a new scouting position and stays stationary for a while
            # to allow accurate detections, and correspondingly, each time the robot starts moving again (towards the next scouting position)
            # during which the harness pose estimation results should be ignored.
            if feedback.msg == "Waiting for detections...":
                self.ready_for_harness_detection = True
            else:
                self.ready_for_harness_detection = False
        elif action_name == PICK_UP and self.state == PICKING_UP_CABLE:
            if feedback.msg == "Going to pre-grasp pose...":
                self.pickup_motion_started = True
        elif action_name == HAND_OVER and self.state == HANDING_OVER_CABLE:
            if feedback.msg == "Going to pre-handover pose...":
                self.handover_motion_started = True
            

    def robot_action_done_cb(self, error_code, action_name):
        error_code_txt = self.error_code_to_text.get(error_code, '!!! UNKNOWN CODE !!!')
        rospy.loginfo(f"[main_control_node: robot_control_done_callback] Action '{action_name}' completed with code "
                      f"'{error_code_txt}'.\n")
        # Early returns
        if self.state == INITIALIZING:
            if action_name == RELEASE:
                if error_code == COMPLETED_SUCCESSFULLY:
                    rospy.loginfo("[main_control_node] Gripper opened successfully. Moving the robot to its home position...\n")
                    self.robot_control_client.send_goal(GO_HOME)
                else:
                    self.shutdown(f"Failed to open the gripper during initialization! Received error code: '{error_code_txt}'.")
            elif action_name == GO_HOME:
                if error_code == COMPLETED_SUCCESSFULLY:
                    self.switch_state(IDLE)
                    rospy.loginfo("[main_control_node] Initial robot homing completed successfully. Node initialization completed!\n")
                    self.say(f"System initialization completed successfully! Use the '{HELP_CMD}' command to obtain instructions on how to proceed.")
                else:
                    self.shutdown(f"Failed to home the robot during initialization! Received error code: '{error_code_txt}'.")
            else:
                self.shutdown(f"Unexpected result during robot initialization! Action: '{action_name}', error code: '{error_code_txt}'.")
            return

        if self.state == STOPPING:
            if action_name == STOP_ROBOT:
                self.time_of_last_stop_request = None
                if error_code == COMPLETED_SUCCESSFULLY:
                    self.switch_state(STOPPED)
                    gripper_state = self.get_gripper_state()
                    if gripper_state == GRIPPER_OPEN:
                        self.say(f"The robot and the ongoing handover sequence have been stopped successfully. Use the '{GO_HOME_CMD}' command to "
                                 f"return the robot to its home position and make the system ready for new tasks.")
                    elif gripper_state == GRIPPER_CLOSED:
                        self.say(f"The robot and the ongoing handover sequence have been stopped successfully. Use the '{RELEASE_CMD}' command to open the gripper "
                                 f"before homing the robot.")
                    elif gripper_state == GRIPPER_UNDEFINED:
                        self.say(f"The robot and the ongoing handover sequence have been stopped successfully. The gripper state is currently undefined. Use the "
                                 f"'{RELEASE_CMD}' command to ensure that the gripper is fully open before homing the robot.")
                    else:
                        self.switch_state(FAULT, fault_msg=f"Detected unexpected gripper state '{gripper_state}' after stopping the robot.")
                        self.say(f"Error detected! Received an unexpected gripper state from the robot controller. Switching to '{self.system_state_id_to_text[FAULT]}' "
                                 f"state. Use the '{HELP_CMD}' command to obtain further instructions.")             
                else:
                    self.switch_state(FAULT, fault_msg=f"Stopping the robot failed with error code '{error_code_txt}'.", hardware_failure=True)
                    self.say(f"Stopping the robot failed. Switching to '{self.system_state_id_to_text[FAULT]}' state. Use the '{HELP_CMD}' command to obtain "
                             f"further instructions.")
            else:
                if error_code != CLIENT_REQUESTED_CANCEL:
                    rospy.logwarn(f"[main_control_node] (robot_action_done_cb) Received unexpected result for '{action_name}' action while in '{self.system_state_id_to_text[STOPPING]}' "
                                  f"state! The received error code: '{error_code_txt}'.")
                else:
                    pass # "Catching" and ignoring all the normal preemptions during the stopping process
            return
        
        if self.state == FAULT and self.silently_stopping:
            if action_name == STOP_ROBOT:
                self.time_of_last_stop_request = None
                if error_code == COMPLETED_SUCCESSFULLY:
                    previous_val = self.silently_stopping
                    self.silently_stopping = False
                    self.debug_print(f"Switching from 'silently_stopping={previous_val}' to 'silently_stopping={self.silently_stopping}'.", importance_level="warn")
                else:
                    # Note that this structure keeps the system continuously trying to stop the robot untill the stopping process is completed successfully
                    # (the fault-switch automatically triggers 'silent stopping' process)
                    self.switch_state(FAULT, fault_msg=f"Stopping the robot failed with error code '{error_code_txt}'.", hardware_failure=True)
            else:
                if error_code != CLIENT_REQUESTED_CANCEL:
                    rospy.logwarn(f"[main_control_node] (robot_action_done_cb) Received unexpected result for '{action_name}' action while in '{self.system_state_id_to_text[FAULT]}' " 
                                  f"state! The received error code: '{error_code_txt}'.")
                else:
                    pass # "Catching" and ignoring all the normal preemptions during the stopping process
            return
                    
        
        if self.state == RELEASING_OBJECT_FORCED:
            if action_name == RELEASE:
                if error_code == COMPLETED_SUCCESSFULLY:
                    if self.state_before_forced_release == FAULT:
                        self.say(f"Forced release action completed. Returning to '{self.system_state_id_to_text[FAULT]}' state. Use the '{HELP_CMD}' command to obtain further instructions.")
                        self.switch_state(FAULT, fault_msg=f"Returning to '{self.system_state_id_to_text[FAULT]}' state after completing the forced release.", robot_actions_already_handled=True)
                    else:
                        self.say(f"Forced release action completed. Switching to '{self.system_state_id_to_text[FAULT]}' state. Use the '{HELP_CMD}' command to obtain further instructions.")
                        self.switch_state(FAULT, fault_msg=f"Forced release was requested and executed.", robot_actions_already_handled=True)
                    
                else:
                    self.say(f"The forced release action failed! Switching to '{self.system_state_id_to_text[FAULT]}' state. Use the '{HELP_CMD}' command to obtain further instructions.")
                    self.switch_state(FAULT, fault_msg=f"Executing forced release failed.", hardware_failure=True)
            else:
                if error_code != CLIENT_REQUESTED_CANCEL:
                    rospy.logwarn(f"[main_control_node] (robot_action_done_cb) Received unexpected result for '{action_name}' action while in '{self.system_state_id_to_text[RELEASING_OBJECT_FORCED]}' " 
                                  f"state! The received error code: '{error_code_txt}'.")
                else:
                    pass # "Catching" and ignoring all the normal preemptions during the stopping process
            return
        
        if ((self.state not in [HOMING, RESETTING] and action_name == GO_HOME) or
            (self.state != LOOKING_FOR_GRASPING_POINT and action_name == LOOK_AROUND) or
            (self.state != PICKING_UP_CABLE and action_name == PICK_UP) or
            (self.state != HANDING_OVER_CABLE and action_name == HAND_OVER) or
            (self.state != RELEASING_OBJECT and action_name == RELEASE) or
            (self.state != STOPPING and action_name == STOP_ROBOT)):
            rospy.logwarn(f"[main_control_node] (robot_action_done_cb) Received unexpected result for '{action_name}' action while in '{self.system_state_id_to_text[self.state]}' "
                          f"state! The received error code: '{error_code_txt}'.")
            return

        # After the checks above we can assume that the system is in appropriate state for receiving a result from the action defined by 'action_name'. We can
        # also assume that any exceptional/edge case related to stopping or forced release is already been handeled by the code above.

        # Handling situations where the policy is identical for all the actions
        if error_code not in [COMPLETED_SUCCESSFULLY, CLIENT_REQUESTED_CANCEL, PLANNING_FAILED]:
            if error_code == EXECUTION_FAILED:
                self.say(f"Motion execution failure occured during robot action. Switching to '{self.system_state_id_to_text[FAULT]}' state. See logs for details "
                         f"and use '{HELP_CMD}' command to obtain further instructions.")
                self.switch_state(FAULT, fault_msg=f"'{action_name}' action failed due to motion execution failure.", hardware_failure=True)
            elif error_code == UNKNOWN_FAULT:
                self.say(f"An unknown fault occured during robot action. Switching to '{self.system_state_id_to_text[FAULT]}' state. See logs for details and use "
                         f"'{HELP_CMD}' command to obtain further instructions.")
                self.switch_state(FAULT, fault_msg=f"'{action_name}' action failed due to unknown fault.")
            elif error_code == NON_STATIONARY_ROBOT:
                self.say(f"Error! Detected overlapping robot action requests. Switching to '{self.system_state_id_to_text[FAULT]}' state. See logs for details and "
                         f"use '{HELP_CMD}' command to obtain further instructions.")
                self.switch_state(FAULT, fault_msg=f"'{action_name}' action failed due to robot being in non-stationary state when calling the action.")                
            else:
                rospy.logwarn(f"[main_control_node] (robot_action_done_cb) Received unexpected result for '{action_name}' action while in '{self.system_state_id_to_text[self.state]}' state! "
                              f"The received error code: '{error_code_txt}'.")
            return
        
        # Checking the cases where motion planning failed. Note, that this does not mean hardware error nor require the control system to be restarted; this means
        # that the target pose that was sent to the robot was interpreted as unreachable, and by returning the error code 'PLANNING_FAILURE' the control system tells
        # us that the pose was not even tried to be reached by the physical robot but it was rather recognized as impossible pose already at the planning level,
        # avoiding the actual hardware failure. For actions with constant motion trajectories/movement patterns that are not dependent of the user's actions or the
        # environmental state, this is unexpected behavior; for actions where the required trajectory depends on the user's actions or the environmental state, this
        # can be expected behavior (i.e., if the grasping point on the cable harness is detected but physically unreachable, or if the detected user's wrist coordinate
        # during handover is physically unreachable).
        if error_code == PLANNING_FAILED:
            if action_name in [GO_HOME, LOOK_AROUND, RELEASE]: # Unexpected behavior
                self.say(f"Unexpected motion planning failure during '{action_name}' action. Switching to '{self.system_state_id_to_text[FAULT]}' state. See logs for details "
                         f"and use '{HELP_CMD}' command to obtain further instructions.")
                self.switch_state(FAULT, fault_msg=f"'{action_name}' action (where the target trajectories should be constant and feasible) failed due to motion planning failure.")
            elif action_name == PICK_UP:
                if not self.pickup_motion_started:
                    # This is the expected point to detect potentially unreachable grasp or pre-grasp pose
                    self.say(f"The detected grasping point is unreachable to the robot. Please move the cable harness to a reachable position.")
                    self.start_homing()
                else:
                    # The motion planning/control logic has failed if unrechable grasp pose is detected only after the robot has started moving towards the pre-grasp pose
                    self.say(f"Unexpected motion planning failure. Switching to '{self.system_state_id_to_text[FAULT]}' state. See logs for details "
                             f"and use '{HELP_CMD}' command to obtain further instructions.")
                    self.switch_state(FAULT, fault_msg=f"Motion planning failure occured during '{PICK_UP}' action after the robot had already started moving towards"
                                      f"the pre-grasp pose. I.e., the motion planning/control system failed to detect unreachable grasp pose beforehand.")
            elif action_name == HAND_OVER:
                if not self.handover_motion_started:
                    # This is the expected point to detect potentially unreachable handover or pre-handover pose
                    self.say(f"The handover pose determined by the user's hand position is unreachable. Please move your hand to a reachable position.")
                    self.time_of_unreachable_handover_pose_detection = rospy.get_time()
                    self.switch_state(WAITING_FOR_GESTURE)
                else:
                    # The motion planning/control logic has failed if unrechable handover pose is detected only after the robot has started moving towards the pre-handover pose
                    self.say(f"Unexpected motion planning failure. Switching to '{self.system_state_id_to_text[FAULT]}' state. See logs for details "
                             f"and use '{HELP_CMD}' command to obtain further instructions.")
                    self.switch_state(FAULT, fault_msg=f"Motion planning failure occured during '{HAND_OVER}' action after the robot had already started moving towards"
                                      f"the pre-handover pose. I.e., the motion planning/control system failed to detect unreachable handover pose beforehand.")
            else:
                # Note that the STOP_ROBOT action is already handeled earlier in the funciton and thus any result related to it should never reach this part of the code
                self.say(f"Error detected! A result was received from an action with unexpected name. Switching to '{self.system_state_id_to_text[FAULT]}' state. "
                        f"See logs for details and use '{HELP_CMD}' command to obtain further instructions.")
                self.switch_state(FAULT, fault_msg=f"Received result with unexpected action name!\n"
                                f"action_name: '{action_name}'\nerror_code: '{self.error_code_to_text[error_code]}'\n")
            return

        # At this point we can assume that the error code is either COMPLETED_SUCCESSFULLY or CLIENT_REQUESTED_CANCEL. Note, that LOOK_AROUND is the only
        # action that should ever be cancelled during the standard process flow (the system cancels it internally once the target grasping point is detected).
        # All the other cancellations are due to 'stop' or 'force release' commands received from the user or fault-switch-triggered stopping requests sent 
        # by the system internally; all of these three cases are already handeled earlier in the function. Thus, any CLIENT_REQUESTED_CANCEL error code related
        # to some other action than LOOK_AROUND is unexpected at this point.
        if error_code == CLIENT_REQUESTED_CANCEL and action_name != LOOK_AROUND:
            rospy.logwarn(f"[main_control_node] (robot_action_done_cb) Received unexpected cancellation for '{action_name}' action while in '{self.system_state_id_to_text[self.state]}' state! "
                          f"The received error code: '{error_code_txt}'.")
            return

        # At this point we can assume that the action was completed successfully or was cancelled internally by the system in case of LOOK_AROUND action
        # (which again is expected behavior). Now we can handle the expected results for each action and lastly check for unexpected action name.
        if action_name == GO_HOME:
            if self.state == HOMING:
                self.say("Homing completed successfully. The system is now ready for starting a new handover sequence.")
                self.reset_attributes(soft_reset=True)
                self.switch_state(READY)
            elif self.state == RESETTING:
                # self.reset_human_pose_estimation_node()
                self.reset_attributes(soft_reset=False)
                self.switch_state(READY)
        elif action_name == LOOK_AROUND:
            if error_code == COMPLETED_SUCCESSFULLY:
                if self.grasping_pose_to_use is None: # The look-around sequence was completed to the end since the grasping point was not found
                    self.say("The target grasping point was not detected. Please make sure that the cable harness is clearly visible to the robot.")
                    self.switch_state(READY)
                else:
                    self.say(f"Error detected! Unexpected action result was received from the robot controller given the current system state. Switching to "
                             f"'{self.system_state_id_to_text[FAULT]}' state. See logs for details and use '{HELP_CMD}' command to obtain further instructions.")
                    self.switch_state(FAULT, fault_msg=f"'{LOOK_AROUND}' action ended in unexpected way. The action was completed to the end which should only "
                                      f"happen if the grasping point target is not detected. However, at the time of completing the action the 'grasping_pose_to_use' "
                                      f"variable was set to non-None value:\n---\n{self.grasping_pose_to_use}\n---\nThis indicates that the '{LOOK_AROUND}' "
                                      f"sequecne was not appropriately stopped at the time of detecting the grfault_msg=f""asping point or that the latest "
                                      f"'grasping_pose_to_use' value (from earlier '{LOOK_AROUND}' sequence) has not been appropriately erased.")
            elif error_code == CLIENT_REQUESTED_CANCEL:
                if self.grasping_pose_to_use is not None: # The look-around sequence was internally aborted since the target grasping point was found
                    # self.say("Grasping point detected. Starting the cable pickup.")
                    self.say("Grasping point detected.")
                    self.start_pickup(grasping_pose=self.grasping_pose_to_use)
                    self.grasping_pose_to_use = None
                else:
                    self.say(f"Error detected! Unexpected action result was received from the robot controller given the current system state. Switching to "
                             f"'{self.system_state_id_to_text[FAULT]}' state. See logs for details and use '{HELP_CMD}' command to obtain further instructions.")
                    self.switch_state(FAULT, fault_msg=f"'{LOOK_AROUND}' action ended in unexpected way. The action was cancelled in the middle of its execution "
                                      f"even though 'grasping_pose_to_use' has a None value indicating that the target grasping point was not found during the "
                                      f"'{LOOK_AROUND}' sequence.")
           
        elif action_name == PICK_UP:
            self.say("Pickup completed successfully. Waiting for the handover gesture.")
            self.switch_state(WAITING_FOR_GESTURE)
        elif action_name == HAND_OVER:
            self.update_manipulated_object(CABLE_HARNESS_ID) # Always updating back to the default case once the handover is completed
            self.say("Handover completed successfully. Returning to home position.")
            self.start_homing()
        elif action_name == RELEASE:
            self.say(f"Release completed successfully. The robot can now be returned to its home position using the '{GO_HOME_CMD}' command.")
            self.switch_state(STOPPED)
        else:
            # Note that the STOP_ROBOT action is already handeled earlier in the funciton and thus any result related to it should never reach this part of the code
            self.say(f"Error detected! A result was received from an action with unexpected name. Switching to '{self.system_state_id_to_text[FAULT]}' state. "
                     f"See logs for details and use '{HELP_CMD}' command to obtain further instructions.")
            self.switch_state(FAULT, fault_msg=f"Received result with unexpected action name!\n"
                              f"action_name: '{action_name}'\nerror_code: '{self.error_code_to_text[error_code]}'\n")
   
    def switch_state(self, new_state, fault_msg=None, hardware_failure=False, allow_fault_escape=False, temporary_switch=False, robot_actions_already_handled=False):

        if new_state is None:
            return
        
        if self.state == new_state and self.state != FAULT:
            rospy.logwarn(f"Ignoring irrelevant/redundant state switch from '{self.system_state_id_to_text[self.state]}' to '{self.system_state_id_to_text[new_state]}'.\n")
            return

        if not new_state in self.system_state_id_to_text:
            self.switch_state(FAULT, fault_msg=f"Attempted to switch to unknown system state '{new_state}'.")
            return
        
        if self.state == RELEASING_OBJECT_FORCED and new_state != FAULT:
            rospy.logerr(f"[switch_state] Invalid state switch attempt from '{self.system_state_id_to_text[RELEASING_OBJECT_FORCED]}' to '{self.system_state_id_to_text[new_state]}'. "
                         f"'{self.system_state_id_to_text[FAULT]}' is the only allowed state to switch form '{self.system_state_id_to_text[RELEASING_OBJECT_FORCED]}'.\n")
            return
        
        if new_state == FAULT and not fault_msg:
            fault_msg = "Unknown fault (the reason was not provided during the state switch)."
        
        if self.state == FAULT:
            if new_state == FAULT:
                if hardware_failure:
                    fault_msg += " (Hardware failure detected! Hardware/robot-controller reset is needed.)"
                if self.unresolved_hardware_failure or hardware_failure:
                    self.unresolved_hardware_failure = True                
                rospy.logerr(f"[switch_state] Additional fault occurred while already in FAULT state.\n"
                                f"Reason: '{fault_msg}'\n")
                self.fault_msgs.append(fault_msg)

            else:
                valid_fault_escape_states = [RELEASING_OBJECT_FORCED, RESETTING]
                valid_fault_escape_states_str = [self.system_state_id_to_text[s] for s in valid_fault_escape_states]
                if new_state in valid_fault_escape_states and allow_fault_escape:
                    if not temporary_switch:
                        self.fault_msgs = []
                        rospy.loginfo(f"[switch_state] Switching to state '{self.system_state_id_to_text[new_state]}'. Cleared fault history.\n")
                    else:
                        self.fault_msgs.append(f"Temporarily switching the state from 'FAULT' to '{self.system_state_id_to_text[new_state]}'.")
                        rospy.loginfo(f"[switch_state] Temporarily switching the state from '{self.system_state_id_to_text[FAULT]}' to '{self.system_state_id_to_text[new_state]}'. Keeping fault history.\n")
                    self.state = new_state
                else:
                    rospy.logerr(f"[switch_state] Invalid state switch attempt with input arguments:\n"
                                 f"    new_state='{self.system_state_id_to_text[new_state]}'\n"
                                 f"    allow_fault_escape='{allow_fault_escape}'\n\n"
                                 f"The 'FAULT' state can only be escaped to the following states: {valid_fault_escape_states_str} with "
                                 f"allow_fault_escape='True'.\n")
                    
        else:
            if new_state == FAULT:
                self.state = FAULT
                if hardware_failure:
                    fault_msg += " (Hardware failure detected! Hardware/robot-controller reset is needed.)"
                if self.unresolved_hardware_failure or hardware_failure:
                    self.unresolved_hardware_failure = True
                self.fault_msgs.append(fault_msg)
                self.abort_any_ongoing_calibration_action()
                if not robot_actions_already_handled:
                    rospy.logerr(f"[switch_state] Switching to FAULT state and stopping all the ongoing actions!\n"
                                 f"Reason: '{fault_msg}'\n")
                    self.stop_robot()
                else:
                    rospy.logerr(f"[switch_state] Switching to FAULT state!\n"
                                 f"Reason: '{fault_msg}'\n")
            
            else:
                rospy.loginfo(f"[switch_state] Switching states from '{self.system_state_id_to_text[self.state]}' "
                      f"to '{self.system_state_id_to_text[new_state]}'.\n")
                self.state = new_state

    def abort_any_ongoing_calibration_action(self):
        self.human_frame_calibration_client.abort_any_ongoing_calibration_action()
    
    def handle_help_cmd(self):
        if self.state == IDLE:
            self.say(f"The system is currently in '{self.system_state_id_to_text[IDLE]}' state. Please start by calibrating the human pose estimation system by using the '{START_CALIBRATION_CMD} "
                     f"command. Alternatively, the calibration can be skipped, using the default pose estimation parameters instead, by using the '{SKIP_CALIBRATION_CMD}' command.")
        elif self.state == CALIBRATING:
            self.say(f"Calibration in progress. You can restart or skip the calibration process by using '{RESTART_CALIBRATION_CMD}' or '{SKIP_CALIBRATION_CMD}' commands.")
        elif self.state == READY:
            self.say(f"The system is calibrated and ready to start a new task. Use the '{START_HANDOVER_SEQUENCE_CMD}' command to start a new handover sequence. If you want "
                     f"to erase the currently used human pose estimation parameters and reset the system, use '{FULL_RESET_CMD}' command.")
        elif self.state == LOOKING_FOR_GRASPING_POINT:
            self.say(f"The system is currently looking for the target grasping point from the robot's working environment. You can stop the ongoing handover sequence by using the "
                     f"'{STOP_CMD}' command.")
        elif self.state == PICKING_UP_CABLE:
            self.say(f"The system is currently picking up the cable. You can stop the ongoing handover sequence by using the '{STOP_CMD}' command.")
        elif self.state == WAITING_FOR_GESTURE:
            self.say(f"The system is currently waiting for a visual gesture that triggers the handover completion. Please extend your hand in front of your body "
                     f"to signal to the robot that you are ready for receiving the cable. Alternatively, you can use the '{COMPLETE_HANDOVER_CMD}' command to trigger the "
                     f"handover completion. You can stop the ongoing handover sequence by using the '{STOP_CMD}' command.")
        elif self.state == HANDING_OVER_CABLE:
            self.say(f"The system is currently handing over the cable to you. You can stop the ongoing handover sequence by using the '{STOP_CMD}' command.")
        elif self.state == HOMING:
            self.say(f"The robot is currently returning to its home position. You can stop the robot by using the '{STOP_CMD}' command.")
        elif self.state == STOPPING:
            self.say(f"The system is currently in the middle of the process of stopping the robot and the ongoing handover sequence. Please wait. If the stopping process is not "
                     f"completed soon, you can try to repeat the '{STOP_CMD}' command.")
        elif self.state == STOPPED:
            gripper_state = self.get_gripper_state()
            if gripper_state == GRIPPER_OPEN:
                self.say(f"The robot has been stopped due to user request. Use the '{GO_HOME_CMD}' command to return the robot to its home position and make the system ready "
                         f"for new tasks. If you want to perform a complete system reset, use the '{FULL_RESET_CMD}' command.")
            elif gripper_state == GRIPPER_CLOSED:
                self.say(f"The robot has been stopped due to user request. Start by opening the gripper using the '{RELEASE_CMD}' command.")
            elif gripper_state == GRIPPER_UNDEFINED:
                self.say(f"The robot has been stopped due to user request and the gripper state is currently undefined. Start by using the '{RELEASE_CMD}' command to ensure that the gripper "
                         f"is fully open.")
            else:
                self.switch_state(FAULT, fault_msg=f"Detected unexpected gripper state '{gripper_state}' during handling of '{HELP_CMD}' command.")
                self.say(f"Error detected! Received an unexpected gripper state from the robot controller. Switching to '{self.system_state_id_to_text[FAULT]}' state. Repeat the '{HELP_CMD}' "
                         f"command to obtain further instructions on how to recover from the '{self.system_state_id_to_text[FAULT]}' state.")
                         # Repeating the help command once the fault state is activated will trigger 'handle_fault_feedback()' function
        elif self.state == RELEASING_OBJECT:
            self.say(f"The gripper is currently being opened. Please wait for the process to finish.") # Further instructions will be offered automatically when the release process is completed
        elif self.state == RELEASING_OBJECT_FORCED:
            self.say(f"There is a forced release process in progress. Please wait for the gripper to be fully opened.") # Further instructions will be offered automatically when the release process is completed
        elif self.state == RESETTING:
            self.say(f"There is a system reset ongoing. Please wait for the robot to reach its home position and for the human pose estimation system to be reset. You can "
                     f"stop the process by using the '{STOP_CMD}' command.")
        elif self.state == FAULT:
            self.handle_fault_feedback()
        else:
            self.say(f"Error detected! The system is currently in an unknown state. Switching to '{self.system_state_id_to_text[FAULT]}' state. Repeat the '{HELP_CMD}' "
                     f"command to obtain further instructions")
            self.switch_state(FAULT, fault_msg=f"Detected unknown system state '{self.state}' during handling the '{HELP_CMD}' command.")
        
        cmd_list = self.get_cmd_list()
        rospy.loginfo(cmd_list)

    def get_cmd_list(self):
        cmd_list = f"\n---------- LIST OF ALL THE POSSIBLE COMMANDS ----------\n"
        cmd_list += f"\n'{HELLO_CMD}': The robot will greet the user and report the current system state; easy way to check that the system is running and responsive.\n"
        cmd_list += f"\n'{HELP_CMD}': The robot will list all the possible commands and their descriptions as text and inform the user about the possible/recommended actions in " \
                    f"the current system state by speech.\n"
        cmd_list += f"\n'{SYSTEM_STATUS_CMD}': The current system state ('{self.system_state_id_to_text[IDLE]}', '{self.system_state_id_to_text[READY]}', '{self.system_state_id_to_text[HOMING]}', " \
                    f"etc.) is reported via speech generation and overall system status including more detailed information such as potential fault messages and gripper state is logged as text.\n"
        cmd_list += f"\n'{START_CALIBRATION_CMD}': The robot will start the human frame calibration process needed for user pose estimation. This (or skipping the calibraiton process with " \
                    f"'{SKIP_CALIBRATION_CMD}') needs to be done as a first task after starting (or resetting) the system to go from '{self.system_state_id_to_text[IDLE]}' state to " \
                    f"'{self.system_state_id_to_text[READY]}' state.\n"
        cmd_list += f"\n'{SKIP_CALIBRATION_CMD}': The robot will skip the human frame calibration process and use default parameters for user pose estimation instead. This can be used as a quick way " \
                    f"to go from '{self.system_state_id_to_text[IDLE]}' state to '{self.system_state_id_to_text[READY]}' state without doing the calibration. However, skipping the calibration might " \
                    f"lead to compromised performance on user pose estimation.\n"
        cmd_list += f"\n'{RESTART_CALIBRATION_CMD}': The robot will restart ongoing human frame calibration process. I.e., the command can only be used when in " \
                    f"'{self.system_state_id_to_text[CALIBRATING]}' state. Should be used in a case that flawed measurements occur during the calibration, possibly making the process get stuck.\n"
        cmd_list += f"\n'{START_HANDOVER_SEQUENCE_CMD}': The robot will start the cable handover sequence (the main high-level task the system is built for). To start the handover sequence, the " \
                    f"system must be in '{self.system_state_id_to_text[READY]}' state (i.e., calibrated, robot in home position, no other actions ongoing).\n"
        cmd_list += f"\n'{COMPLETE_HANDOVER_CMD}': This command can be used to override the gesture-detection-based handover once the robot has picked up the cable and is waiting for the triggering " \
                    f"visual gesture from the user. In this case, the handover is completed using a default handover position instead of visually detected position of the user's hand.\n"
        cmd_list += f"\n'{GO_HOME_CMD}': The robot will return to its predefined home position. This requires stopping any ongoing tasks and/or robot actions first.\n"
        cmd_list += f"\n'{STOP_CMD}': The robot and the potential ongoing handover sequence is immediately stopped. After using this command, the gripper needs to be fully opened (if not already) " \
                    f"and the robot needs to be returned to its home position - which includes performing a 'soft reset' to the system - before assigning any new tasks for the system.\n"
        cmd_list += f"\n'{RELEASE_CMD}': The robot will release any held object by opening the gripper. The command can and should be used after the robot has been stopped - using the '{STOP_CMD}' " \
                    f"command - in a position where the gripper is not fully open. Note that the system refuses to send any arm motion signals - such as robot homing - to the robot if the gripper " \
                    f"state is left as 'closed' or 'undefined' before using this command to fully open the gripper.\n"
        cmd_list += f"\n'{FORCE_RELEASE_CMD}': In contrast to the standard '{RELEASE_CMD}' command, this command can be used at any process stage regardless of the internal system state to improve user " \
                    f"safety by avoiding situations where something is left stuck in between the gripper's fingers while the robot refuses to open the gripper due to inconsistent internal state " \
                    f"indicating that the gripper is already open. When using this command, the robot (and any ongoing task sequence) is first stopped, after which a forced release signal is sent " \
                    f"to the robot. Using this command will always lead the system to end up in '{self.system_state_id_to_text[FAULT]}' state, recovering from which requires a complete system reset. " \
                    f"This command is needed as part of the recovery process if the system ends up in '{self.system_state_id_to_text[FAULT]}' state with gripper closed (or in undefined state).\n"
        cmd_list += f"\n'{FULL_RESET_CMD}': The main orchestration system is fully reset. This command can be used to recover the system from '{self.system_state_id_to_text[FAULT]}' state when no " \
                    f"unresolved hardware failures are present (and the gripper has already been fully opened). The reset process includes returning the robot to its home position, resetting all " \
                    f"the internal attributes related to the ongoing tasks, erasing the calibrated human measurements used in user pose estimation, and switching the system state back to " \
                    f"'{self.system_state_id_to_text[IDLE]}'.\n"
        cmd_list += f"\n'{CONTROLLERS_RESTARTED_CMD}': This command is used to notify the system that the robot controllers have been restarted via Franka Desk after a hardware failure leading to " \
                    f"'{self.system_state_id_to_text[FAULT]}' state. After using this command, the system will clear the internal 'unresolved hardware failure' flag and provide guidance on the " \
                    f"next steps needed to recover the system from '{self.system_state_id_to_text[FAULT]}' state.\n"
        cmd_list += f"\n-------------------------------------------------------\n"
        return cmd_list
        
    def handle_controllers_restarted_cmd(self):
        if self.state == FAULT and self.unresolved_hardware_failure:
            self.unresolved_hardware_failure = False
            self.say(f"Resetting the internal hardware status.")
            self.handle_fault_feedback()
        else:
            self.say(f"The system is not currently in the '{self.system_state_id_to_text[FAULT]}' state due to unresolved hardware failure. Ignoring the command.\n")
            rospy.logwarn(f"[handle_controllers_restarted_cmd] Unexpected system status for receiving '{CONTROLLERS_RESTARTED_CMD}' command. The command should only be used to notify "
                          f"the system about controllers being restarted when in '{self.system_state_id_to_text[FAULT]}' state due to unresolved hardware failure. "
                          f"See the complete system status below.\n")
            self.display_complete_system_status()
        

    def handle_fault_feedback(self):
        if self.state != FAULT:
            rospy.logerr(f"[handle_fault_feedback] The funciton was called from invalid system state: '{self.system_state_id_to_text[self.state]}'! This funciton should only be called from "
                         f"'FAULT' state. Making early return.")
            return
        if self.unresolved_hardware_failure:
            self.say(f"The system is currently in 'FAULT' state due to hardware failure. Before any further actions, the control system needs to be restarted. "
                     f"Start by resetting the robot controllers via Franka Desk and restarting all the robot control nodes. "
                     f"After this, use '{CONTROLLERS_RESTARTED_CMD}' command to notify the system that the controllers "
                     f"have been restarted.")
        else:
            gripper_state = self.get_gripper_state()
            if gripper_state == GRIPPER_CLOSED:
                self.say(f"The system is currently in 'FAULT' state with closed gripper and no unresolved hardware errors. Before any further actions, the "
                         f"system needs to be recovered. To recover the system, start by using the '{FORCE_RELEASE_CMD}' command to open the gripper.")
            elif gripper_state == GRIPPER_UNDEFINED:
                self.say(f"The system is currently in 'FAULT' state with undefined gripper state and no unresolved hardware errors. Before any further actions, the "
                         f"system needs to be recovered.  To recover the system, start by using the '{FORCE_RELEASE_CMD}' command to fully open the gripper. ")
            elif gripper_state == GRIPPER_OPEN:
                self.say(f"The system is currently in 'FAULT' state with open gripper and no unresolved hardware errors. Before any further actions, the "
                         f"system needs to be recovered. Use the '{FULL_RESET_CMD}' command to reset the system.")
            else:
                rospy.logerr(f"[handle_fault_feedback] Detected unexpected gripper state: '{gripper_state}'!")

    def report_system_status(self):
        self.say(f"Current system state is '{self.system_state_id_to_text.get(self.state, 'unknown')}'. Check logs for details. To obtain further instructions on how to proceed in "
                 f"the current system state, use the '{HELP_CMD}' command.")
        self.display_complete_system_status()

    def display_complete_system_status(self):
        starting_line = "\n----- SYSTEM STATUS INFO -----\n"
        ending_line = "------------------------------\n"
        text_to_log = starting_line
        text_to_log += f"\nCURRENT SYSTEM STATE: '{self.system_state_id_to_text.get(self.state, '!!! UNKNOWN !!!')}'\n"
        text_to_log += f"\nGRIPPER STATE: '{GRIPPER_STATE_ID_TO_TEXT[self.get_gripper_state()]}'\n"
        text_to_log += f"\nUNRESOLVED HARDWARE ERRORS: '{self.unresolved_hardware_failure}'\n"
        text_to_log += f"\nSILENT STOPPING IN PROGRESS: '{self.silently_stopping}'\n"
        if not self.fault_msgs:
            text_to_log += "\nCURRENT FAULT MESSAGE(S): None\n"	
        elif len(self.fault_msgs) == 1:
            text_to_log += "\nCURRENT FAULT MESSAGE(S):\n"
            text_to_log += f"'{self.fault_msgs[0]}'\n"
        else:
            text_to_log += "\nCURRENT FAULT MESSAGE(S):\n"
            for i, msg in enumerate(self.fault_msgs):
                text_to_log += f"{i+1}: '{msg}'\n"
        text_to_log += ending_line
        if self.state == FAULT or self.state not in self.system_state_id_to_text:
            rospy.logerr(text_to_log)
        else:
            rospy.loginfo(text_to_log)
    
    def handle_hello_cmd(self):
        self.say(f"Hello and welcome to use the system! The current system state is: {self.system_state_id_to_text[self.state]}. To obtain further instructions on how to proceed in "
                 f"the current system state, use the '{HELP_CMD}' command.")

    def handle_go_home_cmd(self):

        if self.state == STOPPED:
            self.say(f"Returning to home position.")
            self.start_homing()
        elif self.state in [IDLE, CALIBRATING, READY]:
            self.say("The robot is already at home position. No actions needed.")
        elif self.state in [LOOKING_FOR_GRASPING_POINT, PICKING_UP_CABLE, WAITING_FOR_GESTURE, HANDING_OVER_CABLE]:
            self.say(f"The ongoing handover sequence needs to be stopped with '{STOP_CMD}' command before homing the robot.")
        elif self.state == HOMING:
            self.say("Already homing.")
        elif self.state == RESETTING:
            self.say("There is a reset process already ongoing. Please wait for it to complete.")
        elif self.state == STOPPING:
            self.say("Please wait for the ongoing stopping process to complete before any further actions.")
        elif self.state == RELEASING_OBJECT:
            self.say("Please wait for the ongoing releasing process to complete before any further actions.")
        elif self.state == RELEASING_OBJECT_FORCED:
            self.say(f"The system is currently in the process of forced release. Aftert this, the system needs to be reset before any further actions.")
        elif self.state == FAULT:
            self.handle_fault_feedback()
        else:
            rospy.logwarn(f"[handle_go_home_cmd] Detected unexpected/non-handled system state while handling '{GO_HOME_CMD}' command. See the complete system status below.\n")
            self.display_complete_system_status()

    def handle_start_handover_sequence_cmd(self):
        if self.state == READY:
            self.say("Looking for the target grasping point.")
            self.start_lookaround()
        elif self.state == IDLE:
            self.say(f"The human pose estimation system needs to be calibrated before starting the handover sequence. Use the '{START_CALIBRATION_CMD}' command to start the calibration.")
        elif self.state == CALIBRATING:
            self.say("Please finish the ongoing calibration process before starting the handover sequence.")
        elif self.state in [LOOKING_FOR_GRASPING_POINT, PICKING_UP_CABLE, HANDING_OVER_CABLE]:
            self.say("There's already a handover process ongoing.")
        elif self.state == WAITING_FOR_GESTURE:
            self.say(f"This command is meant for starting the whole handover sequence. Use the '{COMPLETE_HANDOVER_CMD}' command or a visual gesture to complete the ongoing handover sequence.")
        elif self.state == HOMING:
            self.say("Please wait for the homing process to finish before starting a new handover sequence.")
        elif self.state == STOPPING:
            self.say("The ongoing stopping process needs to be completed and the robot needs to be returned to its home position before starting a new handover sequence.")
        elif self.state == STOPPED:
            if self.get_gripper_state() == GRIPPER_OPEN:
                self.say(f"Please use the '{GO_HOME_CMD}' to return the robot to its home position before starting a new handover sequence.")
            else:
                self.say(f"Please use the '{RELEASE_CMD}' command first to fully open the gripper and then use the '{GO_HOME_CMD}' command to return the robot to its home position before starting a new handover sequence.")
        elif self.state == RELEASING_OBJECT:
            self.say(f"Please wait for the ongoing release process to complete and then use the '{GO_HOME_CMD}' command to return the robot to its home position before starting a new handover sequence.")
        elif self.state == RELEASING_OBJECT_FORCED:
            self.say(f"The system is currently in the process of forced release. Aftert this, the system needs to be reset before any further actions.")
        elif self.state == RESETTING:
            self.say(f"Please wait for the resetting process to complete and recalibrate the system before starting a new handover sequence.")
        elif self.state == FAULT:
            self.handle_fault_feedback()
        else:
            rospy.logwarn(f"[handle_start_handover_sequence_cmd] Detected unexpected/non-handled system state while handling '{START_HANDOVER_SEQUENCE_CMD}' command. See the complete system status below.\n")
            self.display_complete_system_status()

    def handle_start_calibration_cmd(self):
        if self.state == IDLE:
            self.say("Starting the calibration of human pose estimation system.")
            self.start_calibration()
        elif self.state == CALIBRATING:
            self.say(f"Calibration is already ongoing. Use the '{RESTART_CALIBRATION_CMD}' command to restart the calibration process.")
        elif self.state in [READY, LOOKING_FOR_GRASPING_POINT, PICKING_UP_CABLE, WAITING_FOR_GESTURE, HANDING_OVER_CABLE, HOMING, STOPPING, STOPPED, RELEASING_OBJECT]:
            self.say(f"The system is already calibrated. If you want to recalibrate, please reset the system first with the '{FULL_RESET_CMD}' command.")
        elif self.state == RELEASING_OBJECT_FORCED:
            self.say(f"The system is currently in the process of forced release. Aftert this, the system needs to be reset before any further actions.")
        elif self.state == RESETTING:
            self.say("Please wait for the resetting process to complete before starting the calibration process.")
        elif self.state == FAULT:
            self.handle_fault_feedback()
        else:
            rospy.logwarn(f"[handle_start_calibration_cmd] Detected unexpected/non-handled system state while handling '{START_CALIBRATION_CMD}' command. See the complete system status below.\n")
            self.display_complete_system_status()

    def handle_restart_calibration_cmd(self):
        if self.state == CALIBRATING:
            self.say("Restarting the calibration.")
            self.start_calibration()
        elif self.state == IDLE:
            self.say(f"There is no ongoing calibration process to restart. Use the '{START_CALIBRATION_CMD}' command to start a calibration process.")
        elif self.state in [READY, LOOKING_FOR_GRASPING_POINT, PICKING_UP_CABLE, WAITING_FOR_GESTURE, HANDING_OVER_CABLE, HOMING, STOPPING, STOPPED, RELEASING_OBJECT]:
            self.say(f"There is no ongoing calibration process to restart. If you want to recalibrate, please reset the system first with the '{FULL_RESET_CMD}' "
                     f"command and then use the '{START_CALIBRATION_CMD}' command to start a new calibration process.")
        elif self.state == RELEASING_OBJECT_FORCED:
            self.say(f"The system is currently in the process of forced release. Aftert this, the system needs to be reset before any further actions.")
        elif self.state == RESETTING:
            self.say(f"There is no ongoing calibration process to restart. Please wait for the resetting process to complete and then use the '{START_CALIBRATION_CMD}' command to start a new calibration process.")
        elif self.state == FAULT:
            self.handle_fault_feedback()
        else:
            rospy.logwarn(f"[handle_restart_calibration_cmd] Detected unexpected/non-handled system state while handling '{RESTART_CALIBRATION_CMD}' command. See the complete system status below.\n")
            self.display_complete_system_status()

    def handle_skip_calibration_cmd(self):
        if self.state in [IDLE, CALIBRATING]:
            self.say("Skipping the calibration of the human pose estimation system and using default parameters instead.")
            self.skip_calibration()
        elif self.state in [READY, LOOKING_FOR_GRASPING_POINT, PICKING_UP_CABLE, WAITING_FOR_GESTURE, HANDING_OVER_CABLE, HOMING, STOPPING, STOPPED, RELEASING_OBJECT]:
            self.say(f"The system is already calibrated. If you want to erase the current calibration results, use the '{FULL_RESET_CMD}' command to reset the system. "
                     f"After the reset, you can use the '{SKIP_CALIBRATION_CMD}' command to skip the calibration process and use the default parameters for the human pose estimation instead.")
        elif self.state == RELEASING_OBJECT_FORCED:
            self.say(f"The system is currently in the process of forced release. Aftert this, the system needs to be reset before any further actions.")
        elif self.state == RESETTING:
            self.say(f"Please wait for the resetting process to complete. Once the system is reset, you can use the '{SKIP_CALIBRATION_CMD}' command to skip "
                     f"the calibration process and use the default parameters for the human pose estimation instead.")
        elif self.state == FAULT:
            self.handle_fault_feedback()
    
    def handle_complete_handover_cmd(self):
        if self.state == WAITING_FOR_GESTURE:
            success, handover_pose = self.get_handover_pose(use_default_pose=True) # 'success' should always be True when using default pose
            self.say("Handing over the cable using default handover position.") # Overriding the gesture detection
            self.complete_handover(handover_pose=handover_pose)
        elif self.state in [IDLE, CALIBRATING, LOOKING_FOR_GRASPING_POINT, PICKING_UP_CABLE, HANDING_OVER_CABLE, HOMING, STOPPING, RELEASING_OBJECT, RESETTING]:
            self.say(f"The system is in inappropriate state for completing the handover. This command should only be used during active handover sequence, right "
                     f"after the robot has picked up the cable and is waiting for the handover trigger from the user in a stationary state. The current system "
                     f"state is '{self.system_state_id_to_text[self.state]}'.")
        elif self.state == RELEASING_OBJECT_FORCED:
            self.say(f"The system is currently in the process of forced release. Aftert this, the system needs to be reset before any further actions.")
        elif self.state == STOPPED:
            self.say(f"The system is in inappropriate state for completing the handover. This command should only be used during active handover sequence, right "
                     f"after the robot has picked up the cable and is waiting for the handover trigger from the user in a stationary state. After stopping the "
                     f"handover sequence with '{STOP_CMD}' command, the cable handover cannot anymore be completed before starting a new handover sequence.")
        elif self.state == READY:
            self.say(f"The system is in inappropriate state for completing the handover. This command should only be used during active handover sequence, right "
                     f"after the robot has picked up the cable and is waiting for the handover trigger from the user in a stationary state. To start a new "
                     f"handover sequence, use the '{START_HANDOVER_SEQUENCE_CMD}' command.")
        elif self.state == FAULT:
            self.handle_fault_feedback()
        else:
            rospy.logwarn(f"[handle_complete_handover_cmd] Detected unexpected/non-handled system state while handling '{COMPLETE_HANDOVER_CMD}' command. See the complete system status below.\n")
            self.display_complete_system_status()
    
    def handle_stop_cmd(self):
        if ((self.time_of_last_stop_request is not None) and
            (rospy.get_time() - self.time_of_last_stop_request < STOPPING_REQUEST_COOLDOWN_PERIOD)):
            rospy.logwarn(f"[handle_stop_cmd] Received a new '{STOP_CMD}' command while the last stopping request was made less than {STOPPING_REQUEST_COOLDOWN_PERIOD} seconds ago. "
                          f"Ignoring the new stop request to avoid potential issues caused by sending multiple stop signals.\n")
            return

        if self.state in [LOOKING_FOR_GRASPING_POINT, PICKING_UP_CABLE, WAITING_FOR_GESTURE, HANDING_OVER_CABLE]:
            self.say("Stopping the robot and the ongoing handover sequence.")
            self.stop_robot()
        elif self.state in [HOMING, RELEASING_OBJECT]:
            self.say("Stopping the robot.")
            self.stop_robot()     
        elif self.state in [RELEASING_OBJECT_FORCED, RESETTING]:
            self.say(f"Stopping the robot and switching to '{self.system_state_id_to_text[FAULT]}' state. Use the '{HELP_CMD}' command to obtain further instructions once the robot appears to be stationary.")
            if self.state == RELEASING_OBJECT_FORCED:
                msg = "Stopping the robot during forced release. Using silently_stopping mode while in FAULT state to execute the stop."
            else: # if self.state == RESETTING:
                msg = "Stopping the robot during system reset. Using silently_stopping mode while in FAULT state to execute the stop."
            # Fault-switch automatically triggers the stop_robot() function with silently_stopping mode enabled
            self.switch_state(FAULT, fault_msg=msg)
        elif self.state in [IDLE, CALIBRATING, READY, STOPPED]:
            self.say(f"The robot appears to be stationary already. Sending the stop signal as a precaution and switching to '{self.system_state_id_to_text[FAULT]}' state. Use the '{HELP_CMD}' command to obtain further instructions once the robot appears to be stationary.")
            # Fault-switch automatically triggers the stop_robot() function with silently_stopping mode enabled
            self.switch_state(FAULT, fault_msg=f"Received a '{STOP_CMD}' command (and sent a stop signal to the robot) while in '{self.system_state_id_to_text[self.state]}' state which should already be stationary state.")
        elif self.state == STOPPING:
            self.say(f"The last stopping process seems to still be in progress. Sending a new stop signal as a precaution and switching to '{self.system_state_id_to_text[FAULT]}' state. Use the '{HELP_CMD}' command to obtain further instructions once the robot appears to be stationary.")
            # Fault-switch automatically triggers the stop_robot() function with silently_stopping mode enabled
            self.switch_state(FAULT, fault_msg=f"Received a new '{STOP_CMD}' command after being in '{self.system_state_id_to_text[STOPPING]}' state already over {STOPPING_REQUEST_COOLDOWN_PERIOD} seconds indicating that the previous stopping process has not been successful.")
        elif self.state == FAULT:
            self.say(f"Sending the stop signal while already in '{self.system_state_id_to_text[FAULT]}' state. Use the '{HELP_CMD}' command to obtain further instructions once the robot appears to be stationary.")
            self.stop_robot()
        else:
            rospy.logwarn(f"[handle_stop_cmd] Detected unexpected/non-handled system state while handling '{STOP_CMD}' command. See the complete system status below.\n")
            self.display_complete_system_status()
    
    def handle_full_reset_cmd(self):
        gripper_state = self.get_gripper_state()
        if self.state in [READY, STOPPED, FAULT, CALIBRATING] and gripper_state == GRIPPER_OPEN:
            self.say("Resetting the system.")
            self.start_system_reset()
        elif self.state == STOPPED:
            self.say(f"The gripper needs to be fully open before starting the system reset. For opening the gripper, please use the '{RELEASE_CMD}' command.")
        elif self.state == FAULT:
            self.say(f"The gripper needs to be fully open before starting the system reset. For opening the gripper while in '{self.system_state_id_to_text[FAULT]}' state, please use the '{FORCE_RELEASE_CMD}' command.")
        elif self.state == IDLE:
            self.say(f"The system is already in '{self.system_state_id_to_text[IDLE]}' state. No reset needed.")
        elif self.state in [LOOKING_FOR_GRASPING_POINT, PICKING_UP_CABLE, WAITING_FOR_GESTURE, HANDING_OVER_CABLE]:
            if gripper_state == GRIPPER_OPEN:
                self.say(f"The ongoing handover sequence needs to be stopped before resetting the system. Please use the '{STOP_CMD}' command to stop the ongoing handover sequence.")
            else:
                self.say(f"The ongoing handover sequence needs to be stopped and the gripper needs to be fully open before resetting the system. "
                         f"Please use the '{STOP_CMD}' and '{RELEASE_CMD}' commands to stop the ongoing handover sequence and open the gripper.")
        elif self.state == HOMING:
            self.say(f"Please wait for the ongoing homing process to complete before resetting the system.")
        elif self.state == STOPPING:
            if gripper_state == GRIPPER_OPEN:
                self.say(f"Please wait for the ongoing stopping process to complete before resetting the system.")
            else:
                self.say(f"Please wait for the ongoing stopping process to complete and then use the '{RELEASE_CMD}' command to fully open the gripper before resetting the system.")
        elif self.state in [RELEASING_OBJECT, RELEASING_OBJECT_FORCED]:
            self.say(f"Please wait for the ongoing release process to complete before resetting the system.")
        elif self.state == RESETTING:
            self.say(f"Already resetting, please wait for the process to complete.")
        else:
            rospy.logwarn(f"[handle_full_reset_cmd] Detected unexpected/non-handled system state while handling '{FULL_RESET_CMD}' command. See the complete system status below.\n")
            self.display_complete_system_status()

    def handle_release_cmd(self):
        gripper_state = self.get_gripper_state()
        if self.state == STOPPED and gripper_state != GRIPPER_OPEN:
            self.say("Releasing the grip.")
            self.start_release()
        elif self.state == FAULT:
            if gripper_state == GRIPPER_OPEN:
                self.say(f"The gripper appears to be open already. Use the '{FORCE_RELEASE_CMD}' command to force the sending of release signal anyway.")
            else:
                self.say(f"Please use the '{FORCE_RELEASE_CMD}' command to open the gripper while in '{FAULT}' state.")
        elif self.state in [RELEASING_OBJECT, RELEASING_OBJECT_FORCED]:
            self.say(f"It seems that there is a release process in progress already. However, if the gripper is not moving, use the '{FORCE_RELEASE_CMD} command "
                     f"to force resending of release signal.")
        elif self.state in [IDLE, CALIBRATING, READY, STOPPED] and gripper_state == GRIPPER_OPEN:
            self.say(f"The gripper seems to be open already. If you want to force a release signal anyway, please use the '{FORCE_RELEASE_CMD}' command.")
        elif ((self.state == PICKING_UP_CABLE and gripper_state in [GRIPPER_CLOSED, GRIPPER_UNDEFINED]) or
              (self.state == WAITING_FOR_GESTURE and gripper_state == GRIPPER_CLOSED)):
              self.say(f"The ongoing handover sequence needs to be stopped with the '{STOP_CMD}' command before releasing the grip.")
        elif self.state in [LOOKING_FOR_GRASPING_POINT, HOMING, PICKING_UP_CABLE] and gripper_state == GRIPPER_OPEN:
            self.say(f"The gripper seems to be open already and the robot is in non-stationary state. If you want to stop the robot and force a release signal, use the '{FORCE_RELEASE_CMD}' command.")
        elif self.state == HANDING_OVER_CABLE:
            self.say(f"The object is released automatically once the handover position is reached. Use the '{FORCE_RELEASE_CMD}' command to stop the robot and send the release signal immediately.")
        elif self.state == STOPPING:
            self.say(f"Please wait for the ongoing stopping process to complete before any further actions. To force a release signal immediately, use the '{FORCE_RELEASE_CMD}' command.")
        elif self.state == RESETTING:
            self.say(f"Please wait for the ongoing system reset to complete before any further actions. To stop the robot and force a release signal immediately, use the '{FORCE_RELEASE_CMD}' command.")
        else:
            rospy.logwarn(f"[handle_release_cmd] Detected unexpected/non-handled system state while handling '{RELEASE_CMD}' command. See the complete system status below.\n")
            self.display_complete_system_status()

    def handle_force_release_cmd(self):
        if self.time_of_triggering_last_release is not None and (rospy.get_time() - self.time_of_triggering_last_release < RELEASE_REQUEST_COOLDOWN_PERIOD):
            rospy.logwarn(f"[handle_force_release_cmd] Received a new '{FORCE_RELEASE_CMD}' command while the last release triggering was made less than {RELEASE_REQUEST_COOLDOWN_PERIOD} seconds ago. "
                          f"Ignoring the new release request to avoid potential issues caused by spamming overlapping release signals with high frequency.\n")
            return
        # The idea of this command is to allow sending of forced release signal regardless of the system state. This is to ensure safety in case of inconsistent system state
        # (when the system thinks that the gripper is currently open but it is actually closed and some object - or even the user's hand - is unintentionally stuck in the middle
        # of the grippers fingers).
        if self.state in [LOOKING_FOR_GRASPING_POINT, PICKING_UP_CABLE, HANDING_OVER_CABLE, HOMING, RESETTING]: # States where the arm motion is stopped first
            self.say("Stopping the robot and sending the forced release signal.")
        else: # States where the arm is (should be) already stationary
            self.say("Sending the forced release signal.")
        self.start_release(force=True)

    def start_system_reset(self):
        # Note that the logic has been modified a bit: now the human pose estimation node is reset only when calling the 'full reset'
        # from states [READY, CALIBRATING]. Otherwise, the current human frame calibration is preserved, the robot is homed, 'self.reset_attributes(soft_reset=False)'
        # is called, and the state is finally switched to READY (instead of IDLE as was done in the old implementation, and as is still done when calling
        # 'full reset' from READY or CALIBRATING states).
        if self.state in [READY, CALIBRATING]:
            self.reset_human_pose_estimation_node()
        elif self.state in [STOPPED, FAULT]:
            self.start_homing(state_to_switch=RESETTING)
        else:
            rospy.logerr(f"[start_system_reset] Invalid system state '{self.system_state_id_to_text[self.state]}' for calling "
                         f"this function! The system state needs to be '{self.system_state_id_to_text[READY]}', "
                         f"'{self.system_state_id_to_text[CALIBRATING]}', '{self.system_state_id_to_text[STOPPED]}', "
                         f"or '{self.system_state_id_to_text[FAULT]}' to start the system reset.\n")

    def start_calibration(self):
        self.switch_state(CALIBRATING)
        self.human_frame_calibration_client.send_calibration_goal()
    
    def skip_calibration(self):
        self.switch_state(CALIBRATING)
        goal_kwargs = {"skip_calibration": True,
                       "shoulder_width": DEFAULT_SHOULDER_WIDTH}
        self.human_frame_calibration_client.send_calibration_goal(goal_kwargs)

    def reset_human_pose_estimation_node(self):
        if self.state != RESETTING:
            self.switch_state(RESETTING)
        goal_kwargs = {"reset": True}
        self.human_frame_calibration_client.send_calibration_goal(goal_kwargs)

    def start_homing(self, use_lower_position=False, state_to_switch=HOMING):
        if state_to_switch == RESETTING:
            allow_fault_escape = True
            temporary_switch = True
        else:            
            allow_fault_escape = False
            temporary_switch = False

        self.switch_state(state_to_switch, allow_fault_escape=allow_fault_escape, temporary_switch=temporary_switch)
        self.robot_control_client.send_goal(GO_HOME, goal_kwargs={"use_lower_position": use_lower_position})
    
    def start_pickup(self, grasping_pose):
        self.switch_state(PICKING_UP_CABLE)
        self.pickup_motion_started = False
        self.robot_control_client.send_goal(PICK_UP, goal_kwargs={"pose": grasping_pose})
    
    def start_release(self, force=False):
        if force:
            self.switch_state(RELEASING_OBJECT_FORCED, allow_fault_escape=True, temporary_switch=True)
        else:
            self.switch_state(RELEASING_OBJECT)
        self.time_of_triggering_last_release = rospy.get_time()
        self.robot_control_client.send_goal(RELEASE, goal_kwargs={"force": force})

    def complete_handover(self, handover_pose):
        self.switch_state(HANDING_OVER_CABLE)
        self.handover_motion_started = False
        self.robot_control_client.send_goal(HAND_OVER, goal_kwargs={"pose": handover_pose})

    def start_lookaround(self, grasping_point_id=1):
        # In the current implementation, there is only one valid grasping point on the harness to use. However, the 
        # code is structured in a way that allows easily adding more grasping points in the future if needed. To do this, 
        # just add the new grasping point id and the ids of its surrounding keypoints to the constants in the beginning of 
        # this script and then add a new "elif" branch here for the new grasping point id with the corresponding surrounding 
        # keypoint ids (as is done with 'grasping_point_id == 2' branch which is currently commented out). On code and harness
        # pose estimation level, both of the grasping points below would be valid but the problem with the current system version
        # is the excessive force demand for a single Franka Emika Panda arm to lift the weight of the complete harness using 
        # the second grasping point. I.e., the current limitations are harware-related, not software-related.
        if grasping_point_id == 1:
            i1 = GRASPING_POINT_1a_ID
            i2 = GRASPING_POINT_1b_ID
        # elif grasping_point_id == 2:
        #     i1 = GRASPING_POINT_2a_ID
        #     i2 = GRASPING_POINT_2b_ID
        else:
            rospy.logerr(f"[get_grasping_point_pose] Invalid grasping point id '{grasping_point_id}'! Valid values are 1 and 2.\n")
            return
        
        self.switch_state(LOOKING_FOR_GRASPING_POINT)
        self.grasping_pose_to_use = None
        # Harness pose estimation results are only considered when the look around action server sends feedback telling that the 
        # robot is stationary - giving some time for the detection system to obtain accurate results without the robot motion
        # blurring the input image and/or disturbing the coordinate transformation calculations used for locating the detected
        # grasping point in the robot's base frame based on its detected position in the camera frame and the end effector pose
        # at the time of the detection.
        self.ready_for_harness_detection = False
        self.gp_target_to_find = GraspingPointTarget(class_id=CABLE_HARNESS_ID,
                                                     surrounding_keypoint_ids=[i1, i2],
                                                     grasping_point_id=grasping_point_id)
        self.robot_control_client.send_goal(LOOK_AROUND)

    def harness_pose_estimation_callback(self, detection_with_keypoints):
        """
        Docstring for harness_pose_estimation_callback
        
        This method is called whenever a new pose detection message is received from the vision system. If the system is currently looking for the target
        and is waiting for detections (if the robot is in stationary state), the method searches for the keypoints surrounding the desired grasping point.
        If the keypoints are found, the look around sequence is stopped and the grasping pose is computed and the pickup action is triggered.

        :param detection_with_keypoints:
            Description: Detection message containing the detected keypoints of the cable harness.
            Type: custom_msgs/DetectionWithKeypoints
        """
        if self.state==LOOKING_FOR_GRASPING_POINT and self.ready_for_harness_detection and self.gp_target_to_find is not None:
            kp1, kp2, points_found = self.find_target_keypoints(detection_with_keypoints)
            if points_found:
                self.gp_target_to_find = None
                success, used_stamp, self.grasping_pose_to_use = self.get_grasping_pose(kp1, kp2)
                if not success:
                    self.switch_state(FAULT, fault_msg=f"Failed to compute the end effector pose for grasping the cable! The problematic "
                                                       f"request for the coordinate_computation_client was done with these input arguments:\n"
                                                       f"kp1:\n-----\n{kp1}\n-----\nkp2:\n-----\n{kp2}\n-----\nstamp: {used_stamp}")
                    return
                
                if USE_MIN_Z_FOR_GP1:
                    self.grasping_pose_to_use.position.z = MIN_Z
                self.robot_control_client.stop_action(LOOK_AROUND)

    def gesture_detection_callback(self, msg):
        """
        Docstring for gesture_detection_callback
        
        This method is called whenever a new gesture detection message is received from the vision system. If the system is ready for handover and a gesture is detected,
        the handover action is triggered.

        :param msg:
            Description: Gesture detection message containing information about whether a handover gesture was detected and the wrist location of the user.
            Type: custom_msgs/GestureDetection
        """
        if self.state in [FAULT, INITIALIZING, IDLE, CALIBRATING]:
            return
        
        if not msg.human_frame_detected:
            # Notifying the user that they are not sufficiently visible for gesture detection. Although this is directly relevant
            # only during WAITING_FOR_GESTURE state in the current implementation, we provide the note in other states too to
            # encourage the user to maintain good visibility at all times. The note also explains why the coordinate system of the
            # user is not drawed on the output image of the human pose estimation node (as it should be after the human frame calibration).
            if ((self.time_of_last_complete_human_frame_detection is None) or
                (rospy.get_time() - self.time_of_last_complete_human_frame_detection >= INITIAL_VISIBILITY_NOTE_TIME_THRESHHOLD)):
                if ((self.time_of_last_visibility_note is None) or
                    (rospy.get_time() - self.time_of_last_visibility_note >= REPEAT_VISIBILITY_NOTE_INTERVAL)):
                    # self.say("The human operator cannot be sufficiently detected for gesture detection. "
                    #         "Please make sure that your shoulders and hips are visible to the camera.")
                    # self.time_of_last_visibility_note = rospy.get_time()
                    pass
                # Ensuring that the value of 'gesture_detected' is not left as True if the user detection is compromised
                self.gesture_detected = False
            return
        self.time_of_last_complete_human_frame_detection = rospy.get_time()

        self.gesture_detected = msg.gesture_detected
        ignore_detected_gesture = False
        if ((self.time_of_unreachable_handover_pose_detection is not None) and
            (rospy.get_time() - self.time_of_unreachable_handover_pose_detection < RETRY_HANDOVER_COOLDOWN_PERIOD)):
            ignore_detected_gesture = True
            
        if self.state == WAITING_FOR_GESTURE and self.gesture_detected and not ignore_detected_gesture:
            success, handover_pose = self.get_handover_pose(msg.wrist_location)
            if not success:
                self.say("Error in determining the handover pose! Check logs for details.")
                self.switch_state(FAULT, fault_msg="Error in determining the handover pose during gesture detection.")
                return
            self.say("Gesture detected.")
            self.complete_handover(handover_pose=handover_pose)

    def get_handover_pose(self, wrist_location=None, use_default_pose=False):
        """
        Docstring for get_handover_pose

        This method computes the handover pose (for the end effector) based on the detected wrist location.

        :param wrist_location:
            Description: Detected wrist location of the user (x, y, z in meters).
            Type: tuple of float, length 3

        :param use_default_pose:
            Description: If True, a default handover pose is used instead of computing it based on the detected wrist coordinates.
                         This is useful for testing purposes when the static camera is not calibrated and for situations where the handover
                         is triggered via voice command rather than visual gesture detection.
            Type: bool


        :return handover_pose:
            Description: Computed handover pose for the end effector.
            Type: geometry_msgs/Pose
        """
        handover_pose = Pose()
        success = True

        # For testing purposes when the static camera is not calibrated and for situations where the handover is triggered via voice command
        # rather than visual gesture detection
        if use_default_pose:
            handover_pose.position.x = 0.4
            handover_pose.position.y = 0.4
            handover_pose.position.z = 0.4
            handover_pose.orientation.x = -0.7255883266670934
            handover_pose.orientation.y = -0.6873063541355886
            handover_pose.orientation.z = -0.03149231968935132
            handover_pose.orientation.w = 0.01182326392651198
            return success, handover_pose
        elif wrist_location is None or len(wrist_location) != 3:
            rospy.logerr("[get_handover_pose] Invalid wrist location received! Returning an empty pose.\n")
            success = False
            return success, handover_pose
        
        handover_pose.position.x = wrist_location[0]
        handover_pose.position.y = wrist_location[1] - WRIST_TO_PALM_OFFSET
        handover_pose.position.z = wrist_location[2]
        
        # The only object considered in the current implementation
        if self.manipulated_object_id == CABLE_HARNESS_ID:
            handover_pose.position.z += CABLE_HANDOVER_HEIGHT_OFFSET
            handover_pose.position.y -= CABLE_ROBOT_GRIP_TO_HUMAN_GRIP_OFFSET

        handover_pose.orientation.x = -0.7255883266670934
        handover_pose.orientation.y = -0.6873063541355886
        handover_pose.orientation.z = -0.03149231968935132
        handover_pose.orientation.w = 0.01182326392651198

        return success, handover_pose

    def find_target_keypoints(self, detection_with_keypoints):
        """
        Docstring for find_target_keypoints

        This method searches for the keypoints surrounding the desired grasping point from the received pose detection message.

        :param detections_in_frame:
            Description: Detection message containing the keypoints of the detected cable harness.
            Type: custom_msgs/DetectionWithKeypoints

        :return kp1:
            Description: First keypoint surrounding the desired grasping point.
            Type: custom_msgs/Keypoint

        :return kp2:
            Description: Second keypoint surrounding the desired grasping point.
            Type: custom_msgs/Keypoint

        :return points_found:
            Description: True if both keypoints were found and are visible, False otherwise.
            Type: bool
        """
        if self.gp_target_to_find is None:
            rospy.logerr("[find_target_keypoints] Invalid value 'None' for the 'self.gp_target_to_find' attribute! The grasping point target needs to "
                         "be set before calling this function. Returning kp1=None, kp2=None, points_found=False.\n")
            return None, None, False
        
        if detection_with_keypoints.is_empty:
            rospy.loginfo(f"[main_control_node] (find_target_keypoints) Received empty detection from harness_pose_estimation_node. Either the harness was not detected at all, "
                          f"or the detection did not exceed the confidence thershold defined in harness_pose_estimation_node. Returning kp1=None, kp2=None, points_found=False.\n")
            return None, None, False

        
        if self.gp_target_to_find.class_id != detection_with_keypoints.class_id:
            rospy.logwarn(f"[main_control_node] (find_target_keypoints) 'detection_with_keypoints' has unexpected class id '{detection_with_keypoints.class_id}'. "
                          f"The expected id was '{self.gp_target_to_find.class_id}'. Returning kp1=None, kp2=None, points_found=False.\n")
            return None, None, False

        kp1 = detection_with_keypoints.keypoints[self.gp_target_to_find.surrounding_kp_1_id]
        kp2 = detection_with_keypoints.keypoints[self.gp_target_to_find.surrounding_kp_2_id]
        if kp1.is_visible and kp2.is_visible:
            points_found = True
            return kp1, kp2, points_found
        else:
            return None, None, False
    
    def get_grasping_pose(self, kp1, kp2, stamp=None):
        """
        Docstring for get_grasping_pose
        
        This methods uses the coordinate computation client to compute the grasping pose based on the two specified keypoints surrounding the desired
        grasping point. The desired grasping point is the midpoint between the two keypoints and in the desired grasping pose the positive x-axis of the
        end effector is pointing from kp2 to kp1.

        :param kp1:
            Description: First keypoint surrounding the desired grasping point.
            Type: custom_msgs/Keypoint

        :param kp2:
            Description: Second keypoint surrounding the desired grasping point.
            Type: custom_msgs/Keypoint

        :param stamp:
            Description: ROS time stamp. If None, the default value of rospy.Time(0) is used.
            Type: rospy.Time

        :return success:
            Description: True if the grasping pose was computed successfully, False otherwise.
            Type: bool

        :return grasping_pose:
            Description: Computed grasping pose for the end effector.
            Type: geometry_msgs/Pose
        """
        if stamp is None:
            stamp = rospy.Time(0)
        grasping_pose = self.coordinate_computation_client.compute_grasping_pose(kp1, kp2, EE_CAM_ID, stamp)
        # Checking if the received pose is empty (usually means that something went wrong when computing the pose)
        if grasping_pose == Pose():
            rospy.logwarn(f"[main_control_node] Received an empty grasping pose. This typically means that something went wrong with the computation."
                          f"The problematic request was done with these input arguments:\nkp1:\n{kp1}\nkp2:\n{kp2}\nstamp:\n{stamp}")
            success = False
        else:
            success = True
        return success, stamp, grasping_pose

    def speech_command_callback(self, msg):
        cmd = msg.command
        confidence_score = msg.confidence_score
        rospy.loginfo(f"[speech_command_callback] Speech command received: '{cmd}' (confidence: {confidence_score}).\n")

        if self.state == INITIALIZING:
            if self.waiting_for_user_response and cmd == YES_CMD:
                self.waiting_for_user_response = False
                self.start_robot_initialization()
            elif self.waiting_for_user_response and cmd == NO_CMD:
                self.waiting_for_user_response = False
                self.shutdown("User did not confirm node initialization.")
            else:
                rospy.logwarn(f"[speech_command_callback] Initialization in progress. Ignoring the incoming command '{cmd}'.\n")
            return

        if confidence_score < SPEECH_CONFIDENCE_THRESHOLD:
            rospy.loginfo(f"Unclear speech detection with confidence score {confidence_score} < {SPEECH_CONFIDENCE_THRESHOLD}. "
                          f"Asking to repeat.\n")
            self.say("Command not recognized, please repeat.")
            return       

        if cmd == HELLO_CMD:
            self.handle_hello_cmd()
        elif cmd == HELP_CMD:
            self.handle_help_cmd()
        elif cmd == CONTROLLERS_RESTARTED_CMD:
            self.handle_controllers_restarted_cmd()
        elif cmd == SYSTEM_STATUS_CMD:
            self.report_system_status()
        elif cmd == STOP_CMD:
            self.handle_stop_cmd()
        elif cmd == RELEASE_CMD:
            self.handle_release_cmd()
        elif cmd == FORCE_RELEASE_CMD:
            self.handle_force_release_cmd()
        elif self.unresolved_hardware_failure and self.state == FAULT:
            self.handle_fault_feedback()
        elif cmd == GO_HOME_CMD:
            self.handle_go_home_cmd()
        elif cmd == START_HANDOVER_SEQUENCE_CMD:
            self.handle_start_handover_sequence_cmd()
        elif cmd == START_CALIBRATION_CMD:
            self.handle_start_calibration_cmd()
        elif cmd == RESTART_CALIBRATION_CMD:
            self.handle_restart_calibration_cmd()
        elif cmd == SKIP_CALIBRATION_CMD:
            self.handle_skip_calibration_cmd()
        elif cmd == COMPLETE_HANDOVER_CMD:
            self.handle_complete_handover_cmd()
        elif cmd == FULL_RESET_CMD:
            self.handle_full_reset_cmd()
        else:
            rospy.logwarn(f"[speech_command_callback] Received unexpected command: '{cmd}'\n")

    def debug_print(self, msg, importance_level="info"):
        if not self.display_debug_prints:
            return
        txt_to_print = f"[main_control_node] {msg}\n"
        if importance_level == "info":
            rospy.loginfo(txt_to_print)
        elif importance_level == "warn":
            rospy.logwarn(txt_to_print)
        elif importance_level == "err":
            rospy.logerr(txt_to_print)
    
    def stop_robot(self):
        if self.state == FAULT:
            previous_val = self.silently_stopping
            self.silently_stopping = True
            self.debug_print(f"Switching from 'silently_stopping={previous_val}' to 'silently_stopping={self.silently_stopping}'.", importance_level="warn")
        else:
            self.switch_state(STOPPING)
        self.time_of_last_stop_request = rospy.get_time()
        self.reset_attributes(soft_reset=True) # Preserving fault history, other edge-case-relevant attributes, etc. by using 'soft_reset=True'
        self.robot_control_client.stop_all_robot_actions()

    def say(self, text):
        self.robot_speech_pub.publish(text)

    def get_gripper_state(self):
        success, gripper_state = self.robot_control_client.get_gripper_state()
        return gripper_state

    def spin(self):
        rospy.spin()

def main():
    rospy.init_node("main_control_node")
    try:
        main_controller = MainController()
        main_controller.spin()
    except Exception as e:
        rospy.logerr(f"[main_control_node] Error occurred:\n'{e}'\n")


if __name__ == "__main__":
    main()

