from actionlib_msgs.msg import GoalStatus
import numpy as np

# Custom error codes
COMPLETED_SUCCESSFULLY = 1
PLANNING_FAILED = 2
EXECUTION_FAILED = 3
UNKNOWN_FAULT = 4
NON_STATIONARY_ROBOT = 5
CLIENT_REQUESTED_CANCEL = 6
ERROR_CODE_TO_TEXT = {
    COMPLETED_SUCCESSFULLY: "Completed successfully",
    PLANNING_FAILED: "Planning failed",
    EXECUTION_FAILED: "Execution failed",
    UNKNOWN_FAULT: "Unknown fault",
    NON_STATIONARY_ROBOT: "Non-stationary robot",
    CLIENT_REQUESTED_CANCEL: "Client requested cancel"
}

GOAL_STATUS_ID_TO_TEXT = {GoalStatus.PENDING: "PENDING",
    GoalStatus.ACTIVE: "ACTIVE",
    GoalStatus.PREEMPTED: "PREEMPTED",
    GoalStatus.SUCCEEDED: "SUCCEEDED",
    GoalStatus.ABORTED: "ABORTED",
    GoalStatus.REJECTED: "REJECTED",
    GoalStatus.PREEMPTING: "PREEMPTING",
    GoalStatus.RECALLING: "RECALLING",
    GoalStatus.RECALLED: "RECALLED",
    GoalStatus.LOST: "LOST"
}

INACTIVE_STATES = [GoalStatus.PREEMPTED, GoalStatus.SUCCEEDED, GoalStatus.ABORTED,
                   GoalStatus.REJECTED, GoalStatus.RECALLED, GoalStatus.LOST]
ACTIVE_STATES = [GoalStatus.PENDING, GoalStatus.ACTIVE, GoalStatus.PREEMPTING,
                 GoalStatus.RECALLING]

ST_IMAGE_TOPIC = "/st_camera/color/image_raw"
ST_DEPTH_TOPIC = "/st_camera/aligned_depth_to_color/image_raw"
ST_DEPTH_CAMERA_INFO_TOPIC = "/st_camera/aligned_depth_to_color/camera_info"
ST_CAMERA_TF_FRAME = "st_camera_color_optical_frame"

EE_IMAGE_TOPIC = "/ee_camera/color/image_raw"
EE_DEPTH_TOPIC = "/ee_camera/aligned_depth_to_color/image_raw"
EE_DEPTH_CAMERA_INFO_TOPIC = "/ee_camera/aligned_depth_to_color/camera_info"
EE_CAMERA_TF_FRAME = "ee_camera_color_optical_frame"

# Constant measures/offsets for handovers/pickups/evaluating human pose estimation
MIN_Z = 0.02 # Lowest allowed depth when picking up objects from the table (to avoid collisions with the table)
WRIST_TO_PALM_OFFSET = 0.08 # The offset needed to aim the handover towards the palm instead of the wrist
DEFAULT_SHOULDER_WIDTH = 0.35 # The default value that is used if the calibration of human pose estimation node is skipped
CABLE_ROBOT_GRIP_TO_HUMAN_GRIP_OFFSET = 0.39 # The distance between the robot's grasping point and the grasping point targeted to the user
CABLE_HANDOVER_HEIGHT_OFFSET = 0.0 # Can be used to offset the folding of the cable (caused by gravity) between the robot's grasping point and the grasping point targeted to the user
SCREWDRIVER_ROBOT_GRIP_TO_HUMAN_GRIP_OFFSET = 0.05 # The distance between the robot's grasping point and the grasping point targeted to the user



GRASPING_POINT_1a_ID = 1
GRASPING_POINT_1b_ID = 2
GRASPING_POINT_2a_ID = 5
GRASPING_POINT_2b_ID = 6
CABLE_HARNESS_ID = 0
SCREWDRIVER_ID = 1 # The screwdriver is omitted from the current implementation

EE_CAM_ID = 1
ST_CAM_ID = 2

IMPOSSIBLE_POINT = (0.0, 0.0, -1.0) # The evaluated depth value is never negative when converting pixels to 3D points in camera frame
IMPOSSIBLE_PIXEL = (1000.0, 1000.0) # Such pixel value is not possible since it exceeds the size of the input image

# HANDOVER_CMD_ID = 1
# START_CALIBRATION_CMD_ID = 2

# Phrases for the speeech interface
## Commands from user to robot
START_HANDOVER_SEQUENCE_CMD = "hand over the cable"
START_CALIBRATION_CMD = "start calibration"
RESTART_CALIBRATION_CMD = "restart calibration"
SKIP_CALIBRATION_CMD = "skip calibration"
STOP_CMD = "stop"
GO_HOME_CMD = "go home"
COMPLETE_HANDOVER_CMD = "complete the handover"
HELLO_CMD = "hello"
FULL_RESET_CMD = "full reset"
RELEASE_CMD = "release the grip"
FORCE_RELEASE_CMD = "force release"
CONTROLLERS_RESTARTED_CMD = "controllers restarted"
SYSTEM_STATUS_CMD = "system status"
HELP_CMD = "help"
YES_CMD = "yes"
NO_CMD = "no"
TEST_ADAPTIVE_HANDOVER_CMD = "test adaptive handover" # Testing command that is omitted from the current implementation
PICK_UP_CMD = "pick up" # Only used in the isolated handover testing node, not in the main control node


DEFAULT_SHOULDER_WIDTH = 0.35

# Robot control action names
GO_HOME = "go_home"
PICK_UP = "custom_pickup"
STOP_ROBOT = "stop_robot"
RELEASE = "release"
HAND_OVER = "handover"
LOOK_AROUND = "look_around"
ROBOT_CONTROL_ACTION_NAMES = [
    GO_HOME,
    PICK_UP,
    STOP_ROBOT,
    RELEASE,
    HAND_OVER,
    LOOK_AROUND
]

# Gripper states
GRIPPER_CLOSED = 0
GRIPPER_OPEN = 1
GRIPPER_UNDEFINED = -1
GRIPPER_STATE_ID_TO_TEXT = {
    GRIPPER_CLOSED: "CLOSED",
    GRIPPER_OPEN: "OPEN",
    GRIPPER_UNDEFINED: "UNDEFINED"
}

GROUP_NAME = "panda_manipulator"
ROBOT_TF_FRAME = "panda_link0"
CAMERA_TF_FRAME = "camera_color_optical_frame"

PANDA_URDF_PATH = "/home/robo210/lauri/moveit_ws/src/moveit_resources/panda_description/urdf/panda.urdf"
PANDA_YAML_PATH = "/home/robo210/lauri/moveit_ws/src/moveit_resources/panda_moveit_config/config/joint_limits.yaml"

# Low-level control action IDs
OPENING_GRIPPER = 1
GRASPING = 2
STOPPING_GRIPPER = 3
MOVING_ARM = 4
LOW_LEVEL_ACTION_IDS_TO_TEXT = {OPENING_GRIPPER: "OPENING_GRIPPER",
                                GRASPING: "GRASPING",
                                STOPPING_GRIPPER: "STOPPING_GRIPPER",
                                MOVING_ARM: "MOVING_ARM"
                               }

# End-effector cartesian velocities
TRANSFER_SPEED = 0.04
PICK_UP_SPEED = 0.025
HAND_OVER_SPEED = 0.025

# Scaling factors used for limiting the velocity when moving to joint value targets
HOMING_VELOCITY_SCALING_FACTOR = 0.1
HOMING_ACCELERATION_SCALING_FACTOR = 0.05
SCOUTING_VELOCITY_SCALING_FACTOR = 0.2
SCOUTING_ACCELERATION_SCALING_FACTOR = 0.05



# Keypoint indices
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

# Definition of the human skeleton connections (pairs of keypoints that connect to each other)
HUMAN_SKELETON = [
    [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6],
    [5, 6], [5, 7], [6, 8], [7, 9], [8, 10],
    [5, 11], [6, 12], [11, 12], [11, 13], [12, 14],
    [13, 15], [14, 16]
]
HARNESS_SKELETON = [
    [0, 1], [1, 2], [2, 5], [3, 4], [4, 5],
    [5, 6], [6, 7], [6, 8], [7, 8], [7, 9], [8, 9], [9, 10]
]