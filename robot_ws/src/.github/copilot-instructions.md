# Copilot Instructions for Robot Control System

## Architecture Overview

This is a **Catkin/ROS1 robotics manipulation system** with strict perception-control separation. The workspace organizes into:

- **`computer_vision/`**: YOLO-based human pose/gesture detection with RealSense D435i cameras (side-table `ST_*` and end-effector `EE_*`)
- **`custom_msgs/`**: Message definitions (`PoseDetection`, `Detection3D`, `Keypoint3D`) and action defs (`Pickup.action`, `Handover.action`, `GoHome.action`, `LookAround.action`)
- **`utilities_*`**: Shared libraries (control, CV, common constants)
- **`main_control/`**: High-level orchestration consuming CV outputs + commanding robot via action clients
- **`robot_control/`**: Action servers implementing low-level motions using MoveIt + Franka Gripper

## Critical Data Flows

### Perception → Control
1. RealSense cameras publish to `/st_camera/*` and `/ee_camera/*` topics
2. **CoordinateComputer** converts 2D keypoints → 3D poses using depth data + TF transforms (`st_camera_color_optical_frame`/`ee_camera_color_optical_frame` → `panda_link0`)
3. **main_control_node.py** identifies grasping points by Keypoint `class_id` and constructs geometry_msgs/Pose
4. Sends action goal to `robot_control_node.py` via actionlib (`custom_pickup`, `handover`, `go_home`, `look_around`)
5. **MoveItController** plans + executes via `moveit_commander`, enforces joint limits + safety bounds

## Key Conventions

### Constants (utilities_common/constants.py)
- **Status codes**: `COMPLETED_SUCCESSFULLY=10`, `PLANNING_FAILED=11`, `EXECUTION_FAILED=12` (always use these in action Results)
- **Camera topics**: `ST_IMAGE_TOPIC="/st_camera/color/image_raw"`, `EE_IMAGE_TOPIC="/ee_camera/color/image_raw"` (+ `_depth_*` variants)
- **TF frames**: `ROBOT_TF_FRAME="panda_link0"`, `ST_CAMERA_TF_FRAME="st_camera_color_optical_frame"`, `EE_CAMERA_TF_FRAME="ee_camera_color_optical_frame"`
- **Grasping IDs**: `CABLE_HARNESS_ID=0`, `GRASPING_POINT_1a_ID=1`, `GRASPING_POINT_1b_ID=2`, `GRASPING_POINT_2a_ID=5`, `GRASPING_POINT_2b_ID=6`

### Action Patterns
All robot motions use **actionlib SimpleActionServer/Client** defined in `custom_msgs/action/`:
- **Goal**: geometry_msgs/Pose (target position + orientation)
- **Result**: {success_status: int (use constants), msg: string}
- **Feedback**: {msg: string}

Implement action callbacks in `robot_control_node.py` as `def *_execute_cb(goal)` returning PickupResult/HandoverResult/etc.

### Transform & Depth Pipeline
- **CoordinateComputer** (utilities_cv) caches CameraInfo via CameraSubscriber; always uses tf2_buffer.lookup_transform()
- Depth lookup: get pixel depth from aligned depth image, convert to 3D via RealSense intrinsics (pyrealsense2)
- Transform point via: `tf2_geometry_msgs.do_transform_point(PointStamped(...), transform)`

### MoveIt Control
- **MoveItController** (utilities_ctrl) wraps moveit_commander for group `panda_manipulator`
- Plan via `plan_to_pose(target_pose, speed)` with speed: `TRANSFER_SPEED=0.1` (normal), `PICK_UP_SPEED=0.025` (precise)
- **Safety enforced**: MIN_Z=0.02m prevents Z < table surface; PRE_GRASP_OFFSET=0.1m for approach
- Gripper via `Gripper` class: `move_gripper(width, speed)` or `grasp(width, force, epsilon, speed)`

## Build & Debug

```bash
# Build: catkin_make in workspace root
cd ~/DT/robot_ws && catkin_make

# Source environment (required for rosrun/launch)
source devel/setup.bash

# Verify TF tree
rosrun tf2_tools view_frames.py

# Monitor topic flow
rostopic list && rostopic echo /st_camera/color/image_raw

# Check planning failures
rostopic echo /move_group/status
```

## Extension Points

**Adding perception**: Msgs in `custom_msgs/msg/`, use CoordinateComputer (not raw subscribers), store params in constants.py

**Adding actions**: Define `.action` in `custom_msgs/action/`, implement `*_execute_cb` in robot_control_node.py, use MoveItController.plan_to_pose(), return status from constants

**Debug planning**: Check joint limits in /home/robo210/lauri/DT/ws_moveit/src/moveit_resources/panda_moveit_config/config/joint_limits.yaml, verify HOME_POSE_JOINT_VALUES reachable
