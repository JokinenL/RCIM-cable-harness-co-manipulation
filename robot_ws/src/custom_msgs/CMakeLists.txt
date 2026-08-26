cmake_minimum_required(VERSION 3.0.2)
project(custom_msgs)

find_package(catkin REQUIRED COMPONENTS
  std_msgs
  geometry_msgs
  message_generation
  actionlib_msgs
)

## Declare message files
add_message_files(
  FILES
  Keypoint.msg
  DetectionWithKeypoints.msg
  DetectionsInFrame.msg
  GestureDetection.msg
  SpeechDetection.msg
)

## Declare action files
add_action_files(
  FILES
  GoHome.action
  Handover.action
  LookAround.action
  Pickup.action
  CalibrateHumanFrame.action
  StopRobot.action
  Release.action
)

add_service_files(
  FILES
  ComputeGraspingPose.srv
  PixelToPoint.srv
  PointToPixel.srv
  CameraFrameToRobotFrame.srv
  GetGripperState.srv
)

## Generate added messages and services
generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
  actionlib_msgs
)

catkin_package(
  CATKIN_DEPENDS
    std_msgs
    geometry_msgs
    message_runtime
    actionlib_msgs
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)