cmake_minimum_required(VERSION 3.0.2)
project(utilities_ctrl)

find_package(catkin REQUIRED COMPONENTS
  rospy
  geometry_msgs
  moveit_commander
  moveit_msgs
  franka_gripper
  actionlib
  control_msgs
  utilities_common
)

catkin_python_setup()  # This makes setup.py work

catkin_package(CATKIN_DEPENDS
  rospy
  geometry_msgs
  moveit_commander
  moveit_msgs
  franka_gripper
  actionlib
  control_msgs
  utilities_common
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)
