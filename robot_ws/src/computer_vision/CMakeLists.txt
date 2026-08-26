cmake_minimum_required(VERSION 3.0.2)
project(computer_vision)

find_package(catkin REQUIRED COMPONENTS
  custom_msgs
  rospy
  sensor_msgs
  std_msgs
  cv_bridge
  utilities_cv
  utilities_common
)

catkin_package(CATKIN_DEPENDS
  message_runtime
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)
