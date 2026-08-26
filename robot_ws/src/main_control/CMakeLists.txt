cmake_minimum_required(VERSION 3.0.2)
project(main_control)


find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  custom_msgs
  utilities_main
  utilities_common
)


catkin_package(CATKIN_DEPENDS
  message_runtime
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)