cmake_minimum_required(VERSION 3.0.2)
project(speech_interface)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  custom_msgs
  utilities_common
)


catkin_package(CATKIN_DEPENDS
    message_runtime
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)