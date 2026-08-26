cmake_minimum_required(VERSION 3.0.2)
project(utilities_cv)

find_package(catkin REQUIRED COMPONENTS
  rospy
  tf2_ros
  geometry_msgs
  sensor_msgs
  message_filters
  cv_bridge
  utilities_common
)

catkin_python_setup()  # This makes setup.py work

catkin_package(CATKIN_DEPENDS
  rospy
  tf2_ros
  geometry_msgs
  sensor_msgs
  message_filters
  cv_bridge
  utilities_common
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)
