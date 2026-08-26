cmake_minimum_required(VERSION 3.0.2)
project(utilities_main)

find_package(catkin REQUIRED
  rospy
  actionlib
  custom_msgs
  utilities_common
  )

catkin_python_setup()  # This makes setup.py work

catkin_package(CATKIN_DEPENDS
  rospy
  actionlib
  custom_msgs
  message_runtime
  utilities_common
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)
