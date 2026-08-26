cmake_minimum_required(VERSION 3.0.2)
project(utilities_common)

find_package(catkin REQUIRED)

catkin_python_setup()  # This makes setup.py work

catkin_package()

include_directories(
  ${catkin_INCLUDE_DIRS}
)
