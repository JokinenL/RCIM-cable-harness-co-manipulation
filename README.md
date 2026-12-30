# Multimodal cable harness co-manipulation system - RCIM publication by Lauri Jokinen
## About
This repository contains the software implementation, project-related data, and usage instructions for a multimodal cable harness co-manipulation system, initially developed as a part of MSc Thesis project, and afterwards released as an RCIM publication.

Specifically, the repository contains the custom [ROS nodes and packages](./robot_ws/src) developed for the system, [training](./cable_harness_pose_estimation/datasets/train/) and [testing](./cable_harness_pose_estimation/datasets/test/) datasets for the custom cable harness pose estimation model developed in the project, [per-session results and details](./cable_harness_pose_estimation/runs/pose/train/) for each iterative training session with the custom model, [raw trial-level results](./physical_experiment_results/) of the physical laboratory experiment conducted for overall system evaluation, and approximate instructions on deploying the system (below). Further information about the custom pose estimation model, regrading the datasets, model training, and model evaluation (reproducing the results from the RCIM paper), can be found [here](./cable_harness_pose_estimation/README.md). Similarly, further information about the isolated gesture detection experiment (the shoulder correction ablation experiment) and instructions on repeating the experiment can be found [here](./shoulder_correction_ablation_experiment/README.md).

The system have been developed and tested in a laboratory setup at [RoboLab Tampere](https://www.tuni.fi/en/tau/research/robolab-tampere), using two Intel RealSense D-435 depth cameras, Franka Emika Panda robot arm, and two PCs running on Ubuntu 20.04 (PC1 being used for computer vision, speech recognition/generation, and high-level control; PC2 being used for direct real-time control of the robot arm).

The main features of the system are:
- [YOLO11](https://docs.ultralytics.com/models/yolo11)-based pose estimation of the human user and the co-manipulated cable harness
- [Vosk](https://alphacephei.com/vosk/)-based speech recognition (STT)
- [Piper](https://github.com/OHF-Voice/piper1-gpl)-based speech generation (TTS)
- [MoveIt](https://moveit.ai/)-based robot control
- [ROS](https://www.ros.org/)-based integration of the multimodal collaborative system

A complete demo video showing the system running in practice can be found [here](https://youtu.be/Z5qsDGFmn0M).

## Prerequisites and dependencies
For both PCs, the following prerequisites are assumed:
- OS: [Ubuntu 20.04 LTS](https://releases.ubuntu.com/focal/)
- [ROS Noetic Ninjemys](https://wiki.ros.org/noetic/Installation/Ubuntu) installation

### Further prerequisites and dependencies for PC1
- Python-related dependencies specified in [requirements_PC1.txt](./requirement_specifications/requirements_PC1.txt)
- Speech-interface-related dependencies (see [TTS installation guide](./robot_ws/src/speech_interface/tools/piper_tts/README.md) and [STT installation guide](./robot_ws/src/speech_interface/tools/vosk_stt/README.md))
- ROS-related dependencies specified in _CMakeLists.txt_ and _package.xml_ files inside packages [*computer_vision*](./robot_ws/src/computer_vision/), [*custom_msgs*](./robot_ws/src/custom_msgs/), [*main_control*](./robot_ws/src/main_control/), [*speech_interface*](./robot_ws/src/speech_interface/), [*utilities_common*](./robot_ws/src/utilities_common/), [*utilities_cv*](./robot_ws/src/utilities_cv/), and [*utilities_main*](./robot_ws/src/utilities_main/)

### Further prerequisites and dependencies for PC2
- [MoveIt 1](https://moveit.ai/install/) installation
- Functioning Franka/MoveIt setup, including configuration packages ([_panda_moveit_config_](https://github.com/moveit/panda_moveit_config)) and related dependencies required for controlling the physical Franka Emika Panda robot (in our lab setup these were located inside a separate workspace called _moveit_ws_, and similar structure is assumed in the further instructions)
- Python-related dependencies specified in [requirements_PC2.txt](./requirement_specifications/requirements_PC2.txt)
- ROS-related dependencies specified in _CMakeLists.txt_ and _package.xml_ files inside packages [*custom_msgs*](./robot_ws/src/custom_msgs/), [*robot_control*](./robot_ws/src/robot_control/), [*utilities_common*](./robot_ws/src/utilities_common/), and [*utilities_ctrl*](./robot_ws/src/utilities_ctrl/)

## Launching the system
Start by starting both PCs and the physical Franka Control.

**Note 1:** Below, all the terminal-level instructions assume that the ROS distribution is already sourced (this can be automated via _.bashrc_). If this is not the case, run the following command each time when launching a new terminal:

    source /opt/ros/noetic/setup.bash

**Note 2:** All the terminal-level instructions also assume that the Python dependencies are already addressed, either via global installation of the specified packages or via local virtual environment which has been activated before launching the nodes.

**Note 3:** Make sure that you adjust the setup-specific constants (like paths) in [constants.py](./robot_ws/src/utilities_common/src/utilities_common/constants.py) to match your own configuration. Correspondingly, adjust the serial numbers and tf-coordinates in [cameras.launch](./robot_ws/src/computer_vision/launch/cameras.launch) according to your specific setup.

### PC2 (robot control)
**Step 1:** Open Franka Desk via web browser, open the joint locks, and activate the Franka Control Interface (FCI).

**Step 2:** Launch the low-level controllers and nodes responsible for MoveIt-Franka interaction

Terminal 1:

    cd <path_to_moveit_ws> && source devel/setup.bash
    roslaunch panda_moveit_config franka_control.launch robot_ip:=<ip_adress_of_your_robot>

**Step 3:** Launch robot control node implementing our custom robot-control actions

Terminal 2:

    cd <path_to_this_repo>/robot_ws && source devel/setup.bash
    rosrun robot_control robot_control_node.py

### PC1 (computer vision, speech interface, high-level control)
**Step 1:** Launch the computer-vision system

Terminal 1:

    cd <path_to_this_repo>/robot_ws && source devel/setup.bash
    roslaunch computer_vision vision_system.launch

**Step 2:** Launch the speech interface

Terminal 2:

    cd <path_to_this_repo>/robot_ws && source devel/setup.bash
    roslaunch speech_interface speech_interface.launch

**Step 3:** Launch the main control

Terminal 3:

    cd <path_to_this_repo>/robot_ws && source devel/setup.bash
    rosrun main_control main_control_node.py

After this, the complete system should be running and you should here the robot asking for a verification to start system initialization (including opening the gripper and homing the robot arm). To see the expected behavior during and after the system start-up, see the [demo video](https://youtu.be/Z5qsDGFmn0M) on YouTube.


    
