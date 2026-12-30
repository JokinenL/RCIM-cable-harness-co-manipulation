# Shoulder correction ablation experiment - dataset, instructions on repeating the experiment, and raw results


## Dataset
The dataset used for the shoulder ablation experiment is stored in a dedicated [Zenodo repository](https://doi.org/10.5281/zenodo.25748914) due to its extensive size. The dataset consists of 10 RGB-D recordings stored as rosbags, each bag including the ros topics for the RGB stream, the corresponding depth-map stream, and the intrinsic camera parameters needed for 3D image processing. In each recording, the user goes through five different body orientations with respect to the camera and does a five-second gesture at each orientation. In five of the ten recordings, the left arm is used, while in the remaining five the right arm is used.

## Instructions on repeating the experiment
**Note:** All the terminal-level instructions below assume that the required dependencies are already addressed and the gesture detection system has already been successfully installed. Run the commands in the same environment where you would launch the computer vision nodes when running the whole system.

Start by downloading the rosbags from the [Zenodo repository](https://doi.org/10.5281/zenodo.25748914). Once the bags have been downloaded, the experiment can be repeated as

Terminal 1:

    roscore

Terminal 2:

    cd <path_to_this_repo>/robot_ws && source devel/setup.bash
    rosrun computer_vision coordinate_computation_server.py

Terminal 3:

    cd <path_to_this_repo>/robot_ws && source devel/setup.bash

    # Use this to keep the shoulder correction enabled
    rosrun computer_vision human_pose_estimation_node.py --pre_calibrated_shoulder_width 0.361 --isolated_testing True

    # Use this to disable the shoulder correction
    rosrun computer_vision human_pose_estimation_node.py --pre_calibrated_shoulder_width 0.361 --isolated_testing True --omit_shoulder_correction True

Terminal 4:

    cd <path_to_this_repo>/robot_ws && source devel/setup.bash
    rosrun computer_vision gesture_detection_filter.py

Terminal 5:

    cd <path_to_the_rosbag_folder>
    rosbag play <bag_name>

    # For example
    rosbag play left_1.bag

Terminal 6:

    rqt_image_view

You can now visualize the output from the gesture detection system from the rqt image viewer by choosing the topic "/human_pose_estimation/image". To run the whole experiment as we did in the paper, run all the ten rosbags from the Zenodo repository both with and without the shoulder correction enabled and observe the results.

## Raw results
The raw per-bag and per-orientation results of the original shoulder correction ablation experiment are reported in a [dedicated Excel sheet](shoulder_correction_ablation_raw_results.xlsx). Note that the observed results are dependent on the computational hardware used due to the maximum processing speed being a potential limiting factor in input-frame processing, leading to the detection system skipping some of the input frames. Thus, the results you observe might slightly differ from ours. NVIDIA GeForce RTX 3080 GPU was used for visual processing in the original experiment.