# Custom cable harness pose estimation model - datasets, traning, and evaluation

This directory contains the [training](./datasets/train/) and [testing](./datasets/test/) datasets for the custom cable harness pose estimation model, the separate [test dataset](./datasets/test_with_apriltags/) for the AprilTag-assisted baseline method, the [Python scripts](./scripts/) and [YAML specification files](./data/) required for training the custom model and reproducing our results, and the [intermediate results](./runs/pose/train/) obtained per each iterative training session.

## Dataset organization
### YOLO model datasets
The YOLO model datasets are divided into [training](./datasets/train/) and [testing](./datasets/test/) datasets at high level while the training dataset is further divided into subsets that match the iterative data-collection and model-training processes. Specifically, the [subsets](./datasets/train/subsets/) directory contains all the subsets we collected throughout the process in the order they were collected, each containing 40 to 200 labeled images. These subsets compose the full training dataset used for the custom model presented in the paper. On the other hand, the [unified_training_session_sets](./datasets/train/unified_training_session_sets/) directory contains the unified per-training-session datasets, each composed of one or more individual subsets. These match the actual session-specific training sets we used for the distinct training sessions throughout the iterative training process. The intermediate training results (and further per-session details such as the number of ephocs, initial weights, and run-time-augmentation parameters) are organized respectively inside the [runs](./runs/pose/train/) directory. If a given (unified) training set was used for multiple training sessions, the per-session results/details are further organized into respective subdirectories under the top directory carrying the training-set name, as is done with [subset_10_total](./runs/pose/train/subset_10_total/).

### Additional test dataset for the AprilTag-assisted baseline experiment
The organization of the standalone test dataset used for the AprilTag-assisted baseline experiment is straightforward. All the 100 test images are located directly under the [test_with_apriltags](./datasets/test_with_apriltags/) folder together with the [JSON-file](./datasets/test_with_apriltags/target_positions.json) specifying the ground-truth annotations.

## YOLO model training
**Note:** All the terminal-level instructions below assume that the required Python dependencies are already addressed, either via global installation of the [required packages](../requirement_specifications/requirements_PC1.txt) or via local virtual environment which has been activated before running the commands. Also, if further training our model (with the script discussed below) make sure to adjust the variables 'path', 'train', and 'val' in [cable_harness_pose_train.yaml](./data/cable_harness_pose_train.yaml) according to your own local setup and the dedicated dataset you want to use before starting the training session. The 'path' variable should point to the root directory of your training dataset as an absolute path, while the variables 'train' and 'val' should specify the relative paths to the folders containing the images to use for the actual training and the training-time validation, respectively, assuming that the respective labels for training and validation are stored in folders called 'labels' parallel to the corresponding 'images' folders. See the default definitions for these variables in [cable_harness_pose_train.yaml](./data/cable_harness_pose_train.yaml) and the expected corresponding directory organization in [subset_10_total](./datasets/train/unified_training_session_sets/subset_10_total/) directory, which was used as the dataset root for the latest training session. Feel free to form your own per-session training datasets by combining the different subsets in [subsets](./datasets/train/subsets/) directory as you want.

The Python script used for training the model ([train.py](./scripts/train.py)) can be found in the [scripts](./scripts/) directory. The script shows the run-time-augmentation settings we applied during training the model presented in the paper. These settings can be adjusted based on your own preferences. To further train our model, starting with the best weights obtained so far, run the following at the repository root (feel free to adjust the number of ephocs and the starting weights as you want):

    cd cable_harness_pose_estimation/
    python3 scripts/train.py --epochs 50 --data data/cable_harness_pose_train.yaml --weights runs/pose/train/subset_10_total/train2/weights/best.pt



## Instructions on reproducing the isolated cable harness pose estimation results presented in the paper
**Note:** All the terminal-level instructions below assume that the required Python dependencies are already addressed, either via global installation of the [required packages](../requirement_specifications/requirements_PC1.txt) or via local virtual environment which has been activated before running the commands. Also, make sure you adjust the path variables 'path' and 'output_dir' in [cable_harness_pose_test.yaml](./data/cable_harness_pose_test.yaml) according to your own local setup before running the evaluation scripts. The variable 'path' should specify an absolute path to your local source directory for the test data (i.e., '<repository_root>/cable_harness_pose_estimation/datasets/test'), under which the test data should be further organized into dedicated 'images' and 'labels' folders. The variable 'output_dir' shoud specify the absolute path to the directory where you want to save the evaluation results (e.g., '<repository_root>/cable_harness_pose_estimation/output_images').


### YOLO model quantitative evaluation (P50/P90 scores and P@T/PCK@T results)
**Note:** Adjust the variables 'subgroups' and 'subgroup_names' by commenting out/uncommenting the respective lines at the beginning of function 'process_results_and_plot_data' in [run_quantitative_tests.py](./scripts/run_quantitative_tests.py), based on whether you want to display the results for (a) all keypoints in total and for the grasp-critical subgroup (kp1 and kp2 unified) or (b) kp1 and kp2 separately. Option (a) will draw the exact PCK@T/P@T graphs shown in the paper and print the respective tabulated numeric values for all keypoints in total and for the grasp-critical subgroup, while option (b) will draw similar graphs for kp1 and kp2 separately (omitted from the paper) and print the kp1- and kp2-specific numeric values tabulated in the paper. Note that all the results regarding the percentiles (P50 and P90 scores) are displayed similarly with each of the options. By default, the output images are saved to the dedicated folder specified in [cable_harness_pose_test.yaml](./data/cable_harness_pose_test.yaml).

To run the quantitative tests, run the following at the repository root:

    cd cable_harness_pose_estimation/
    python3 scripts/run_quantitative_tests.py --data data/cable_harness_pose_test.yaml --weights runs/pose/train/subset_10_total/train2/weights/best.pt

### YOLO model qualitative illustrations


#### Qualitative results for close-distance cable harness keypoint detection/localization
**Note:** The following commands use the selected examples from the paper (Fig. 7, panles (a)-(d)) and should produce the same results. Feel free to adjust the 'img' command-line argument to draw the comparison for any image in the dataset.

At the repository root:

    cd cable_harness_pose_estimation/ 

Panel (a):

    python3 scripts/compare_gt_vs_predictions_close_distance.py --data data/cable_harness_pose_test.yaml --weights runs/pose/train/subset_10_total/train2/weights/best.pt --img 31_Color.jpg --display_legends True

Panel (b):

    python3 scripts/compare_gt_vs_predictions_close_distance.py --data data/cable_harness_pose_test.yaml --weights runs/pose/train/subset_10_total/train2/weights/best.pt --img 13_Color.jpg

Panel (c):

    python3 scripts/compare_gt_vs_predictions_close_distance.py --data data/cable_harness_pose_test.yaml --weights runs/pose/train/subset_10_total/train2/weights/best.pt --img 23_Color.jpg 

Panel (d):

    python3 scripts/compare_gt_vs_predictions_close_distance.py --data data/cable_harness_pose_test.yaml --weights runs/pose/train/subset_10_total/train2/weights/best.pt --img 44_Color.jpg

#### Qualitative results for long-distance cable harness keypoint detection/localization (full-scale skeleton estimation)
**Note:** The following commands use the selected examples from the paper (Fig. 8, panles (a)-(l)) and should produce the same results. Feel free to adjust the 'img' command-line argument to draw the comparison for any image in the dataset.

At the repository root:

    cd cable_harness_pose_estimation/ 

Panels (a)-(c):

    python3 scripts/compare_gt_vs_predictions_far_distance.py --data data/cable_harness_pose_test.yaml --weights runs/pose/train/subset_10_total/train2/weights/best.pt --img 74_Color.jpg --display_legends True

Panels (d)-(f):

    python3 scripts/compare_gt_vs_predictions_far_distance.py --data data/cable_harness_pose_test.yaml --weights runs/pose/train/subset_10_total/train2/weights/best.pt --img 75_Color.jpg

Panels (g)-(i):

    python3 scripts/compare_gt_vs_predictions_far_distance.py --data data/cable_harness_pose_test.yaml --weights runs/pose/train/subset_10_total/train2/weights/best.pt --img 98_Color.jpg 

Panels (j)-(l):

    python3 scripts/compare_gt_vs_predictions_far_distance.py --data data/cable_harness_pose_test.yaml --weights runs/pose/train/subset_10_total/train2/weights/best.pt --img 95_Color.jpg

### AprilTag-assisted baseline results (P50/P90 scores and P@T/PCK@T)
At the repository root:

    cd cable_harness_pose_estimation/

    # To solely print the main results
    python3 scripts/tag_recog_from_image.py --images-dir /home/lauri/RCIM-cable-harness-co-manipulation/cable_harness_pose_estimation/datasets/test_with_apriltags --threshold 33

    # To visualize the detections in each image separately (press 'q' for quitting and any other key for proceeding to the next image)
    python3 scripts/tag_recog_from_image.py --images-dir /home/lauri/RCIM-cable-harness-co-manipulation/cable_harness_pose_estimation/datasets/test_with_apriltags --threshold 33 --visualize
