#! /usr/bin/python3
from ultralytics import YOLO
import argparse
import yaml
import os
import numpy as np
import matplotlib.pyplot as plt



# Distance tolerance thresholds for PCK values (in pixels)
T1 = 33
T2 = 66

# Confidence tolerance thresholds
# tau1 = 0.25 # YOLO default
# tau2 = 0.5
# tau3 = 0.8
# tau4 = 0.85
# tau5 = 0.9 # The one used in the current system implementation
# tau6 = 0.95

tau0 = 0.9 # The one used in the current system implementation

TITLE_FS = 15
LABEL_FS = 15
TICK_FS = 12
LEGEND_FS = 14

class ImageWithLabel():
    def __init__(self, id, img, label):
        self.id = id
        self.img = img
        self.label = label

class CustomYoloPoseModelEvaluator():
    def __init__(self, weights, data):
        self.model = YOLO(weights)
        self.data = data
        self.samples = self.get_img_label_pairs()
        self.results = self.get_results()
        self.num_of_keypoints = self.get_num_of_keypoints()
        self.tau_series = self.get_tau_series()
        self.output_dir = self.get_output_dir()
        
    def get_output_dir(self):
        with open(self.data, "r") as f:
            self.data = yaml.safe_load(f)
        
        output_dir = self.data["output_dir"]
        return output_dir

    def process_results_and_plot_data(self):

        print(f"\nComputing and plotting percentiles...")
        tau_values = [tau0]
        T_values = [T1]
        for i, tau in enumerate(tau_values):
            print(f"\ntau = {tau} ({i+1}/{len(tau_values)})...\n")
            self.compute_and_plot_percentiles(tau)

        # OPTION (a)
        # For drawing the PCK@T/P@T graphs presented in the paper and printing the respective numeric values,
        # uncomment the two lines below (and comment out the alernative definitions)
        subgroups = [list(range(self.num_of_keypoints)), [1, 2]]
        subgroup_names = ["all keypoints", "grasp-critical keypoints"]

        # OPTION (b)
        # For drawing the PCK@T/P@T graphs for kp1 and kp2 separately and printing the respective numeric values,
        # uncomment the two lines below (and comment out the alernative definitions)
        # subgroups = [[1], [2]]
        # subgroup_names = ["keypoint 1", "keypoint 2"]

        line_styles = ["-", "--"]
        title = rf"PCK@$T_1$ and P@$T_1$ vs. confidence"
        print(f"\nComputing and plotting PCK and P against confidence for multiple keypoint subgroups: {subgroup_names}...")
        self.compute_and_plot_PCK_and_P_against_conf_for_multiple_subgroups(T=T1, subgroups=subgroups, subgroup_names=subgroup_names, line_styles=line_styles, title=title)

        plt.show()
        
        
    def get_num_of_keypoints(self):
        num_of_keypoints = None
        for sample in self.samples:
            kp_list = self.get_yolo_label_data_as_keypoint_list(label=sample.label)
            if num_of_keypoints is None:
                num_of_keypoints = len(kp_list)
            elif num_of_keypoints != len(kp_list):
                print(f"!!!WARNING!!!\nInconsistent number of keypoints among the lables. It is assumed that each label is defined "
                      f"for an instance of the same class (cable harness) and therefore having constant number of keypoints. Raising an exeption.\n")
                raise Exception("Inconsistent label format detected!")
            
        return num_of_keypoints
    def get_best_conf_with_id(self, results):
        boxes = results.boxes
        best_conf = 0
        best_id = 0
        for i in range(len(boxes.conf.numpy())):
            conf = boxes.conf.numpy()[i]
            if conf > best_conf:
                best_conf = conf
                best_id = i
        return best_conf, best_id

    def get_keypoint_predictions(self, sample_id):
        results = self.results[sample_id]
        img_shape = results.orig_shape
        keypoint_arrays = results.keypoints.data.numpy()
        obj_conf, i = self.get_best_conf_with_id(results)
        return keypoint_arrays[i], obj_conf, img_shape
        

    def get_yolo_label_data_as_keypoint_list(self, label):
        """
        The function assumes only one object per label! Return list of keypoints, where each keypoint is a list of [x, y, visibility].
            visibility == 0 => not visible
            visibility == 1 => occluded but present
            visibility == 2 => visible
        """
        f = open(label, "r")
        data = [float(val) for val in f.readline().split()]
        f.close()
        keypoints = []
        
        for i in range(5, len(data), 3):
            keypoints.append([data[i], data[i+1], data[i+2]])
        return keypoints
    
    def get_results(self):
        results_tot = {}
        for sample in self.samples:
            results = self.model.predict(sample.img)
            # self.internal_conf_threshold = self.model.predictor.args.conf
            results = results[0].cpu()
            results_tot[sample.id] = results
        return results_tot

    def get_2d_distance(self, p1, p2):
        x1, y1 = p1
        x2, y2 = p2
        distance = ((x1 - x2)**2 + (y1 - y2)**2)**0.5
        return distance


    def compute_and_plot_percentiles(self, tau):
        kp_errors = np.full((len(self.samples), self.num_of_keypoints), np.nan, dtype=float)
        h, w = None, None
        for sample_idx, sample in enumerate(self.samples):
            kps_pred, obj_conf, img_shape = self.get_keypoint_predictions(sample.id)
            if h is None and w is None:
                h, w = img_shape
            else:
                assert (h, w) == img_shape, f"Inconsistent image shapes among the samples. Expected ({h}, {w}), got {img_shape} for sample '{sample.id}'."
            kps_gt = self.get_yolo_label_data_as_keypoint_list(sample.label)
            for i, kp_gt in enumerate(kps_gt):
                kp_pred = kps_pred[i]
                x_gt = kp_gt[0]*w
                y_gt = kp_gt[1]*h
                visible_gt = (kp_gt[2] != 0) # 0 -> invisible; 1 -> occluded; 2 -> completely visible
                x_pred, y_pred, kp_conf = kp_pred
                    
                # For now, this seems the best and most consistent visibility logic. Modify in the future if needed.
                inside_visible_area = (0 <= x_pred <= w) and (0 <= y_pred <= h) and not (x_pred == 0 and y_pred == 0)
                visible_pred = (kp_conf >= tau) and inside_visible_area

                if visible_gt and visible_pred:
                    kp_error = self.get_2d_distance((x_gt, y_gt), (x_pred, y_pred))
                    kp_errors[sample_idx, i] = kp_error
                
        P50_per_kp = np.nanpercentile(kp_errors, 50, axis=0)
        P50_tot = np.nanpercentile(kp_errors, 50)
        P90_per_kp = np.nanpercentile(kp_errors, 90, axis=0)
        P90_tot = np.nanpercentile(kp_errors, 90)

        task_critical_kp_indices = [1, 2]
        task_critical_errors = kp_errors[:, task_critical_kp_indices]

        P50_task_critical, P90_task_critical = np.nanpercentile(task_critical_errors, [50, 90])

        print()
        print(f"    ### P50 and P90 scores ###")
        print(f"        50th percentile per-keypoint error: {P50_per_kp} px")
        print(f"        90th percentile per-keypoint error: {P90_per_kp} px")
        print(f"        50th percentile total keypoint error: {P50_tot} px")
        print(f"        90th percentile total keypoint error: {P90_tot} px")
        print(f"        50th percentile task-critical keypoint error (kp indices {task_critical_kp_indices}): {P50_task_critical} px")
        print(f"        90th percentile task-critical keypoint error (kp indices {task_critical_kp_indices}): {P90_task_critical} px")
        self.plot_percentiles(P50_tot, P90_tot, P50_per_kp, P90_per_kp, tau)


    def plot_percentiles(self, P50_tot, P90_tot, P50_per_kp, P90_per_kp, tau, title=None):

        if title is None:
            if tau == tau0:
                title = rf"Percentiles of localization error at $\tau_0$"
            else:
                title = f"Percentiles of localization error at tau={tau}"

        P50_per_kp = np.asarray(P50_per_kp, dtype=float)
        P90_per_kp = np.asarray(P90_per_kp, dtype=float)

        K = self.num_of_keypoints
        assert len(P50_per_kp) == K, f"Expected P50_per_kp length {K}, got {len(P50_per_kp)}"
        assert len(P90_per_kp) == K, f"Expected P90_per_kp length {K}, got {len(P90_per_kp)}"

        labels = ["total"] + ["kp" + str(i) for i in range(K)]

        p50_vals = np.concatenate(([float(P50_tot)], P50_per_kp))
        p90_vals = np.concatenate(([float(P90_tot)], P90_per_kp))

        x = np.arange(len(labels))
        width = 0.35

        plt.figure()

        plt.bar(x - width / 2, p50_vals, width, label="P50", color="orange")
        plt.bar(x + width / 2, p90_vals, width, label="P90", color="blue")

        thresholds = [
            (T1, f"$T_1$", "green"),
            (T2, f"$T_2$", "red"),
        ]

        for y, label, color in thresholds:
            plt.axhline(
                y=y,
                linestyle="--",
                linewidth=1.0,
                color=color,
                alpha=0.8,
                zorder=0,  # ensure behind bars
                label=label
            )

        title_fs = TITLE_FS
        label_fs = LABEL_FS
        tick_fs = TICK_FS
        legend_fs = LEGEND_FS

        plt.xticks(x, labels, fontsize=tick_fs)
        plt.yticks(fontsize=tick_fs)
        plt.ylabel("Localization error (px)", fontsize=label_fs)
        plt.title(title, fontsize=title_fs)
        plt.legend(fontsize=legend_fs)
        plt.tight_layout()
        output_path_pdf = os.path.join(self.output_dir, "P50_and_P90.pdf")
        output_path_png = os.path.join(self.output_dir, "P50_and_P90.png")
        plt.savefig(output_path_pdf, bbox_inches="tight")
        plt.savefig(output_path_png, dpi=300, bbox_inches="tight")


    def compute_and_plot_PCK_and_P_against_conf_for_multiple_subgroups(self, T=None, T_values=None, subgroups=None, subgroup_names=None, line_styles=None, title=None):
        if subgroups is None:
            subgroups = [list(range(self.num_of_keypoints))]
        if subgroup_names is None:
            subgroup_names = [f"subgroup {i+1}" for i in range(len(subgroups))]
        if line_styles is None:
            line_styles = ["-"] * len(subgroups)
        if T is None and T_values is None:
            print("Error: Either T or T_values must be provided.")
            return
        if T is not None and T_values is None:
            T_values = [T] * len(subgroups)
        if len(T_values) != len(subgroups) or len(subgroup_names) != len(subgroups) or len(line_styles) != len(subgroups):
            print("Error: Lengths of T_values, subgroups, subgroup_names, and line_styles must match.")
            return

        PCK_values_array = []
        P_values_array = []
        for i, (kp_indices, T) in enumerate(zip(subgroups, T_values)):

            PCK_values, P_values = self.get_PCK_and_P_against_conf_selective(T=T, kp_indices=kp_indices, subgroup_name=subgroup_names[i])
            PCK_values_array.append(PCK_values)
            P_values_array.append(P_values)
        self.plot_multiple_PCK_and_P_against_conf(self.tau_series, PCK_values_array, P_values_array, T_values, line_styles=line_styles, subgroup_names=subgroup_names, title=title)

    def get_PCK_and_P_against_conf_selective(self, T, kp_indices=None, subgroup_name=None):
        if kp_indices is None:
            kp_indices = list(range(self.num_of_keypoints))
        if subgroup_name is None:
            subgroup_name = "???"

        PCK_values = np.zeros_like(self.tau_series, dtype=float)
        P_values = np.zeros_like(self.tau_series, dtype=float)
        for i, tau in enumerate(self.tau_series):
            PCK, P = self.get_PCK_and_P_selective(T=T, tau=tau, kp_indices=kp_indices)
            PCK_values[i] = PCK
            P_values[i] = P
        for tau in [tau0]:
            P_tau = np.interp(tau, self.tau_series, P_values)
            PCK_tau = np.interp(tau, self.tau_series, PCK_values)
            T_str = self.get_T_str_for_prints(T=T)
            print()
            print(f"    ### PCK@{T_str} and P@{T_str} for selected subgroup: \"{subgroup_name}\" with tau = {tau} ###")
            print(f"        PCK@{T_str}: {PCK_tau:.3f}\n"
                  f"        P@{T_str}: {P_tau:.3f}\n")
        return PCK_values, P_values

    def get_T_str_for_graphs(self, T):
        if T == T1:
            return "$T_1$"
        elif T == T2:
            return "$T_2$"
        else:
            return f"{T}px"

    def get_T_str_for_prints(self, T):
            if T == T1:
                return "T1"
            elif T == T2:
                return "T2"
            else:
                return f"{T}px"

    def plot_PCK_and_P_against_conf(self, tau_series, PCK_values, P_values, T, kp_indices=None):
        if kp_indices is None:
            kp_indices = list(range(self.num_of_keypoints))
        plt.figure()
        T_str = self.get_T_str_for_graphs(T)

        plt.plot(tau_series, PCK_values, marker='none', label=f"PCK@{T_str}", color="orange", linewidth=2)
        plt.plot(tau_series, P_values, marker='none', label=f"P@{T_str}", color="blue", linewidth=2)
        plt.axvline(
            x=tau0,
            linestyle="--",
            linewidth=1.0,
            color="black",
            alpha=0.8,
            zorder=0,  # ensure at the background
            label=rf"$\tau_0$"
        )
        plt.xlabel(rf"$\tau$")
        plt.ylabel("Value (%)")
        if len(kp_indices) == self.num_of_keypoints:
            plt.title(f"PCK@{T_str} and P@{T_str} vs. confidence (all keypoints)")
        else:
            plt.title(f"PCK@{T_str} and P@{T_str} vs. confidence (selected keypoints: {kp_indices})")
        plt.legend()
        plt.grid()
        plt.tight_layout()
    
    def plot_multiple_PCK_and_P_against_conf(self, tau_series, PCK_values_array, P_values_array, T_values, subgroup_names=None, line_styles=None, title=None):

        if subgroup_names is None:
            subgroup_names = [f"subgroup {i+1}" for i in range(len(PCK_values_array))]

        if line_styles is None:
            line_styles = ["-"] * len(PCK_values_array)

        plt.figure()
        for i, (PCK_values, P_values, T, line_style, subgroup_name) in enumerate(zip(PCK_values_array, P_values_array, T_values, line_styles, subgroup_names)):
            T_str = self.get_T_str_for_graphs(T)

            plt.plot(tau_series, PCK_values, marker='none', linestyle=line_style, label=f"PCK@{T_str} ({subgroup_name})", color="orange", linewidth=2)
            plt.plot(tau_series, P_values, marker='none', linestyle=line_style, label=f"P@{T_str} ({subgroup_name})", color="blue", linewidth=2)
        plt.axvline(
            x=tau0,
            linestyle="--",
            linewidth=1.0,
            color="black",
            alpha=0.8,
            zorder=0,  # ensure at the background
            label=rf"$\tau_0$"
        )

        title_fs = TITLE_FS
        label_fs = LABEL_FS
        tick_fs = TICK_FS
        legend_fs = LEGEND_FS

        plt.xlabel(rf"$\tau$", fontsize=label_fs)
        plt.ylabel("Value (%)", fontsize=label_fs)
        plt.xticks(fontsize=tick_fs)
        plt.yticks(fontsize=tick_fs)
        if title is not None:
            plt.title(title, fontsize=title_fs)
        else:
            plt.title(f"PCK@T and P@T vs. confidence", fontsize=title_fs)

        plt.legend(fontsize=legend_fs)
        plt.grid()
        plt.xlim(-0.025, 1.025)
        plt.ylim(0, 120)
        plt.tight_layout()
        output_path_pdf = os.path.join(self.output_dir, "PCK_and_P.pdf")
        output_path_png = os.path.join(self.output_dir, "PCK_and_P.png")
        plt.savefig(output_path_pdf, bbox_inches="tight")
        plt.savefig(output_path_png, dpi=300, bbox_inches="tight")

    def get_tau_series(self):
        confs_raw = []
        for sample in self.samples:
            kps_pred, obj_conf, img_shape = self.get_keypoint_predictions(sample.id)
            for kp in kps_pred:
                x, y, conf = kp
                confs_raw.append(conf)
        tau_series = np.quantile(confs_raw, np.linspace(0, 1, 101))
        tau_series = np.unique(tau_series)
        return tau_series

                

    
    def get_PCK_and_P_selective(self, T, tau, kp_indices=None):
        """
        T: distance threshold in px
        tau: confidence threshold ([0...1])
        kp_indices: list of keypoint indices to consider (None means all keypoints)
        """
        if kp_indices is None:
            kp_indices = list(range(self.num_of_keypoints))

        CD = 0 # Correct detection count
        ID = 0 # Incorrect detection count
        HD = 0 # Hallucinated detection count
        MD = 0 # Missing (expected) detection count
        CAD = 0 # Correctly absent detection count

        h, w = None, None
        for sample in self.samples:
            kps_pred, obj_conf, img_shape = self.get_keypoint_predictions(sample.id)
            if h is None and w is None:
                h, w = img_shape
            else:
                assert (h, w) == img_shape, f"Inconsistent image shapes among the samples. Expected ({h}, {w}), got {img_shape} for sample '{sample.id}'."
            kps_gt = self.get_yolo_label_data_as_keypoint_list(sample.label)
            for i, kp_gt in enumerate(kps_gt):
                if i not in kp_indices:
                    # Skipping keypoint with index i as it is not included in kp_indices
                    continue
                kp_pred = kps_pred[i]
                x_gt = kp_gt[0]*w
                y_gt = kp_gt[1]*h
                visible_gt = (kp_gt[2] != 0) # 0 -> invisible; 1 -> occluded; 2 -> completely visible
                x_pred, y_pred, conf = kp_pred
                # For now, this seems the best and most consistent visibility logic. Modify in the future if needed.
                inside_visible_area = (0 <= x_pred <= w) and (0 <= y_pred <= h) and not (x_pred == 0 and y_pred == 0)
                visible_pred = (conf >= tau) and inside_visible_area
                
                if visible_gt:
                    if visible_pred:
                        kp_error = self.get_2d_distance((x_gt, y_gt), (x_pred, y_pred))
                        if kp_error <= T:
                            CD += 1
                        else:
                            ID += 1
                    else:
                        MD += 1
                else:
                    if visible_pred:
                        HD += 1
                    else:
                        CAD += 1
        
        if CD == 0:
            print()
            print(f"    Warning: No valid keypoints found for the given kp_indices {kp_indices} with tau = {tau}. Returning PCK and P as 0.")
            print(f"    CD: {CD}, ID: {ID}, MD: {MD}, HD: {HD}, CAD: {CAD}")
            return 0.0, 0.0
        PCK = CD / (CD + ID + MD) * 100
        P = CD / (CD + ID + HD) * 100
        return PCK, P


    def get_label_paths(self):
        with open(self.data, "r") as f:
            data = yaml.safe_load(f)

        root = data["path"]

        test_set_path = os.path.join(root, 'labels')
        label_file_names = os.listdir(test_set_path)
        label_file_names = self.sort_by_id(label_file_names)
        label_paths = []
        for file_name in label_file_names:
            path = os.path.join(test_set_path, file_name)
            label_paths.append(path)

        return label_paths
    

    
    def get_label_path_from_img_path(self, img_path):
        label_path = img_path.replace('images', 'labels').split('.')[0] + '.txt'
        return label_path
    
    def get_img_label_pairs(self):
        with open(self.data, "r") as f:
            data = yaml.safe_load(f)

        root = data["path"]

        imgs_path = os.path.join(root, 'images')
        img_file_names = os.listdir(imgs_path)
        img_file_names = self.sort_by_id(img_file_names)
        imgs_with_labels = []
        for img_name in img_file_names:
            id = img_name.split('.')[0]
            img_path = os.path.join(imgs_path, img_name)
            label_path = self.get_label_path_from_img_path(img_path)
            img_with_label = ImageWithLabel(id=id, img=img_path, label=label_path)
            imgs_with_labels.append(img_with_label)
        return imgs_with_labels
    
    def sort_by_id(self, img_paths):
        """
        Sorts the image paths by the ID number in the filename.
        """
        def get_id_from_filename(filename):
            return int(filename.split('_')[0])

        sorted_img_paths = sorted(img_paths, key=get_id_from_filename)
        return sorted_img_paths

def main(weights, data):
    print()
    evaluator = CustomYoloPoseModelEvaluator(weights=weights, data=data)
    
    evaluator.process_results_and_plot_data()
                
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", help="Path to pretrained starting weights", default="yolo11n-pose.pt",type=str)
    parser.add_argument("--data", help="Path to YAML file that specifies the dataset details", default="data/cable_harness_pose.yaml",type=str)
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args.weights, args.data)