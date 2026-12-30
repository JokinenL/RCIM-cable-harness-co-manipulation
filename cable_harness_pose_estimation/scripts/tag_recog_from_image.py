#!/usr/bin/env python3
"""Detect configured AprilTags in still images without ROS."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence, Tuple

import cv2
import numpy as np


PixelPoint = Tuple[float, float]
DEFAULT_TAG_IDS = (1, 2)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
MAX_DISPLAY_WIDTH = 800
MAX_DISPLAY_HEIGHT = 600


@dataclass(frozen=True)
class TagDetection:
    """Pixel-space center and corner coordinates for one AprilTag."""

    center: PixelPoint
    corners: tuple[PixelPoint, PixelPoint, PixelPoint, PixelPoint]


class AprilTagImageDetector:
    """Find two configured tag IDs from the AprilTag 36h11 family."""

    def __init__(self, tag_ids: Sequence[int] = DEFAULT_TAG_IDS):
        tag_ids = tuple(int(tag_id) for tag_id in tag_ids)
        if len(tag_ids) != 2 or len(set(tag_ids)) != 2:
            raise ValueError("tag_ids must contain exactly two distinct IDs")

        aruco = getattr(cv2, "aruco", None)
        if aruco is None:
            raise RuntimeError(
                "OpenCV AprilTag support is unavailable; install "
                "opencv-contrib-python or the system OpenCV contrib package"
            )

        self._aruco = aruco
        self._dictionary = aruco.getPredefinedDictionary(
            aruco.DICT_APRILTAG_36h11
        )
        if any(
            tag_id < 0 or tag_id >= len(self._dictionary.bytesList)
            for tag_id in tag_ids
        ):
            raise ValueError("tag IDs are outside the AprilTag 36h11 dictionary")
        self.tag_ids = frozenset(tag_ids)

        if hasattr(aruco, "ArucoDetector"):
            self._parameters = aruco.DetectorParameters()
            self._detector = aruco.ArucoDetector(
                self._dictionary, self._parameters
            )
        else:
            self._parameters = aruco.DetectorParameters_create()
            self._detector = None

    def detect(self, image: np.ndarray) -> dict[int, TagDetection | None]:
        """Return configured detections keyed by ID, with pixel coordinates.

        The input may be grayscale, BGR, or BGRA. Coordinates use the image's
        pixel coordinate system and are returned as floating-point (x, y).
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("image must be a non-empty NumPy array")
        if image.dtype != np.uint8:
            raise ValueError("image pixel values must use uint8")

        if image.ndim == 2:
            grayscale = image
        elif image.ndim == 3 and image.shape[2] == 3:
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 3 and image.shape[2] == 4:
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError("image must be grayscale, BGR, or BGRA")

        if self._detector is not None:
            corners, ids, _ = self._detector.detectMarkers(grayscale)
        else:
            corners, ids, _ = self._aruco.detectMarkers(
                grayscale,
                self._dictionary,
                parameters=self._parameters,
            )

        if ids is None:
            return {}

        detections: dict[int, TagDetection | None] = {
            tag_id: None for tag_id in self.tag_ids
        }
        for marker_corners, tag_id in zip(corners, ids.flatten()):
            tag_id = int(tag_id)
            if tag_id not in self.tag_ids:
                continue

            points = marker_corners.reshape(4, 2)
            pixel_corners = tuple(
                (float(x), float(y)) for x, y in points
            )
            center = (
                float(points[:, 0].mean()),
                float(points[:, 1].mean()),
            )
            detections[tag_id] = TagDetection(
                center=center,
                corners=pixel_corners,
            )

        return detections

    def calculate_metrics(
        self,
        predictions: Mapping[str, Mapping[int, TagDetection | None]],
        target_positions: Mapping[
            str, Mapping[str | int, Sequence[float] | None]
        ],
        threshold: float,
    ) -> tuple[float, float, float, float]:
        """Return PCK@T and P@T as percentages for a set of images.

        PCK@T divides correct localized target points by the number of target
        points. P@T divides them by the number of predicted detections.
        """
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be a finite non-negative number")

        target_count = sum(
            target is not None
            for tags in target_positions.values()
            for target in tags.values()
        )
        prediction_count = sum(
            detection is not None
            for tags in predictions.values()
            for detection in tags.values()
        )
        correct_count = 0
        errors = []

        for image_name, target_tags in target_positions.items():
            image_predictions = predictions.get(image_name, {})
            for tag_id, target in target_tags.items():
                if target is None:
                    print(f"[calculate_metrics] Target with tag ID {tag_id} not visibile in image {image_name}")
                    continue
                if len(target) != 2:
                    raise ValueError(
                        f"[calculate_metrics] Target for image {image_name}, tag {tag_id} "
                        "must contain x and y coordinates"
                    )
                target_x, target_y = map(float, target)
                if not np.isfinite((target_x, target_y)).all():
                    raise ValueError(
                        f"[calculate_metrics] Target for image {image_name}, tag {tag_id} "
                        "must contain finite coordinates"
                    )

                detection = image_predictions.get(int(tag_id))
                if detection is None:
                    continue

                error = np.hypot(
                    detection.center[0] - target_x,
                    detection.center[1] - target_y,
                )
                errors.append(error)
                if error <= threshold:
                    correct_count += 1

        pck_at_t = 100.0 * correct_count / target_count if target_count else 0.0
        p_at_t = (
            100.0 * correct_count / prediction_count if prediction_count else 0.0
        )
        errors_np = np.array(errors)
        p_50 = np.percentile(errors_np, 50)
        p_90 = np.percentile(errors_np, 90)
        return pck_at_t, p_at_t, p_50, p_90

    def draw_detections(
        self,
        image: np.ndarray,
        detections: dict[int, TagDetection | None],
    ) -> np.ndarray:
        """Return a copy of the image with detected tag outlines and centers."""
        if image.ndim == 2:
            annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            annotated = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.ndim == 3 and image.shape[2] == 3:
            annotated = image.copy()
        else:
            raise ValueError("image must be grayscale, BGR, or BGRA")

        for tag_id, detection in detections.items():
            if detection is None:
                continue
            corners = np.rint(detection.corners).astype(np.int32)
            center = tuple(np.rint(detection.center).astype(np.int32))
            cv2.polylines(
                annotated,
                [corners.reshape((-1, 1, 2))],
                isClosed=True,
                color=(0, 255, 0),
                thickness=2,
            )
            cv2.circle(annotated, center, 4, (0, 0, 255), thickness=-1)
            cv2.putText(
                annotated,
                f"ID: {tag_id}",
                (center[0] + 8, center[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        return annotated

    def draw_gt(self,
                image: np.ndarray,
                target_positions: Mapping[
            str, Mapping[str | int, Sequence[float] | None]
                ],
                img_of_interest: str
    ) -> np.ndarray:

        if image.ndim == 2:
            annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            annotated = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.ndim == 3 and image.shape[2] == 3:
            annotated = image.copy()
        else:
            raise ValueError("image must be grayscale, BGR, or BGRA")
        
        for image_name, target_tags in target_positions.items():
            if image_name != img_of_interest:
                continue
            for tag_id, target in target_tags.items():
                if target is None:
                    print(f"[draw_gt] Target with tag ID {tag_id} not visibile in image {image_name}")
                    continue
                if len(target) != 2:
                    raise ValueError(
                        f"[draw_gt] Target for image {image_name}, tag {tag_id} "
                        "must contain x and y coordinates"
                    )
                target_x, target_y = map(float, target)
                if not np.isfinite((target_x, target_y)).all():
                    raise ValueError(
                        f"[draw_gt] Target for image {image_name}, tag {tag_id} "
                        "must contain finite coordinates"
                    )
                center = (int(target_x), int(target_y))
                cv2.circle(annotated, center, 3, (255, 0, 0), thickness=-1)
        return annotated


def _resize_for_display(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(
        1.0,
        MAX_DISPLAY_WIDTH / width,
        MAX_DISPLAY_HEIGHT / height,
    )
    if scale == 1.0:
        return image

    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Detect AprilTag 36h11 IDs in every image in a folder."
    )
    default_images_dir = Path(__file__).resolve().parent.parent / "images"
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=default_images_dir,
        help=f"folder of images (default: {default_images_dir})",
    )
    parser.add_argument(
        "--target-positions",
        type=Path,
        help="JSON file of target pixel coordinates (defaults to images-dir/target_positions.json)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=10.0,
        help="localization threshold in pixels (default: 10)",
    )
    parser.add_argument(
        "--tag-ids",
        type=int,
        nargs=2,
        metavar=("ID_A", "ID_B"),
        default=DEFAULT_TAG_IDS,
        help="the two tag IDs to report (default: 1 2)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="show annotated images; press any key for next, q or Esc to quit",
    )
    args = parser.parse_args(argv)

    if not args.images_dir.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {args.images_dir}")

    target_positions_path = args.target_positions or (
        args.images_dir / "target_positions.json"
    )
    if not target_positions_path.is_file():
        raise FileNotFoundError(
            f"Target positions file does not exist: {target_positions_path}"
        )
    target_positions = json.loads(
        target_positions_path.read_text(encoding="utf-8")
    )
    if not isinstance(target_positions, dict):
        raise ValueError("Target positions JSON must contain an object")

    image_paths = sorted(
        path
        for path in args.images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    missing_targets = [
        path.name for path in image_paths if path.name not in target_positions
    ]
    if missing_targets:
        raise ValueError(
            "Target positions missing for image(s): "
            + ", ".join(missing_targets)
        )

    detector = AprilTagImageDetector(args.tag_ids)
    window_name = "AprilTag detections"
    predictions: dict[str, dict[int, TagDetection | None]] = {}

    try:
        for image_path in image_paths:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            detections = detector.detect(image)
            predictions[image_path.name] = detections
            if not detections:
                print(f"{image_path.name}: no configured tags detected")
            else:
                tag_results = (
                    f"{tag_id}=NOT FOUND"
                    if detection is None
                    else (
                        f"{tag_id}=(x={detection.center[0]:.1f}, "
                        f"y={detection.center[1]:.1f})"
                    )
                    for tag_id, detection in sorted(detections.items())
                )
                print(
                    f"{image_path.name}: detected tags: "
                    f"{', '.join(tag_results)}"
                )

            if args.visualize:
                annotated = detector.draw_detections(image, detections)
                targets_reshaped = {
                        image_name: target_positions[image_name]
                        for image_name in predictions
                    }
                current_img_name = image_path.name
                annotated = detector.draw_gt(image=annotated, target_positions=targets_reshaped, img_of_interest=current_img_name)
                cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
                cv2.imshow(window_name, _resize_for_display(annotated))
                quit_requested = False
                while True:
                    key = cv2.waitKey(50)
                    window_is_visible = (
                        cv2.getWindowProperty(
                            window_name, cv2.WND_PROP_VISIBLE
                        )
                        >= 1
                    )

                    if not window_is_visible:
                        break

                    if key != -1:
                        quit_requested = (key & 0xFF) in (27, ord("q"))
                        break

                if quit_requested:
                    break
    finally:
        if args.visualize:
            cv2.destroyAllWindows()

    evaluated_targets = {
        image_name: target_positions[image_name]
        for image_name in predictions
    }
    pck_at_t, p_at_t, p_50, p_90 = detector.calculate_metrics(
        predictions,
        evaluated_targets,
        args.threshold,
    )
    print("\n### FINAL RESULTS ###")
    print(f"PCK@{args.threshold:g}px: {pck_at_t:.2f}%")
    print(f"P@{args.threshold:g}px: {p_at_t:.2f}%")
    print(f"P50: {p_50} px")
    print(f"P90: {p_90} px")



if __name__ == "__main__":
    main()