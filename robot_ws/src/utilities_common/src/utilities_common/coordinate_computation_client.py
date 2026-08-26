from custom_msgs.srv import (PixelToPoint,
                             PointToPixel,
                             CameraFrameToRobotFrame,
                             ComputeGraspingPose)
import rospy
import numpy as np
from utilities_common.constants import(
    IMPOSSIBLE_POINT,
    IMPOSSIBLE_PIXEL,
    EE_CAM_ID,
    ST_CAM_ID
)
from geometry_msgs.msg import Pose

class CoordinateComputationClient:
    """
    Docstring for CoordinateComputationClient
    
    This class provides a client interface to interact with the coordinate computation services offered by the CoordinateComputationServer. Note that different
    datatypes are used for points in client-server communication (tuples of three floats) and in the client return values (numpy arrays of three floats).
    Pixels are always represented as tuples of two floats. That is, the node user of this class should always work with numpy arrays for 3D points, while the
    communication with the server uses tuples. In client-server communication, impossible points/pixels with specific values are used to indicate failure,
    while None is used in the communication between the client and the user node for the same purpose.
    """
    def __init__(self):
        success = True
        try:
            rospy.wait_for_service('pixel_to_point', timeout=5.0)
            self.pixel_to_point_client = rospy.ServiceProxy('pixel_to_point', PixelToPoint)
        except rospy.ROSException as e:
            rospy.logerr(f"Service 'pixel_to_point' not available: {e}")
            success = False
        try:
            rospy.wait_for_service('point_to_pixel', timeout=5.0)
            self.point_to_pixel_client = rospy.ServiceProxy('point_to_pixel', PointToPixel)
        except rospy.ROSException as e:
            rospy.logerr(f"Service 'point_to_pixel' not available: {e}")
            success = False
        try:
            rospy.wait_for_service('camera_frame_to_robot_frame', timeout=5.0)
            self.camera_frame_to_robot_frame_client = rospy.ServiceProxy('camera_frame_to_robot_frame', CameraFrameToRobotFrame)
        except rospy.ROSException as e:
            rospy.logerr(f"Service 'camera_frame_to_robot_frame' not available: {e}")
            success = False
        try:
            rospy.wait_for_service('compute_grasping_pose', timeout=5.0)
            self.compute_grasping_pose_client = rospy.ServiceProxy('compute_grasping_pose', ComputeGraspingPose)
        except rospy.ROSException as e:
            rospy.logerr(f"Service 'compute_grasping_pose' not available: {e}")
            success = False

        if not success:
            rospy.logerr("One or more services are not available. CoordinateComputerClient initialization failed.")
            raise rospy.ROSInterruptException

    def from_pixel_to_3D_point_in_CF(self, pixel, camera_id):
        """
        Docstring for from_pixel_to_3D_point_in_CF
        
        :param pixel:
            Description: 2D pixel in image.
            Type: tuple of float, length 2
        
        :param camera_id:
            Description: Camera ID (either end-effector camera or static camera).
            Type: int
        
        :return point:
            Description: 3D point in camera frame.
            Type: numpy.ndarray of shape (3,), dtype=float; None if the conversion fails or the input pixel is invalid
        """
        if pixel is None:
            print("[coordinate_computation_client] Received PixelToPoint converion request with None pixel. Returning None.\n")
            return None
        if camera_id not in [EE_CAM_ID, ST_CAM_ID]:
            print(f"[coordinate_computation_client] Received PixelToPoint converion request with invalid camera id '{camera_id}'. Returning None.\n")
            return None
        point_CF_tuple = self.pixel_to_point_client(pixel, camera_id).point_CF
        if point_CF_tuple == IMPOSSIBLE_POINT:
            print(f"[coordinate_computation_client] Received impossible point '{point_CF_tuple}' from the server. Returning None.")
            return None
        point_CF_np = self.from_tuple_to_np(point_CF_tuple)
        return point_CF_np
    
    def from_3D_point_in_CF_to_pixel(self, point_CF_np, camera_id):
        """
        Docstring for from_3D_point_in_CF_to_pixel
        
        :param point_CF_np:
            Description: 3D point in camera frame.
            Type: numpy.ndarray of shape (3,), dtype=float

        :param camera_id:
            Description: Camera ID (either end-effector camera or static camera).
            Type: int

        :return pixel:
            Description: 2D pixel in image.
            Type: tuple of float, length 2
        """
        if point_CF_np is None:
            print("[coordinate_computation_client] Received PointToPixel converion request with None point. Returning None.\n")
            return None
        if camera_id not in [EE_CAM_ID, ST_CAM_ID]:
            rospy.logerr(f"[coordinate_computation_client] Received PixelToPoint converion request with invalid camera id '{camera_id}'. Returning None.\n")
            return None
        point_CF_tuple = self.from_np_to_tuple(point_CF_np)
        pixel = self.point_to_pixel_client(point_CF_tuple, camera_id).pixel
        if pixel == IMPOSSIBLE_PIXEL:
            print(f"[coordinate_computation_client] Received impossible pixel value {pixel} from the server. Returning None.\n")
            return None
        return pixel
        
    def from_CF_to_RF(self, point_CF_np, camera_id):
        """
        Docstring for from_CF_to_RF
        
        :param point_CF_np:
            Description: 3D point in camera frame.
            Type: numpy.ndarray of shape (3,), dtype=float
        
        :param camera_id:
            Description: Camera ID (either end-effector camera or static camera).
            Type: int

        :return point_RF:
            Description: 3D point in robot frame.
            Type: numpy.ndarray of shape (3,), dtype=float
        """
        if point_CF_np is None:
            print("[coordinate_computation_client] Received CameraFrameToRobotFrame converion request with None point. Returning None.\n")
            return None
        if camera_id not in [EE_CAM_ID, ST_CAM_ID]:
            rospy.logerr(f"[coordinate_computation_client] Received CameraFrameToRobotFrame converion request with invalid camera id '{camera_id}'. Returning None.\n")
            return None
        point_CF_tuple = self.from_np_to_tuple(point_CF_np)
        response = self.camera_frame_to_robot_frame_client(point_CF_tuple, camera_id)
        point_RF_tuple = response.point_RF
        if point_RF_tuple == IMPOSSIBLE_POINT:
            print(f"[coordinate_computation_client] Received impossible point {point_RF_tuple} from the server. Returning None.\n")
            return None
        else:
            point_RF_np = self.from_tuple_to_np(point_RF_tuple)
            return point_RF_np

    def compute_grasping_pose(self, keypoint_a, keypoint_b, camera_id, stamp=None):
        """
        Docstring for compute_grasping_pose

        :param keypoint_a:
            Description: First keypoint.
            Type: custom_msgs/Keypoint

        :param keypoint_b:
            Description: Second keypoint.
            Type: custom_msgs/Keypoint

        :param camera_id:
            Description: Camera ID.
            Type: int

        :param stamp:
            Description: ROS time stamp.
            Type: rospy.Time

        :return grasping_pose:
            Description: Grasping pose.
            Type: geometry_msgs/Pose
        """
        if camera_id not in [EE_CAM_ID, ST_CAM_ID]:
            rospy.logerr(f"[coordinate_computation_client] Received ComputeGraspingPose request with invalid camera id '{camera_id}'. Returning empty Pose.\n")
            return Pose()
        if keypoint_a is None or not keypoint_a.is_visible or keypoint_b is None or not keypoint_b.is_visible:
            print("[coordinate_computation_client] Received ComputeGraspingPose request with invisible keypoints. Returning empty Pose.")
            return Pose()
        if stamp is None:
            stamp = rospy.Time(0)
        response = self.compute_grasping_pose_client(keypoint_a=keypoint_a,
                                                     keypoint_b=keypoint_b,
                                                     camera_id=camera_id,
                                                     stamp=stamp)
        return response.grasping_pose
    
    def from_np_to_tuple(self, np_array):
        return tuple(np_array.tolist())
    
    def from_tuple_to_np(self, tuple_array):
        return np.array(tuple_array)