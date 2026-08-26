#!/usr/bin/env python3
import rospy
import numpy as np
from utilities_cv import CoordinateComputer
from utilities_common.constants import(
    ST_IMAGE_TOPIC,
    ST_DEPTH_TOPIC,
    ST_DEPTH_CAMERA_INFO_TOPIC,
    ST_CAMERA_TF_FRAME,
    ROBOT_TF_FRAME,
    EE_CAMERA_TF_FRAME,
    EE_IMAGE_TOPIC,
    EE_DEPTH_TOPIC,
    EE_DEPTH_CAMERA_INFO_TOPIC,
    EE_CAM_ID,
    ST_CAM_ID,
    IMPOSSIBLE_POINT,
    IMPOSSIBLE_PIXEL
)
from custom_msgs.srv import (ComputeGraspingPose, ComputeGraspingPoseResponse,
                             PixelToPoint, PixelToPointResponse,
                             PointToPixel, PointToPixelResponse,
                             CameraFrameToRobotFrame, CameraFrameToRobotFrameResponse)
from geometry_msgs.msg import Pose


class CoordinateComputationServer:
    """
    Docstring for CoordinateComputationServer
    
    This class implements a ROS node that provides services for coordinate computations related to camera and robot frames. Note that different
    datatypes are used for points  in client-server communication (tuples of three floats) and internal computations with the CoordinateComputer
    helper class (numpy arrays of three floats). Pixels are always represented as tuples of two floats. While None is used internally (in server-CoordinateComputer
    communication) to indicate failure in computations, impossible points/pixels with specific values are used in client-server communication to indicate failure.
    """

    def __init__(self):
        rospy.init_node("coordinate_computation_server")

        
        
        self.coordinate_computer_st = CoordinateComputer(robot_tf_frame=ROBOT_TF_FRAME,
                                          camera_tf_frame=ST_CAMERA_TF_FRAME,
                                          image_topic=ST_IMAGE_TOPIC,
                                          depth_topic=ST_DEPTH_TOPIC,
                                          depth_camera_info_topic=ST_DEPTH_CAMERA_INFO_TOPIC)
        self.coordinate_computer_ee = CoordinateComputer(robot_tf_frame=ROBOT_TF_FRAME,
                                          camera_tf_frame=EE_CAMERA_TF_FRAME,
                                          image_topic=EE_IMAGE_TOPIC,
                                          depth_topic=EE_DEPTH_TOPIC,
                                          depth_camera_info_topic=EE_DEPTH_CAMERA_INFO_TOPIC)

        self.compute_grasping_pose_server = rospy.Service('compute_grasping_pose', ComputeGraspingPose, self.handle_compute_grasping_pose) 
        self.pixel_to_point_server = rospy.Service('pixel_to_point', PixelToPoint, self.handle_pixel_to_point) 
        self.point_to_pixel_server = rospy.Service('point_to_pixel', PointToPixel, self.handle_point_to_pixel) 
        self.camera_frame_to_robot_frame_server = rospy.Service('camera_frame_to_robot_frame', CameraFrameToRobotFrame, self.handle_camera_frame_to_robot_frame)
        rospy.loginfo("coordinate_computation_server initialized succesfully.\n")

    def handle_compute_grasping_pose(self, req):
        """
        Docstring for handle_compute_grasping_pose
        
        :param req:
            Description: Request containing two keypoints (custom_msgs/Keypoint) surrounding the desired grasping point, camera ID (int) and time stamp (rospy.Time).
            Type: custom_msgs/ComputeGraspingPoseRequest

        :return:
            Description: Response containing the computed grasping pose (geometry_msgs/Pose). Returns a response with an empty pose if either of the keypoints
                         is invisible or None, or if an invalid camera ID is provided.
            Type: custom_msgs/ComputeGraspingPoseResponse
        """
        if req.camera_id == EE_CAM_ID:
            grasping_pose = self.coordinate_computer_ee.get_grasping_pose(req.keypoint_a, req.keypoint_b, req.stamp)
        elif req.camera_id == ST_CAM_ID:
            grasping_pose = self.coordinate_computer_st.get_grasping_pose(req.keypoint_a, req.keypoint_b, req.stamp)
        else:
            rospy.logerr(f"[coordinate_computation_server] Invalid camera ID: {req.camera_id}. Returning empty pose.")
            return ComputeGraspingPoseResponse(grasping_pose=Pose())

        return ComputeGraspingPoseResponse(grasping_pose=grasping_pose)
    
    def handle_pixel_to_point(self, req):
        """
        Docstring for handle_pixel_to_point
        

        :param req:
            Description: Request containing pixel coordinates (tuple of two floats) and camera ID (int).
            Type: custom_msgs/PixelToPointRequest

        :return:
            Description: Response containing the computed 3D point in camera frame (tuple of three floats). If the camera ID is invalid or the point cannot be computed,
                         returns a response with an impossible point with negative z-coordinate.
            Type: custom_msgs/PixelToPointResponse
        """

        if req.camera_id == EE_CAM_ID:
            point_CF_np = self.coordinate_computer_ee.from_pixel_to_3D_point_in_camera_frame(req.pixel)
        elif req.camera_id == ST_CAM_ID:
            point_CF_np = self.coordinate_computer_st.from_pixel_to_3D_point_in_camera_frame(req.pixel)
        else:
            rospy.logerr(f"[coordinate_computation_server] Invalid camera ID: {req.camera_id}. Returning impossible point.")
            return PixelToPointResponse(point_CF=IMPOSSIBLE_POINT)
        
        if point_CF_np is not None:
            point_CF_tuple = self.from_np_to_tuple(point_CF_np)
        else:
            print(f"[coordinate_computation_server] Received a None point from coordinate computer. Returning impossible point.\n")
            point_CF_tuple = IMPOSSIBLE_POINT
        return PixelToPointResponse(point_CF=point_CF_tuple)
    
    def handle_point_to_pixel(self, req):
        """
        Docstring for handle_point_to_pixel

        :param req:
            Description: Request containing a 3D point (tuple of three floats) in camera frame and camera ID (int).
            Type: custom_msgs/PointToPixelRequest

        :return:
            Description: Response containing the computed pixel coordinates (tuple of two floats). If the camera ID is invalid or the pixel cannot be computed,
                         returns a response with an impossible pixel with coordinate values exceeding the image size.
            Type: custom_msgs/PointToPixelResponse
        
        """
        point_CF_np = self.from_tuple_to_np(req.point_CF)

        if req.camera_id == EE_CAM_ID:
            pixel = self.coordinate_computer_ee.from_3D_point_in_camera_frame_to_pixel(point_CF_np)
        elif req.camera_id == ST_CAM_ID:
            pixel = self.coordinate_computer_st.from_3D_point_in_camera_frame_to_pixel(point_CF_np)
        else:
            rospy.logerr(f"[coordinate_computation_server] Invalid camera ID: {req.camera_id}. Returning impossible pixel.\n")
            return PointToPixelResponse(pixel=IMPOSSIBLE_PIXEL)
        
        if pixel is None:
            print(f"[coordinate_computation_server] Received None pixel from coordinate computer. Returning impossible pixel.\n")
            return PointToPixelResponse(pixel=IMPOSSIBLE_PIXEL)
        else:
            return PointToPixelResponse(pixel=pixel)

    def handle_camera_frame_to_robot_frame(self, req):
        """
        Docstring for handle_camera_frame_to_robot_frame
        
        :param req:
            Description: Request containing a 3D point in camera frame (tuple of three floats) and camera ID (int).
            Type: custom_msgs/CameraFrameToRobotFrameRequest

        :return:
            Description: Response containing the computed 3D point in robot frame (tuple of three floats). If the camera ID is invalid or the point cannot be computed,
                         returns a response with an impossible point with negative z-coordinate.
            Type: custom_msgs/CameraFrameToRobotFrameResponse
        """

        point_CF_np = self.from_tuple_to_np(req.point_CF)
        if req.camera_id == EE_CAM_ID:
            point_RF_np = self.coordinate_computer_ee.from_camera_frame_to_robot_frame(point_CF_np)
        elif req.camera_id == ST_CAM_ID:
            point_RF_np = self.coordinate_computer_st.from_camera_frame_to_robot_frame(point_CF_np)
        else:
            rospy.logerr(f"[coordinate_computation_server] Invalid camera ID: {req.camera_id}. Returning impossible point.")
            return CameraFrameToRobotFrameResponse(point_RF=IMPOSSIBLE_POINT)
        
        if point_RF_np is not None:
            point_RF_tuple = self.from_np_to_tuple(point_RF_np)
            return CameraFrameToRobotFrameResponse(point_RF=point_RF_tuple)
        else:
            print("[coordinate_computation_server] Received None point from coordinate computation server. Returning impossible point.\n")
            return CameraFrameToRobotFrameResponse(point_RF=IMPOSSIBLE_POINT)
    
    def from_np_to_tuple(self, np_array):
        return tuple(np_array.tolist())
    
    def from_tuple_to_np(self, tuple_array):
        return np.array(tuple_array)
    
    def run(self):
        rospy.spin()

if __name__ == '__main__':
    try:
        CoordinateComputationServer().run()
    except rospy.ROSInterruptException:
        pass