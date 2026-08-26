from .camera_subscriber import CameraSubscriber
import rospy
import tf2_ros
import pyrealsense2 as rs2
import numpy as np
from geometry_msgs.msg import PointStamped
import tf2_geometry_msgs
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation
from math import pi, atan

MEDIAN_OF_SQUARE = 0 # Median of square method
BASIC = 1 # Basic method
HYBRID = 2 # Hybrid method
MINIMUM_OF_SQUARE = 3 # Min method

IDENT = "    "

class CoordinateComputer:
    """
    Docstring for CoordinateComputer
    
    This class provides methods to compute various coordinate transformations and grasping poses using camera data and robot frames. Note, that in this class,
    3D points are represented as numpy arrays of three floats, while pixels are represented as tuples of two floats.
    """
    def __init__(self,
                 robot_tf_frame,
                 camera_tf_frame,
                 image_topic,
                 depth_topic,
                 depth_camera_info_topic):
        
        self.camera_subscriber = CameraSubscriber(image_topic,
                                                     depth_topic,
                                                     depth_camera_info_topic)
        
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.robot_tf_frame = robot_tf_frame
        self.camera_tf_frame = camera_tf_frame

        # If facing problems or uncertainties regarding the types of input/output variables, set this to True
        self.test_types = False

    def test_type(self, x, name=None, calling_fun=None):
        if self.test_types:
            if calling_fun is not None:
                print(f"{calling_fun}")
            if isinstance(x, list):
                for i, xi in enumerate(x):
                    print(IDENT, end="")
                    if name is not None:
                        print(f"{name[i]}: ", end="")
                    print(type(xi).__name__)
            elif name is not None:
                print(f"{IDENT}{name}: {type(x).__name__}")
            else:
                print(f"{IDENT}{type(x).__name__}")
    

    def get_yaw(self, p1, p2):
        """
        Docstring for get_yaw

        :param p1:
            Description: 3D point in robot frame.
            Type: numpy.ndarray of shape (3,), dtype=float
            
        :param p2:
            Description: 3D point in robot frame.
            Type: numpy.ndarray of shape (3,), dtype=float

        :return yaw:
            Description: yaw angle in radians.
            Type: float
        """

        x1 = p1[0]
        y1 = p1[1]
        x2 = p2[0]
        y2 = p2[1]

        if x1 > x2:
            yaw = atan((y2 - y1)/(x2 - x1))
        elif x1 < x2:
            if y1 >= y2:
                yaw = atan((y2 - y1)/(x2 - x1)) + pi
            else: # if  y1 < y2
                yaw = atan((y2 - y1)/(x2 - x1)) - pi
        else:
            if y1 > y2:
                yaw = pi/2
            elif y1 < y2:
                yaw = -pi/2
            else:
                print("Yaw cannot be computed unambiguously for two identical 2D points. Returning yaw = 0.")
                yaw = 0
        
        self.test_type(x=[p1, p2, yaw], name=["p1", "p2", "yaw"], calling_fun="get_yaw")
        return yaw


    def get_grasping_pose(self, kp1_2D, kp2_2D, stamp=None):
        """
        Docstring for get_grasping_pose
        
        :param kp1_2D:
            Description: The first keypoint surrounding the desired grasping point.
            Type: custom_msgs/Keypoint
        :param kp2_2D:
            Description: The second keypoint surrounding the desired grasping point.
            Type: custom_msgs/Keypoint

        :param stamp:
            Description: ROS time stamp for the point cloud to be used.
            Type: rospy.Time

        :return grasp_pose:
            Description: Grasping pose.
            Type: geometry_msgs/Pose
        """
        if stamp is None:
            stamp = rospy.Time(0)

        # Pixel values
        pxl_1 = (kp1_2D.x, kp1_2D.y)
        pxl_2 = (kp2_2D.x, kp2_2D.y)
        # 3D points as numpy arrays in the robot frame
        p3D_1 = self.from_pixel_to_3D_point_in_robot_frame(pxl_1, stamp)
        p3D_2 = self.from_pixel_to_3D_point_in_robot_frame(pxl_2, stamp)
        if p3D_1 is None or p3D_2 is None:
            print(f"[coordinate_computer] Keypoints could not be converted to 3D points appropriately. Returning empty grasping pose.")
            return Pose()

        grasp_pose = Pose()
        # Location
        grasp_pose.position.x = (p3D_1[0] + p3D_2[0]) / 2
        grasp_pose.position.y = (p3D_1[1] + p3D_2[1]) / 2
        grasp_pose.position.z = (p3D_1[2] + p3D_2[2]) / 2

        # Orientation
        roll = pi # the gripper should be pointing downwards in the frame of the robot
        pitch = 0 # no rotation around y axis; let the gripper be vertically straight during the pick-up
        yaw = self.get_yaw(p3D_1, p3D_2) # the needed rotation around z axis is computed using the two surrounding points

        # From euler angles to quaternions
        rot = Rotation.from_euler('xyz', [roll, pitch, yaw], degrees=False)
        quat_rotcmd = rot.as_quat()
        grasp_pose.orientation.x = quat_rotcmd[0]
        grasp_pose.orientation.y = quat_rotcmd[1]
        grasp_pose.orientation.z = quat_rotcmd[2]
        grasp_pose.orientation.w = quat_rotcmd[3]

        self.test_type(x=[kp1_2D, kp2_2D, stamp, grasp_pose], name=["kp1_2D", "kp2_2D", "stamp", "grasp_pose"], calling_fun="get_grasping_pose")
        return grasp_pose

    
    def from_camera_frame_to_robot_frame(self, point_3D_camera_frame, stamp=None):
        """
        Docstring for from_camera_frame_to_robot_frame

        :param point_3D_camera_frame:
            Description: 3D point in camera frame.
            Type: numpy.ndarray of shape (3,), dtype=float

        :param stamp:
            Description: ROS time stamp for the point cloud to be used.
            Type: rospy.Time

        :return point_3D_robot_frame:
            Description: The corresponding 3D point in robot frame.
            Type: numpy.ndarray of shape (3,), dtype=float
        """
        if point_3D_camera_frame is None:
            return None
        if stamp is None:
            stamp = rospy.Time(0)
        point_3D_camera_frame_stamped = PointStamped()
        point_3D_camera_frame_stamped.point.x = point_3D_camera_frame[0]
        point_3D_camera_frame_stamped.point.y = point_3D_camera_frame[1]
        point_3D_camera_frame_stamped.point.z = point_3D_camera_frame[2]
        point_3D_camera_frame_stamped.header.frame_id = self.camera_tf_frame
        point_3D_camera_frame_stamped.header.stamp = stamp

        transform = self.tf_buffer.lookup_transform(self.robot_tf_frame, self.camera_tf_frame, stamp, rospy.Duration(1.0))
        point_3D_robot_frame_stamped = tf2_geometry_msgs.do_transform_point(point_3D_camera_frame_stamped, transform)

        point_3D_robot_frame = np.array([point_3D_robot_frame_stamped.point.x,
                                        point_3D_robot_frame_stamped.point.y,
                                        point_3D_robot_frame_stamped.point.z])
        
        self.test_type(x=[point_3D_camera_frame, stamp, point_3D_robot_frame], name=["point_3D_camera_frame", "stamp", "point_3D_robot_frame"],
                       calling_fun="from_camera_frame_to_robot_frame")
        return point_3D_robot_frame
    
    def from_robot_frame_to_camera_frame(self, point_3D_robot_frame, stamp=None):
        """
        Docstring for from_robot_frame_to_camera_frame

        :param point_3D_robot_frame:
            Description: 3D point in robot frame.
            Type: numpy.ndarray of shape (3,), dtype=float

        :param stamp:
            Description: ROS time stamp for the point cloud to be used.
            Type: rospy.Time

        :return point_3D_camera_frame:
            Description: The corresponding 3D point in camera frame.
            Type: numpy.ndarray of shape (3,), dtype=float
        """
        if stamp is None:
            stamp = rospy.Time(0)
        point_3D_robot_frame_stamped = PointStamped()
        point_3D_robot_frame_stamped.point.x = point_3D_robot_frame[0]
        point_3D_robot_frame_stamped.point.y = point_3D_robot_frame[1]
        point_3D_robot_frame_stamped.point.z = point_3D_robot_frame[2]
        point_3D_robot_frame_stamped.header.frame_id = self.robot_tf_frame
        point_3D_robot_frame_stamped.header.stamp = stamp

        transform = self.tf_buffer.lookup_transform(self.camera_tf_frame, self.robot_tf_frame, stamp, rospy.Duration(1.0))
        point_3D_camera_frame_stamped = tf2_geometry_msgs.do_transform_point(point_3D_robot_frame_stamped, transform)

        point_3D_camera_frame = np.array([point_3D_camera_frame_stamped.point.x,
                                        point_3D_camera_frame_stamped.point.y,
                                        point_3D_camera_frame_stamped.point.z])
        
        self.test_type(x=[point_3D_robot_frame, stamp, point_3D_camera_frame], name=["point_3D_robot_frame", "stamp", "point_3D_camera_frame"],
                       calling_fun="from_robot_frame_to_camera_frame")
        return point_3D_camera_frame
    
    def from_pixel_to_3D_point_in_robot_frame(self, pixel, stamp=None):
        """
        Docstring for from_pixel_to_3D_point_in_robot_frame
        
        :param pixel:
            Description: 2D pixel in image.
            Type: tuple of float, length 2

        :param stamp:
            Description: ROS time stamp for the point cloud to be used.
            Type: rospy.Time

        :return point_3D_robot_frame:
            Description: The corresponding 3D point in robot frame.
            Type: numpy.ndarray of shape (3,), dtype=float
        """
        if stamp is None:
            stamp = rospy.Time(0)
        point_3D_camera_frame = self.from_pixel_to_3D_point_in_camera_frame(pixel)
        if point_3D_camera_frame is None:
            return None
        point_3D_robot_frame = self.from_camera_frame_to_robot_frame(point_3D_camera_frame, stamp)
        self.test_type(x=[pixel, stamp, point_3D_robot_frame], name=["pixel", "stamp", "point_3D_robot_frame"], calling_fun="from_pixel_to_3D_point_in_robot_frame")
        return point_3D_robot_frame


    def from_pixel_to_3D_point_in_camera_frame(self, pixel):
        """
        Docstring for from_pixel_to_3D_point_in_camera_frame
        
        :param pixel:
            Description: 2D pixel in image.
            Type: tuple of float, length 2

        :return point_3D_robot_frame:
            Description: The corresponding 3D point in camera frame.
            Type: numpy.ndarray of shape (3,), dtype=float
        """

        u, v = pixel

        depth_frame = self.camera_subscriber.get_depth()
        if depth_frame is None:
            rospy.logwarn("[coordinate_computer] Could not obtain the depth frame from the camera subscriber. Make sure "
                          "that the cameras were launched properly and are running. Returning None.\n")
            return None


        method = MINIMUM_OF_SQUARE

        if method == MEDIAN_OF_SQUARE:
            # Computing robust depth value as a median of depth values inside 2l+1 x 2l+1 square
            # around the center point of the bounding box
            l = 10
            min_v = int(max(0,v-l))
            max_v = int(min(v+l+1, depth_frame.shape[0]))
            min_u = int(max(0,u-l))
            max_u = int(min(u+l+1, depth_frame.shape[1]))
            # find the depth value of the pixel
            area_of_interest = depth_frame[min_v:max_v, min_u:max_u]
            valid_depth_values = area_of_interest[area_of_interest != 0]
            d = np.median(valid_depth_values)

        elif method == BASIC:
            d = depth_frame[v, u]

        elif method == HYBRID:     
            valid_depth_found = False
            for l in range(25):
                min_v = int(max(0,v-l))
                max_v = int(min(v+l+1, depth_frame.shape[0]))
                min_u = int(max(0,u-l))
                max_u = int(min(u+l+1, depth_frame.shape[1]))
                # find the depth value of the pixel
                area_of_interest = depth_frame[min_v:max_v, min_u:max_u]
                valid_depth_values = area_of_interest[area_of_interest != 0]
                if valid_depth_values.size > 0:
                    d = np.median(valid_depth_values)
                    valid_depth_found = True
                    break 
                else:
                    continue
                               
            if not valid_depth_found:
                rospy.logwarn("[coordinate_computer] Could not find a valid depth value from the depth frame! Returning None.\n")
                return None

        elif method == MINIMUM_OF_SQUARE:
            l = 10
            min_v = int(max(0,v-l))
            max_v = int(min(v+l+1, depth_frame.shape[0]))
            min_u = int(max(0,u-l))
            max_u = int(min(u+l+1, depth_frame.shape[1]))
            # find the depth value of the pixel
            area_of_interest = depth_frame[min_v:max_v, min_u:max_u]
            valid_depth_values = area_of_interest[area_of_interest != 0]
            if valid_depth_values.size > 0:
                d = np.min(valid_depth_values)    
            else:
                rospy.logwarn("[coordinate_computer] Could not find a valid depth value from the depth frame! Returning None.\n")
                return None


        evaluated_depth = d/1000
        intrinsics = self.camera_subscriber.get_intrinsics()
        if intrinsics is None:
            rospy.logerr("[coordinate_computer] Could not obtain the camera intrinsics! Returning None.")
            return None
        point_3D_camera_frame = np.array(rs2.rs2_deproject_pixel_to_point(intrinsics, [u, v], evaluated_depth))

        valid_point = True
        for coordinate in point_3D_camera_frame:
            if np.isnan(coordinate):
                valid_point = False
                break
        if not valid_point:
            return None
        
        self.test_type(x=[pixel, point_3D_camera_frame], name=["pixel", "point_3D_camera_frame"], calling_fun="from_pixel_to_3D_point_in_camera_frame")
        return point_3D_camera_frame
    
    def from_3D_point_in_camera_frame_to_pixel(self, point_CF):
        """
        Docstring for from_3D_point_in_camera_frame_to_pixel

        :param point_CF:
            Description: 3D point in camera frame.
            Type: numpy.ndarray of shape (3,), dtype=float

        :return pixel:
            Description: 2D pixel in image.
            Type: tuple of float, length 2
        """
        if point_CF is None:
            return None
        intrinsics = self.camera_subscriber.get_intrinsics()
        if intrinsics is None:
            rospy.logerr("[coordinate_computer] Could not obtain the camera intrinsics! Returning None.")
            return None
        u, v = rs2.rs2_project_point_to_pixel(intrinsics, point_CF)
        pixel = (u, v)

        self.test_type(x=[point_CF, pixel], name=["point_CF", "pixel"], calling_fun="from_3D_point_in_camera_frame_to_pixel")
        return pixel