import message_filters as mf
import threading 
import rospy
from sensor_msgs.msg import Image as ROS_Image
from sensor_msgs.msg import CameraInfo
from cv_bridge import CvBridge
import pyrealsense2 as rs2

class CameraSubscriber:
    """
    Docstring for CameraSubscriber

    This class subscribes to RGB and depth image topics along with the camera info topic. It synchronizes the RGB and depth images and
    provides methods to retrieve the latest images and camera intrinsics. The classs can be used in multiple separate ROS nodes to easily
    access camera data.

    Credit for the original implementation: @NMKsas (https://github.com/NMKsas/gesture_pointer/blob/ros2_humble/ros2env/src/gesture_pointer/gesture_pointer/submodules/camera_subscriber.py)
    """

    def __init__(self,
                 image_topic,
                 depth_topic,
                 depth_camera_info_topic):
        
        # initialize topic subscribers 
        self._camera_info_sub = rospy.Subscriber(depth_camera_info_topic, 
                                                 CameraInfo, 
                                                 self.camera_info_cb,
                                                 queue_size=1)
        self._rgb_sub = mf.Subscriber(image_topic, ROS_Image)
        self._depth_sub = mf.Subscriber(depth_topic, ROS_Image)

        # synchronize depth and rgb streams
        self._ts = mf.ApproximateTimeSynchronizer([self._rgb_sub, 
                                                   self._depth_sub], 
                                                   queue_size=5, slop=20.0, 
                                                   allow_headerless=True)
        self._ts.registerCallback(self.images_cb)

        self._rgb_in = None 
        self._depth_in = None 
        self._camera_intrinsics = None 

        self._bridge = CvBridge() 

        self._lock_rgb = threading.Lock() 
        self._lock_depth = threading.Lock()
        self._lock_intrinsics = threading.Lock()

    def camera_info_cb(self, msg):
        """
        Docstring for camera_info_cb

        Callback for the camera info topic. The camera intrinsics are extracted and stored. Note that this callback unregisters itself after
        the first message is received. I.e., the camera intrinsics are only fetched once.

        :param msg:
            Description: CameraInfo message containing the camera intrinsics.
            Type: CameraInfo
        """
        if self._depth_in is not None:
            self._camera_intrinsics = rs2.intrinsics()
            self._camera_intrinsics.width = msg.width
            self._camera_intrinsics.height = msg.height
            self._camera_intrinsics.ppx = msg.K[2]
            self._camera_intrinsics.ppy = msg.K[5]
            self._camera_intrinsics.fx = msg.K[0]
            self._camera_intrinsics.fy = msg.K[4]
            if msg.distortion_model == 'plumb_bob':
                self._camera_intrinsics.model = rs2.distortion \
                                                   .modified_brown_conrady
            self._camera_intrinsics.coeffs = [i for i in msg.D]

            # camera information fetched, unregister the subscriber
            self._camera_info_sub.unregister()

    def images_cb(self, image_data, depth_data):
        """
        Docstring for images_cb
        
        Callback for synchronized RGB and depth images. The images are converted to OpenCV format and stored.

        :param image_data:
            Description: RGB image message.
            Type: sensor_msgs/Image

        :param depth_data:
            Description: Depth image message.
            Type: sensor_msgs/Image
        """
        with self._lock_rgb: 
            self._rgb_in = self._bridge.imgmsg_to_cv2(image_data, 
                                                      image_data.encoding)
        with self._lock_depth:
            self._depth_in = self._bridge.imgmsg_to_cv2(depth_data,
                                                        depth_data.encoding)

    def get_depth(self):
        """
        Docstring for get_depth
        
        Method to retrieve the latest depth image.

        :return:
            Description: Latest depth image in OpenCV format.
            Type: numpy.ndarray of shape (H, W), dtype=uint16
        """
        with self._lock_depth:
            return self._depth_in
    
    def get_rgb(self):
        """
        Docstring for get_rgb

        Method to retrieve the latest RGB image.

        :return:
            Description: Latest RGB image in OpenCV format.
            Type: numpy.ndarray of shape (H, W, 3), dtype=uint8
        """
        with self._lock_rgb:
            return self._rgb_in

    def get_intrinsics(self):
        """
        Docstring for get_intrinsics

        Method to retrieve the camera intrinsics.

        :return:
            Description: Camera intrinsics.
            Type: pyrealsense2.intrinsics
        """
        with self._lock_intrinsics: 
            return self._camera_intrinsics 