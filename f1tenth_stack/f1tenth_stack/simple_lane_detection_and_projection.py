"""
Todo:
    setup tf between base_link and realsense
Steps:
    Get calibration parameters [Done]
    Get RGB image (rectified/undistorted) [Done]
    Get Aligned depth image (rectified/undistorted) [Done]
    Detect lanes [Done]
    Get realsense to base_footprint/base_link transform
    Get base_link/base_footprint to odom transform
    Get lane polynomials and coordinates
    Transform lane polynomials and coordinates to world coordinates or base_link frame
        Using Calibrated method and fixed extrinsics
        Using depth image
    Get average of lanes
    Publish path and points
"""
import math
import numpy as np
import os
import sys
import csv
import threading
import pyrealsense2 as rs2
import cv2
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration

# TF
from tf2_ros import TransformException, LookupException
from tf2_ros.transform_listener import TransformListener
from tf2_ros.buffer import Buffer
import tf_transformations
import tf2_geometry_msgs

# messages
from rcl_interfaces.msg import ParameterDescriptor
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Float32, Float64
from geometry_msgs.msg import Point, Pose, PoseStamped, PoseArray, Quaternion, PolygonStamped, Polygon, Point32, \
    PoseWithCovarianceStamped, PointStamped, TransformStamped, TwistStamped, AccelWithCovarianceStamped
from nav_msgs.msg import Odometry, Path
from ackermann_msgs.msg import AckermannDriveStamped

from sensor_msgs.msg import Image
from sensor_msgs.msg import CameraInfo
from cv_bridge import CvBridge, CvBridgeError

from f1tenth_stack.helper_classes.SimpleLaneDetector import SimpleLaneDetector
from f1tenth_stack.helper_classes.CalibratedPixelToWorld import CalibratedPixelToWorld


class SimpleLaneDetectionProjection(Node):
    """docstring for ClassName"""

    def __init__(self, ):
        """Constructor for SimpleLaneDetectionProjection"""
        super(SimpleLaneDetectionProjection, self).__init__('simple_lane_detection_projection')

        # declare parameters
        self.declare_parameter('rgb_image_topic', '/camera/color/image_raw')
        self.declare_parameter('rgb_info_topic', '/camera/color/camera_info')
        self.declare_parameter('depth_image_topic', '/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('depth_info_topic', '/camera/aligned_depth_to_color/camera_info')
        # self.declare_parameter('depth_image_topic', '/camera/depth/image_rect_raw')
        # self.declare_parameter('depth_info_topic', '/camera/depth/camera_info')
        self.declare_parameter('lane_detection_rate', 60.0)
        self.declare_parameter('display_image', True)
        self.declare_parameter('camera_frame', 'camera_link')
        self.declare_parameter('robot_frame', 'base_footprint')
        self.declare_parameter('world_frame', 'odom')
        self.declare_parameter('undistort_pixels', True)
        self.declare_parameter('project_to_ground', True)
        self.declare_parameter('path_topic', '/lane_planner/path')
        self.declare_parameter('path_marker_topic', '/lane_planner/path_marker')
        self.declare_parameter('lane_marker_topic', '/lane_planner/lanes')

        # get parameters
        self.rgb_image_topic = self.get_parameter('rgb_image_topic').value
        self.rgb_info_topic = self.get_parameter('rgb_info_topic').value
        self.depth_image_topic = self.get_parameter('depth_image_topic').value
        self.depth_info_topic = self.get_parameter('depth_info_topic').value
        self.lane_detection_rate = self.get_parameter('lane_detection_rate').value
        self.display_image = self.get_parameter('display_image').value
        self.camera_frame = self.get_parameter('camera_frame').value
        self.robot_frame = self.get_parameter('robot_frame').value
        self.world_frame = self.get_parameter('world_frame').value
        self.undistort_pixels = self.get_parameter('undistort_pixels').value
        self.project_to_ground = self.get_parameter('project_to_ground').value
        self.path_topic = self.get_parameter('path_topic').value
        self.path_marker_topic = self.get_parameter('path_marker_topic').value
        self.lane_marker_topic = self.get_parameter('lane_marker_topic').value

        # initialize variables
        self.bridge = CvBridge()
        self.rgb_intrinsics = None
        self.rgb_calibration_matrix = None
        self.rgb_distortion_coefficients = None
        self.rgb_tvec = None
        self.rgb_rotation_matrix = None
        self.depth_intrinsics = None
        self.depth_calibration_matrix = None
        self.depth_distortion_coefficients = None
        self.pix = None
        self.pix_grade = None
        self.lane_detection_period = 1 / self.lane_detection_rate
        self.rgb_image = None
        self.depth_image = None
        self.simple_lane_detector = SimpleLaneDetector()
        self.camera_to_robot_transform_exists = False
        self.world_rotation_matrix = None
        self.world_tvec = None
        self.robot_to_odom_transform_exists = False
        self.calibrated_pixel_to_world_instance = None

        # Setup transformations to transform pose from one frame to another
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Setup empty messages
        self.path_msg = Path()
        self.marker_array_msg = MarkerArray()
        self.marker_id = 0

        # Setup subscribers
        self.rgb_image_sub = self.create_subscription(Image, self.rgb_image_topic, self.rgb_image_callback, 1)
        self.rgb_image_info = self.create_subscription(CameraInfo, self.rgb_info_topic, self.rgb_info_callback, 1)

        self.depth_image_sub = self.create_subscription(Image, self.depth_image_topic, self.depth_image_callback, 1)
        self.depth_image_info = self.create_subscription(CameraInfo, self.depth_info_topic, self.depth_info_callback, 1)

        # Setup publishers
        self.path_pub = self.create_publisher(Path, self.path_topic, 1)
        self.marker_pub = self.create_publisher(MarkerArray, self.path_marker_topic, 1)
        self.lane_marker_pub = self.create_publisher(MarkerArray, self.lane_marker_topic, 1)

        # setup timers
        self.transformation_timer = self.create_timer(self.lane_detection_period, self.transformation_callback)
        self.lane_detection_timer = self.create_timer(self.lane_detection_period, self.lane_detection_callback)

        self.get_logger().info('simple_lane_detection_projection started. ')

    def rgb_image_callback(self, data):
        try:
            rgb_image = self.bridge.imgmsg_to_cv2(data, data.encoding)
            self.rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)  # technically bgr image

            if self.display_image:
                cv2.imshow("RGB image", self.rgb_image)
                cv2.waitKey(1)

        except CvBridgeError as e:
            print(e)
            return
        except ValueError as e:
            return

    def rgb_info_callback(self, cameraInfo):
        try:
            if self.rgb_intrinsics:
                return
            self.rgb_intrinsics = rs2.intrinsics()
            self.rgb_intrinsics.width = cameraInfo.width
            self.rgb_intrinsics.height = cameraInfo.height
            self.rgb_intrinsics.ppx = cameraInfo.k[2]
            self.rgb_intrinsics.ppy = cameraInfo.k[5]
            self.rgb_intrinsics.fx = cameraInfo.k[0]
            self.rgb_intrinsics.fy = cameraInfo.k[4]
            if cameraInfo.distortion_model == 'plumb_bob':
                self.rgb_intrinsics.model = rs2.distortion.brown_conrady
            elif cameraInfo.distortion_model == 'equidistant':
                self.rgb_intrinsics.model = rs2.distortion.kannala_brandt4
            self.rgb_intrinsics.coeffs = [i for i in cameraInfo.d]

            self.rgb_calibration_matrix = np.array(cameraInfo.k).reshape((3, 3))
            self.rgb_distortion_coefficients = np.array(cameraInfo.d).reshape(1, 5)
        except CvBridgeError as e:
            print(e)
            return

    def depth_image_callback(self, data):
        try:
            self.depth_image = self.bridge.imgmsg_to_cv2(data, data.encoding)
            # pick one pixel among all the pixels with the closest range:
            indices = np.array(np.where(self.depth_image == self.depth_image[self.depth_image > 0].min()))[:, 0]
            pix = (indices[1], indices[0])
            self.pix = pix
            line = '\rDepth at pixel(%3d, %3d): %7.1f(mm).' % (pix[0], pix[1], self.depth_image[pix[1], pix[0]])

            if self.depth_intrinsics:
                depth = self.depth_image[pix[1], pix[0]]
                result = rs2.rs2_deproject_pixel_to_point(self.depth_intrinsics, [pix[0], pix[1]], depth)
                line += '  Coordinate: %8.2f %8.2f %8.2f.' % (result[0], result[1], result[2])
            line += '\r'
            sys.stdout.write(line)
            sys.stdout.flush()

            if self.display_image:
                cv2.imshow("Depth image", self.depth_image)
                cv2.waitKey(1)

        except CvBridgeError as e:
            print(e)
            return
        except ValueError as e:
            return

    def depth_info_callback(self, cameraInfo):
        try:
            if self.depth_intrinsics:
                return
            self.depth_intrinsics = rs2.intrinsics()
            self.depth_intrinsics.width = cameraInfo.width
            self.depth_intrinsics.height = cameraInfo.height
            self.depth_intrinsics.ppx = cameraInfo.k[2]
            self.depth_intrinsics.ppy = cameraInfo.k[5]
            self.depth_intrinsics.fx = cameraInfo.k[0]
            self.depth_intrinsics.fy = cameraInfo.k[4]
            if cameraInfo.distortion_model == 'plumb_bob':
                self.depth_intrinsics.model = rs2.distortion.brown_conrady
            elif cameraInfo.distortion_model == 'equidistant':
                self.depth_intrinsics.model = rs2.distortion.kannala_brandt4
            self.depth_intrinsics.coeffs = [i for i in cameraInfo.d]

            self.depth_calibration_matrix = np.array(cameraInfo.k).reshape((3, 3))
            self.depth_distortion_coefficients = np.array(cameraInfo.d).reshape(1, 5)

        except CvBridgeError as e:
            print(e)
            return

    def lane_detection_callback(self):
        rgb_image = self.rgb_image.copy()
        depth_image = None
        if rgb_image is not None:
            pixel_coordinates, mask_image = self.simple_lane_detector.detect_lanes(rgb_image)
            if self.camera_to_robot_transform_exists and self.calibrated_pixel_to_world_instance is not None:
                coords, world_ground_coords = self.calibrated_pixel_to_world_instance.project_pixels_to_world2(
                    pixel_coordinates)
                # todo: separate left and right lanes
                # todo: get middle lane
                # todo: publish points in robot frame
                for coord in coords:
                    pose_msg = self.parse_path(coord)
                    self.path_msg.poses.append(pose_msg)

                    marker_msg = self.parse_marker(coord)
                    self.marker_array_msg.markers.append(marker_msg)

            # todo: publish points in world
            if self.display_image:
                cv2.imshow("Lane mask", mask_image)
                cv2.waitKey(1)

    def transformation_callback(self):
        # the transform from camera frame to the robot frame. Should be done once if static
        if not self.camera_to_robot_transform_exists:
            target_frame = self.camera_frame
            source_frame = self.robot_frame
            try:
                now = rclpy.time.Time()
                trans = self.tf_buffer.lookup_transform(
                        target_frame,
                        source_frame,
                        now,
                        timeout=Duration(seconds=1.0)
                )
                transform_translation = trans.transform.translation
                transform_orientation = trans.transform.rotation
                rotation_object = Rotation.from_quat([transform_orientation.x, transform_orientation.y,
                                                      transform_orientation.z, transform_orientation.w])

                tvec = [transform_translation.x, transform_translation.y, transform_translation.z]
                self.rgb_tvec = np.array([tvec])
                self.rgb_rotation_matrix = rotation_object.as_matrix()
                self.get_logger().info(f"{source_frame} to {target_frame} position: {self.rgb_tvec}, "
                                       f"rotation: {rotation_object.as_euler('zyx')}")
                self.calibrated_pixel_to_world_instance = CalibratedPixelToWorld(
                        rotation_matrix=self.rgb_rotation_matrix,
                        tvec=self.rgb_tvec, rvec=rotation_object.as_rotvec(),
                        calibration_matrix=self.rgb_calibration_matrix,
                        distortion_coefficients=self.rgb_distortion_coefficients,
                        undistort_pixels=self.undistort_pixels,
                        project_to_ground=self.project_to_ground)
                self.camera_to_robot_transform_exists = True

            except (TransformException, LookupException) as e:
                self.get_logger().info(f"Could not transform from {source_frame} to {target_frame}: {e}")

        # transform lane world coordinates from the robot frame to the world frame. Could also be merged with above
        source_frame = self.robot_frame
        target_frame = self.world_frame
        try:
            now = rclpy.time.Time()
            trans = self.tf_buffer.lookup_transform(
                    target_frame,
                    source_frame,
                    now,
                    timeout=Duration(seconds=2.0)
            )
            self.global_frame = target_frame
            transform_translation = trans.transform.translation
            transform_orientation = trans.transform.rotation

            rotation_object = Rotation.from_quat([transform_orientation.x, transform_orientation.y,
                                                  transform_orientation.z, transform_orientation.w])

            tvec = [transform_translation.x, transform_translation.y, transform_translation.z]
            self.world_tvec = np.array([tvec])
            self.world_rotation_matrix = rotation_object.as_matrix()

            # transform_time = self.tf_listener.getLatestCommonTime(target_frame, source_frame)
            # temp_pose = PoseStamped()
            # temp_pose.header.frame_id = source_frame
            # temp_pose.pose = pose
            # pose_in_target_frame = self.tf_listener.transformPose(target_frame, temp_pose)

            # new_pose = tf2_geometry_msgs.do_transform_pint(point, trans)
            # position = new_pose.position
            # orientation = new_pose.orientation
        except (TransformException, LookupException) as e:
            self.get_logger().info(f"Could not transform from {source_frame} to {target_frame}: {e}")
            pass

    def parse_path(self, coord):
        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()  # waypoint[1]
        self.path_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = 'odom'  # self.frame_id  # waypoint[0]
        self.path_msg.header.frame_id = 'odom'
        pose_msg.pose.position.x = float(coord[0])
        pose_msg.pose.position.y = float(coord[1])
        pose_msg.pose.position.z = float(coord[2])
        pose_msg.pose.orientation.w = 1.0

        # self.path_msg.poses.append(pose_msg)
        return pose_msg

    def parse_marker(self, coord, scale=None, rgb=None):
        if rgb is None:
            rgb = [0., 1., 0.]
        if scale is None:
            scale = [0.2, 0.1, 0.05]

        marker = Marker()
        marker.header.frame_id = 'odom'  # self.frame_id  # waypoint[0]
        marker.header.stamp = self.get_clock().now().to_msg()  # waypoint[1]
        marker.ns = 'waypoint_loader'
        marker.id = self.marker_id
        self.marker_id += 1

        # set shape, Arrow: 0; Cube: 1 ; Sphere: 2 ; Cylinder: 3
        # See: http://wiki.ros.org/rviz/DisplayTypes/Marker |
        marker.type = marker.ARROW  # SPHERE, ARROW, TEXT_VIEW_FACING
        marker.action = marker.ADD

        # Set the scale of the marker
        marker.scale.x = scale[0]
        marker.scale.y = scale[1]
        marker.scale.z = scale[2]

        # Set the color
        marker.color.r = rgb[0]
        marker.color.g = rgb[1]
        marker.color.b = rgb[2]
        marker.color.a = 1.0

        # Set the pose of the marker
        marker.pose.position.x = waypoint[2]
        marker.pose.position.y = waypoint[3]
        marker.pose.position.z = waypoint[4]
        marker.pose.orientation.x = waypoint[6]
        marker.pose.orientation.y = waypoint[7]
        marker.pose.orientation.z = waypoint[8]
        marker.pose.orientation.w = waypoint[9]

        # Set text
        marker.text = f"{waypoint[10]}"

        # to automatically delete old markers
        marker.lifetime = Duration(seconds=2).to_msg()  # 0 means forever

        # self.marker_array_msg.markers.append(marker)
        return marker


def main(args=None):
    rclpy.init(args=args)
    sldp_node = SimpleLaneDetectionProjection()
    rclpy.spin(sldp_node)

    # # Destroy the node explicitly
    # # (optional - otherwise it will be done automatically
    # # when the garbage collector destroys the node object)
    sldp_node.waypoint_file.close()
    sldp_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
