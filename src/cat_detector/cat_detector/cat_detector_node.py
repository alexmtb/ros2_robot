"""ROS 2 node for OpenCV cat detection."""

import json
import time
from typing import Optional

from cat_detector.detector import CatDetector, Detection, draw_detections
import cv2
from cv_bridge import CvBridge, CvBridgeError
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, Header, String


class CatDetectorNode(Node):
    """Read camera images, detect cats, and publish the result."""

    def __init__(self) -> None:
        super().__init__('cat_detector')
        self._declare_parameters()

        self.input_mode = str(self.get_parameter('input_mode').value)
        if self.input_mode not in ('camera', 'topic'):
            raise ValueError('input_mode must be either "camera" or "topic"')

        self.detector = CatDetector(
            model_path=str(self.get_parameter('model_path').value),
            cascade_path=str(self.get_parameter('cascade_path').value),
            confidence_threshold=float(
                self.get_parameter('confidence_threshold').value
            ),
            nms_threshold=float(self.get_parameter('nms_threshold').value),
            input_size=int(self.get_parameter('input_size').value),
            cat_class_id=int(self.get_parameter('cat_class_id').value),
        )
        self.bridge = CvBridge()
        self.camera: Optional[cv2.VideoCapture] = None
        self.last_process_time = 0.0
        self.frame_id = str(self.get_parameter('frame_id').value)
        self.publish_annotated = bool(
            self.get_parameter('publish_annotated').value
        )

        self.detected_publisher = self.create_publisher(Bool, 'cat_detected', 10)
        self.confidence_publisher = self.create_publisher(
            Float32, 'cat_confidence', 10
        )
        self.detections_publisher = self.create_publisher(
            String, 'cat_detections', 10
        )
        self.image_publisher = self.create_publisher(
            Image, 'image_annotated', qos_profile_sensor_data
        )

        processing_fps = float(self.get_parameter('processing_fps').value)
        if processing_fps <= 0.0:
            raise ValueError('processing_fps must be greater than zero')
        self.process_period = 1.0 / processing_fps

        if self.input_mode == 'camera':
            self._start_camera()
            self.timer = self.create_timer(self.process_period, self._camera_callback)
        else:
            image_topic = str(self.get_parameter('image_topic').value)
            self.subscription = self.create_subscription(
                Image,
                image_topic,
                self._image_callback,
                qos_profile_sensor_data,
            )
            self.get_logger().info(f'Listening for images on {image_topic}')

        self.get_logger().info(f'Detector backend: {self.detector.backend_name}')

    def _declare_parameters(self) -> None:
        self.declare_parameter('input_mode', 'camera')
        self.declare_parameter('camera_device', 0)
        self.declare_parameter('camera_width', 640)
        self.declare_parameter('camera_height', 480)
        self.declare_parameter('camera_fps', 30.0)
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('frame_id', 'camera_optical_frame')
        self.declare_parameter('processing_fps', 5.0)
        self.declare_parameter('model_path', '')
        self.declare_parameter('cascade_path', '')
        self.declare_parameter('input_size', 640)
        self.declare_parameter('cat_class_id', 15)
        self.declare_parameter('confidence_threshold', 0.45)
        self.declare_parameter('nms_threshold', 0.45)
        self.declare_parameter('publish_annotated', True)

    def _start_camera(self) -> None:
        device = int(self.get_parameter('camera_device').value)
        self.camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            int(self.get_parameter('camera_width').value),
        )
        self.camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            int(self.get_parameter('camera_height').value),
        )
        self.camera.set(
            cv2.CAP_PROP_FPS, float(self.get_parameter('camera_fps').value)
        )
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            raise RuntimeError(f'Could not open V4L2 camera /dev/video{device}')
        self.get_logger().info(f'Opened V4L2 camera /dev/video{device}')

    def _camera_callback(self) -> None:
        success, frame = self.camera.read()
        if not success:
            self.get_logger().warning('Could not read a camera frame')
            return
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.frame_id
        self._process_frame(frame, header)

    def _image_callback(self, message: Image) -> None:
        now = time.monotonic()
        if now - self.last_process_time < self.process_period:
            return
        self.last_process_time = now
        try:
            frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        except CvBridgeError as error:
            self.get_logger().error(f'Could not convert input image: {error}')
            return
        self._process_frame(frame, message.header)

    def _process_frame(self, frame, header: Header) -> None:
        try:
            detections = self.detector.detect(frame)
        except (cv2.error, RuntimeError) as error:
            self.get_logger().error(f'OpenCV inference failed: {error}')
            return

        best_confidence = max(
            (detection.confidence for detection in detections), default=0.0
        )
        self.detected_publisher.publish(Bool(data=bool(detections)))
        self.confidence_publisher.publish(Float32(data=best_confidence))
        self.detections_publisher.publish(
            String(data=self._detections_to_json(detections))
        )

        if self.publish_annotated:
            annotated = draw_detections(
                frame, detections, self.detector.backend_name
            )
            try:
                image_message = self.bridge.cv2_to_imgmsg(
                    annotated, encoding='bgr8'
                )
                image_message.header = header
                self.image_publisher.publish(image_message)
            except CvBridgeError as error:
                self.get_logger().error(
                    f'Could not convert annotated image: {error}'
                )

    @staticmethod
    def _detections_to_json(detections: list[Detection]) -> str:
        return json.dumps([
            {
                'x': detection.x,
                'y': detection.y,
                'width': detection.width,
                'height': detection.height,
                'confidence': round(detection.confidence, 4),
            }
            for detection in detections
        ])

    def destroy_node(self) -> bool:
        if self.camera is not None:
            self.camera.release()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = CatDetectorNode()
        rclpy.spin(node)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        if node is not None:
            node.get_logger().fatal(str(error))
        else:
            print(f'cat_detector: {error}')
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
