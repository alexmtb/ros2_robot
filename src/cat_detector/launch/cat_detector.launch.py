"""Launch the OpenCV cat detector node."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """Build the launch description."""
    default_config = str(
        Path(get_package_share_directory('cat_detector'))
        / 'config'
        / 'cat_detector.yaml'
    )
    config_argument = DeclareLaunchArgument(
        'config',
        default_value=default_config,
        description='Path to the detector parameter YAML file',
    )
    input_mode_argument = DeclareLaunchArgument(
        'input_mode', default_value='camera', description='camera or topic'
    )
    camera_device_argument = DeclareLaunchArgument(
        'camera_device', default_value='0', description='V4L2 camera number'
    )
    image_topic_argument = DeclareLaunchArgument(
        'image_topic',
        default_value='/camera/image_raw',
        description='Input sensor_msgs/Image topic',
    )
    model_path_argument = DeclareLaunchArgument(
        'model_path',
        default_value='',
        description='Absolute YOLO ONNX path; empty selects Haar cascade',
    )
    detector_node = Node(
        package='cat_detector',
        executable='cat_detector_node',
        name='cat_detector',
        output='screen',
        parameters=[
            LaunchConfiguration('config'),
            {
                'input_mode': LaunchConfiguration('input_mode'),
                'camera_device': ParameterValue(
                    LaunchConfiguration('camera_device'), value_type=int
                ),
                'image_topic': LaunchConfiguration('image_topic'),
                'model_path': LaunchConfiguration('model_path'),
            },
        ],
    )
    return LaunchDescription([
        config_argument,
        input_mode_argument,
        camera_device_argument,
        image_topic_argument,
        model_path_argument,
        detector_node,
    ])
