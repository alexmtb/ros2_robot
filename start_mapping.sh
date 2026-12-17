#!/usr/bin/env bash
set -eo pipefail

fail() {
    printf 'Ошибка: %s\n' "$*" >&2
    exit 1
}

if (( $# > 1 )); then
    fail "Использование: bash $0 [путь_к_slam_param.yaml]"
fi

ros_workspace=${ROS_WS:-$HOME/ros2_ws}
slam_params=${1:-$ros_workspace/slam_param.yaml}
esp_port=/dev/serial/by-path/platform-xhci-hcd.1-usb-0:2:1.0-port0
lidar_port=${LIDAR_PORT:-/dev/serial/by-path/platform-xhci-hcd.0-usb-0:2:1.0-port0}
camera_device=${CAMERA_DEVICE:-/dev/v4l/by-path/platform-xhci-hcd.0-usb-0:1:1.0-video-index0}

[[ -r /opt/ros/jazzy/setup.bash ]] || fail 'ROS 2 Jazzy не найден в /opt/ros/jazzy.'
[[ -r "$ros_workspace/install/setup.bash" ]] || fail "Сначала собери workspace: $ros_workspace"
[[ -f "$slam_params" && -r "$slam_params" ]] || fail "Конфигурация SLAM недоступна: $slam_params"

for device in "$esp_port" "$lidar_port" "$camera_device"; do
    [[ -c "$device" && -r "$device" && -w "$device" ]] || fail "Устройство недоступно: $device"
done

source /opt/ros/jazzy/setup.bash
source "$ros_workspace/install/setup.bash"

# Каждый запуск получает свою группу процессов, включая дочерние ROS-ноды.
set -m
pids=()
names=()

signal_groups() {
    local signal=$1 pid
    for pid in "${pids[@]}"; do
        kill -s "$signal" -- "-$pid" 2>/dev/null || true
    done
}

cleanup() {
    if (( ${#pids[@]} == 0 )); then
        return
    fi
    trap '' INT TERM
    signal_groups INT
    sleep 2
    signal_groups TERM
    sleep 1
    signal_groups KILL
    wait 2>/dev/null || true
}

start() {
    local name=$1
    shift
    printf '\nЗапуск: %s\n' "$name"
    "$@" &
    pids+=("$!")
    names+=("$name")
}

check_processes() {
    local i
    for i in "${!pids[@]}"; do
        kill -0 "${pids[i]}" 2>/dev/null || fail "Завершился процесс ${names[i]}. Проверь его лог выше."
    done
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start 'драйвер ESP32' ros2 run robot_driver robot_driver_node --ros-args -p use_sim_time:=false
start 'RPLIDAR C1' ros2 launch sllidar_ros2 sllidar_c1_launch.py \
    "serial_port:=$lidar_port" serial_baudrate:=460800 frame_id:=laser
start 'USB-камера' ros2 run usb_cam_publisher camera_node --ros-args \
    -p "device:=$camera_device" -p width:=640 -p height:=480 -p fps:=30 \
    -p scale:=1.0 -p mono:=false -p fourcc:=YUYV \
    -p publish_raw:=false -p publish_compressed:=true \
    -p raw_every_n:=3 -p jpeg_quality:=80 -p target_fps:=30.0
# start 'статический TF base_link → laser' ros2 run tf2_ros static_transform_publisher \
#    --z 0.1 --frame-id base_link --child-frame-id laser
start 'статический TF base_link → laser' ros2 run tf2_ros static_transform_publisher \
    --x 0 --y 0 --z 0.1 --yaw 3.14159265\
    --frame-id base_link --child-frame-id laser 


printf '\nОжидание сообщений /odom и /scan…\n'
if ! timeout 20s ros2 topic echo /odom nav_msgs/msg/Odometry \
    --once --qos-reliability best_effort --field header; then
    check_processes
    fail 'Нет сообщений /odom. Проверь лог драйвера и применение robot_driver_ping.patch.'
fi
if ! timeout 15s ros2 topic echo /scan sensor_msgs/msg/LaserScan \
    --once --qos-reliability best_effort --field header; then
    check_processes
    fail 'Нет сообщений /scan. Проверь лог RPLIDAR.'
fi

tf_output=$(timeout 5s ros2 run tf2_ros tf2_echo odom laser 2>&1) || true
if [[ "$tf_output" != *'Translation:'* ]]; then
    printf '%s\n' "$tf_output" >&2
    fail 'TF odom → base_link → laser недоступен.'
fi
check_processes

start 'SLAM Toolbox' ros2 launch slam_toolbox online_sync_launch.py \
    "slam_params_file:=$slam_params" use_sim_time:=false

printf '\nОжидание первой карты…\n'
if ! timeout 25s ros2 topic echo /map nav_msgs/msg/OccupancyGrid \
    --once --qos-reliability reliable --qos-durability transient_local --field info; then
    check_processes
    fail 'Карта не пришла. Проверь лог SLAM и scan_topic: /scan в YAML.'
fi

printf '\nКарта получена. В RViz: Fixed Frame = map, дисплей Map → /map. Остановка: Ctrl+C.\n'
check_processes
finished_pid=
wait -n -p finished_pid "${pids[@]}" || true
for i in "${!pids[@]}"; do
    if [[ "${pids[i]}" == "$finished_pid" ]]; then
        fail "Завершился процесс ${names[i]}. Проверь его лог выше."
    fi
done
fail 'Один из процессов завершился. Проверь логи выше.'
