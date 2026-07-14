# cat_detector

ROS 2-нода для Raspberry Pi 5, которая получает изображение камеры и ищет
кошку средствами OpenCV.

Есть два режима детекции:

- без модели — каскад OpenCV, работает сразу и ищет морду кошки анфас;
- с ONNX YOLO — ищет кошку целиком через `cv2.dnn`, работает точнее и не
  требует PyTorch на Raspberry Pi.

## Установка и сборка

```bash
sudo apt update
sudo apt install python3-opencv opencv-data ros-jazzy-cv-bridge
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select cat_detector
source install/setup.bash
```

## Запуск с USB/V4L2-камерой

По умолчанию используется `/dev/video0` и каскад OpenCV:

```bash
ros2 launch cat_detector cat_detector.launch.py
```

Другой номер камеры можно задать без изменения YAML:

```bash
ros2 run cat_detector cat_detector_node --ros-args \
  -p camera_device:=1 -p processing_fps:=5.0
```

Проверка результата:

```bash
ros2 topic echo /cat_detected
ros2 topic echo /cat_confidence
ros2 topic echo /cat_detections
ros2 run rqt_image_view rqt_image_view /image_annotated
```

`cat_detections` содержит JSON-массив прямоугольников в пикселях. У каскада
OpenCV значение `confidence` равно `1.0`: Haar-классификатор не выдаёт
калиброванную вероятность.

## Запуск от ROS-топика камеры

Через launch-файл:

```bash
ros2 launch cat_detector cat_detector.launch.py \
  input_mode:=topic image_topic:=/camera/image_raw
```

Или запустить напрямую:

```bash
ros2 run cat_detector cat_detector_node --ros-args \
  -p input_mode:=topic -p image_topic:=/camera/image_raw
```

Это рекомендуемый вариант для CSI-камеры Raspberry Pi: изображение может
публиковать пакет камеры, а нода детекции будет только обрабатывать топик.

## Более точная детекция через YOLO ONNX

На обычном ПК экспортировать компактную COCO-модель Ultralytics в ONNX:

```bash
python3 -m pip install ultralytics
yolo export model=yolov8n.pt format=onnx imgsz=640 simplify=True
```

Скопировать `yolov8n.onnx` на Raspberry Pi и указать абсолютный путь:

```bash
ros2 launch cat_detector cat_detector.launch.py \
  model_path:=/home/pi/models/yolov8n.onnx
```

Для COCO класс `cat` имеет индекс `15`, он уже задан параметром
`cat_class_id`. Нода понимает обычный экспорт YOLOv8/YOLO11, а также
стандартный выход YOLOv5. Launch-аргументы `input_mode`, `camera_device`,
`image_topic` и `model_path` имеют приоритет над одноимёнными значениями YAML;
остальные параметры удобно менять в `config/cat_detector.yaml`.

Для большей скорости можно экспортировать модель с `imgsz=320`, затем задать
`input_size: 320`. На Raspberry Pi обычно разумно начать с 5 кадров/с и
увеличивать `processing_fps`, наблюдая за температурой и загрузкой CPU.
