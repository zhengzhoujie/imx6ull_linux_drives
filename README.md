# RK3568 Camera YOLOv8 Preview

本项目基于 RK3568 平台，实现 IMX415 摄像头的 V4L2 subdev 驱动，
以及用户态 Qt 图像预览和 YOLOv8 NPU 目标检测程序。

整体链路是：IMX415 sensor 通过 MIPI CSI-2 输出 RAW 图像数据，
4 lane 差分数据线加一组时钟线进入 RK3568 的 CSI/ISP 模块；
内核侧 sensor 驱动接入 V4L2 media framework，用户态通过 `/dev/video0`
采集 ISP 输出的 NV12 图像，转换为 RGB888 后在 Qt 界面显示，同时送入
RKNN Runtime 加载的 YOLOv8 模型进行实时检测，并把检测框、类别、置信度和关键点绘制到预览画面上。

## 目录说明

- `drivers/`：IMX415 V4L2 subdev 驱动。
- `apps/`：Qt 预览程序、V4L2 采集线程、YOLOv8/RKNN 推理线程。
- `third_party/rknn_runtime_2.3.2/`：RKNN Runtime 头文件和 aarch64 动态库。
- `deploy/`：板端部署文件，包括 `camera_qt`、`yolov8.rknn`、`labels.txt` 和 `librknnrt.so`。

## 内核驱动

内核侧 sensor 驱动作为 V4L2 subdev 通过异步注册接入 media framework，
匹配设备树后进入 `probe`。

`probe` 里主要完成资源初始化，包括获取 `xvclk`、reset/power gpio、pinctrl，
初始化默认 mbus format、media entity pad、V4L2 controls，
然后调用 `v4l2_async_register_subdev_sensor_common` 注册 subdev。

驱动提供 `s_stream` 用于开关流；开流时写入 IMX415 寄存器表，设置曝光、
增益、vblank 等控制项，最后让 sensor 进入 streaming；关流时写 standby 寄存器。

为了让上层和 ISP 协商格式，驱动实现了 `enum_mbus_code`、`enum_frame_size`、
`enum_frame_interval`、`get_fmt`、`set_fmt`、`get_selection`、`g_mbus_config`
这些接口，用来声明 sensor 支持的 RAW10 格式、分辨率、帧率、裁剪范围和 MIPI lane 配置。

如果驱动没有正确连接 ISP，导致没有生成视频节点，可能是开机时设备已经完成匹配；
这种情况下可以把驱动编译进内核，或者检查设备树、media graph 和 probe 日志。

## 用户态程序

Qt 程序默认打开 `/dev/video0`，通过 V4L2 multi-plane mmap 流程采集图像：

1. `VIDIOC_QUERYCAP` 查询设备能力。
2. `VIDIOC_S_FMT` 设置 NV12 格式和分辨率。
3. `VIDIOC_REQBUFS` 申请 4 个 mmap buffer。
4. `VIDIOC_QUERYBUF` 获取 buffer offset 和长度并 mmap 到用户空间。
5. `VIDIOC_QBUF` 入队，`VIDIOC_STREAMON` 开始采集。
6. 循环中用 `VIDIOC_DQBUF` 取出一帧，处理后再 `VIDIOC_QBUF` 放回队列。

采集出来的图像是 NV12，程序会在用户态转换为 RGB888。
在 V4L2 multi-plane 场景下，Y 和 UV 可能分在两个 plane，也可能在同一个 plane 里连续存放，
所以代码会根据 `num_planes` 分别处理。转换成 `QImage` 后，通过 Qt signal/slot 发送到主界面显示。

检测部分已经从原来的纯数学识别改为 YOLOv8：

- `GestureThread` 负责接收最新帧并在独立线程中调用检测器。
- `YoloDetector` 通过 RKNN Runtime 初始化 `.rknn` 模型。
- 输入帧会先按模型输入尺寸做 letterbox resize。
- 推理输出会解析为检测框、类别、置信度，可选关键点，并执行 NMS。
- 主界面在实时预览图像上绘制检测结果。

程序默认模型路径：

- 模型：`/userdata/models/yolov8.rknn`
- 标签：`/userdata/models/labels.txt`

也可以在启动时指定模型和标签路径：

```sh
export LD_LIBRARY_PATH=$PWD:$LD_LIBRARY_PATH
./camera_qt /userdata/models/yolov8.rknn /userdata/models/labels.txt
```

## 编译

在主目录可以分别编译驱动和 Qt 程序：

```sh
make drivers
make qt_app
```

如果只改了用户态程序，可以只执行：

```sh
make qt_app
```

Qt 工程使用 SDK 里的 `qmake`，并链接 OpenCV4 和 RKNN Runtime：

- OpenCV：通过 `pkg-config opencv4` 获取编译和链接参数。
- RKNN Runtime：使用 `third_party/rknn_runtime_2.3.2/include` 和 `aarch64/librknnrt.so`。

## 板端部署

把编译得到的 Qt 程序、RKNN Runtime 动态库、模型和标签文件放到板端，例如：

```sh
mkdir -p /userdata/models
cp camera_qt /userdata/
cp librknnrt.so /usr/lib/
cp yolov8.rknn /userdata/models/
cp labels.txt /userdata/models/
```

如果使用仓库里的 `deploy/` 目录，可以按需拷贝：

```sh
cp deploy/camera_qt /userdata/
cp deploy/librknnrt.so /usr/lib/
cp deploy/yolov8.rknn /userdata/models/
cp deploy/labels.txt /userdata/models/
```

运行：

```sh
/userdata/camera_qt
```

或显式指定模型和标签：

```sh
/userdata/camera_qt /userdata/models/yolov8.rknn /userdata/models/labels.txt
```
