#include "yolodetector.h"

#include <QDebug>
#include <QFile>
#include <QTextStream>

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

static int clampInt(int value, int low, int high)
{
    if (value < low)
        return low;
    if (value > high)
        return high;
    return value;
}

static float boxIou(const QRect &a, const QRect &b)
{
    const QRect inter = a.intersected(b);
    const float interArea = static_cast<float>(inter.width() * inter.height());
    if (interArea <= 0.0f)
        return 0.0f;

    const float unionArea = static_cast<float>(a.width() * a.height() +
                                               b.width() * b.height()) -
                            interArea;
    if (unionArea <= 0.0f)
        return 0.0f;

    return interArea / unionArea;
}


static QPointF mapPointToImage(float x,
                               float y,
                               int inputWidth,
                               int inputHeight,
                               int imageWidth,
                               int imageHeight,
                               const YoloDetector::LetterBoxInfo &letterBox)
{
    if (std::max(std::fabs(x), std::fabs(y)) <= 2.0f) {
        x *= inputWidth;
        y *= inputHeight;
    }

    const float mappedX = (x - letterBox.padX) / letterBox.scale;
    const float mappedY = (y - letterBox.padY) / letterBox.scale;

    return QPointF(clampInt(static_cast<int>(std::round(mappedX)), 0, imageWidth - 1),
                   clampInt(static_cast<int>(std::round(mappedY)), 0, imageHeight - 1));
}

static cv::Mat letterboxImage(const cv::Mat &src,
                              int dstWidth,
                              int dstHeight,
                              YoloDetector::LetterBoxInfo *info)
{
    const float scale = std::min(dstWidth / static_cast<float>(src.cols),
                                 dstHeight / static_cast<float>(src.rows));
    const int resizeWidth = static_cast<int>(std::round(src.cols * scale));
    const int resizeHeight = static_cast<int>(std::round(src.rows * scale));
    const int padX = (dstWidth - resizeWidth) / 2;
    const int padY = (dstHeight - resizeHeight) / 2;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(resizeWidth, resizeHeight), 0, 0, cv::INTER_LINEAR);

    cv::Mat dst(dstHeight, dstWidth, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(dst(cv::Rect(padX, padY, resizeWidth, resizeHeight)));

    info->scale = scale;
    info->padX = padX;
    info->padY = padY;

    return dst;
}

YoloDetector::YoloDetector()
    : context(0),
      ready(false),
      inputWidth(0),
      inputHeight(0),
      inputChannels(3),
      confThreshold(0.35f),
      nmsThreshold(0.45f)
{
    std::memset(&ioNum, 0, sizeof(ioNum));
}

YoloDetector::~YoloDetector()
{
    release();
}

bool YoloDetector::init(const QString &modelPath,
                        const QString &labelPath,
                        float conf,
                        float nms)
{
    release();

    QFile modelFile(modelPath);
    if (!modelFile.open(QIODevice::ReadOnly)) {
        qWarning() << "打开 RKNN 模型失败:" << modelPath;
        return false;
    }

    QByteArray modelData = modelFile.readAll();
    if (modelData.isEmpty()) {
        qWarning() << "RKNN 模型文件为空:" << modelPath;
        return false;
    }

    int ret = rknn_init(&context,
                        modelData.data(),
                        static_cast<uint32_t>(modelData.size()),
                        0,
                        NULL);
    if (ret != RKNN_SUCC) {
        qWarning() << "rknn_init 失败:" << ret;
        context = 0;
        return false;
    }

    confThreshold = conf;
    nmsThreshold = nms;

    labels.clear();
    QFile labelFile(labelPath);
    if (labelFile.open(QIODevice::ReadOnly | QIODevice::Text)) {
        QTextStream stream(&labelFile);
        while (!stream.atEnd()) {
            const QString line = stream.readLine().trimmed();
            if (!line.isEmpty())
                labels << line;
        }
    } else {
        qWarning() << "打开 labels 失败，使用 class_x 命名:" << labelPath;
    }

    if (!queryModelInfo()) {
        release();
        return false;
    }

    ready = true;
    qDebug() << "RKNN YOLOv8 初始化完成, 输入:"
             << inputWidth << "x" << inputHeight
             << "channels:" << inputChannels
             << "outputs:" << ioNum.n_output;
    return true;
}

void YoloDetector::release()
{
    if (context != 0) {
        rknn_destroy(context);
        context = 0;
    }

    ready = false;
    inputAttrs.clear();
    outputAttrs.clear();
    inputWidth = 0;
    inputHeight = 0;
    inputChannels = 3;
    std::memset(&ioNum, 0, sizeof(ioNum));
}

bool YoloDetector::isReady() const
{
    return ready;
}

bool YoloDetector::queryModelInfo()
{
    int ret = rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &ioNum, sizeof(ioNum));
    if (ret != RKNN_SUCC) {
        qWarning() << "RKNN_QUERY_IN_OUT_NUM 失败:" << ret;
        return false;
    }

    inputAttrs.resize(ioNum.n_input);
    for (uint32_t i = 0; i < ioNum.n_input; ++i) {
        std::memset(&inputAttrs[i], 0, sizeof(rknn_tensor_attr));
        inputAttrs[i].index = i;
        ret = rknn_query(context, RKNN_QUERY_INPUT_ATTR, &inputAttrs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            qWarning() << "RKNN_QUERY_INPUT_ATTR 失败:" << ret << "index:" << i;
            return false;
        }
    }

    outputAttrs.resize(ioNum.n_output);
    for (uint32_t i = 0; i < ioNum.n_output; ++i) {
        std::memset(&outputAttrs[i], 0, sizeof(rknn_tensor_attr));
        outputAttrs[i].index = i;
        ret = rknn_query(context, RKNN_QUERY_OUTPUT_ATTR, &outputAttrs[i], sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            qWarning() << "RKNN_QUERY_OUTPUT_ATTR 失败:" << ret << "index:" << i;
            return false;
        }
    }

    if (inputAttrs.empty()) {
        qWarning() << "模型没有输入";
        return false;
    }

    const rknn_tensor_attr &input = inputAttrs[0];
    if (input.fmt == RKNN_TENSOR_NCHW) {
        inputChannels = static_cast<int>(input.dims[1]);
        inputWidth = static_cast<int>(input.dims[2]);
        inputHeight = static_cast<int>(input.dims[3]);
    } else {
        inputWidth = static_cast<int>(input.dims[1]);
        inputHeight = static_cast<int>(input.dims[2]);
        inputChannels = static_cast<int>(input.dims[3]);
    }

    if (inputWidth <= 0 || inputHeight <= 0 || inputChannels != 3) {
        qWarning() << "不支持的模型输入:"
                   << inputWidth << inputHeight << inputChannels;
        return false;
    }

    return true;
}

QVector<DetectionResult> YoloDetector::detect(const QImage &image)
{
    QVector<DetectionResult> empty;
    if (!ready || image.isNull())
        return empty;

    QImage rgbImage = image.convertToFormat(QImage::Format_RGB888);
    cv::Mat src(rgbImage.height(),
                rgbImage.width(),
                CV_8UC3,
                const_cast<uchar *>(rgbImage.bits()),
                rgbImage.bytesPerLine());

    LetterBoxInfo letterBox;
    cv::Mat inputImage = letterboxImage(src, inputWidth, inputHeight, &letterBox);
    if (!inputImage.isContinuous())
        inputImage = inputImage.clone();

    rknn_input input;
    std::memset(&input, 0, sizeof(input));
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.size = static_cast<uint32_t>(inputWidth * inputHeight * inputChannels);
    input.fmt = RKNN_TENSOR_NHWC;
    input.pass_through = 0;
    input.buf = inputImage.data;

    int ret = rknn_inputs_set(context, 1, &input);
    if (ret != RKNN_SUCC) {
        qWarning() << "rknn_inputs_set 失败:" << ret;
        return empty;
    }

    ret = rknn_run(context, NULL);
    if (ret != RKNN_SUCC) {
        qWarning() << "rknn_run 失败:" << ret;
        return empty;
    }

    std::vector<rknn_output> outputs(ioNum.n_output);
    for (size_t i = 0; i < outputs.size(); ++i) {
        std::memset(&outputs[i], 0, sizeof(rknn_output));
        outputs[i].index = static_cast<uint32_t>(i);
        outputs[i].want_float = 1;
        outputs[i].is_prealloc = 0;
    }

    ret = rknn_outputs_get(context, ioNum.n_output, outputs.data(), NULL);
    if (ret != RKNN_SUCC) {
        qWarning() << "rknn_outputs_get 失败:" << ret;
        return empty;
    }

    QVector<DetectionResult> detections = parseOutput(outputs,
                                                      rgbImage.width(),
                                                      rgbImage.height(),
                                                      letterBox);
    rknn_outputs_release(context, ioNum.n_output, outputs.data());

    return nms(detections);
}

QString YoloDetector::labelForClass(int classId) const
{
    if (classId >= 0 && classId < labels.size())
        return labels[classId];

    return QString("class_%1").arg(classId);
}

QVector<DetectionResult> YoloDetector::parseOutput(const std::vector<rknn_output> &outputs,
                                                   int imageWidth,
                                                   int imageHeight,
                                                   const LetterBoxInfo &letterBox) const
{
    QVector<DetectionResult> detections;

    for (size_t outIndex = 0; outIndex < outputs.size(); ++outIndex) {
        if (!outputs[outIndex].buf || outIndex >= outputAttrs.size())
            continue;

        const rknn_tensor_attr &attr = outputAttrs[outIndex];
        std::vector<int> dims;
        for (uint32_t i = 0; i < attr.n_dims; ++i) {
            if (attr.dims[i] > 1)
                dims.push_back(static_cast<int>(attr.dims[i]));
        }

        if (dims.size() != 2) {
            qWarning() << "暂不支持此 YOLOv8 输出维度, output"
                       << static_cast<int>(outIndex)
                       << "n_dims:" << attr.n_dims
                       << "dims:" << attr.dims[0] << attr.dims[1] << attr.dims[2] << attr.dims[3];
            continue;
        }

        const int d0 = dims[0];
        const int d1 = dims[1];
        const bool channelFirst = d0 < d1;
        const int channels = channelFirst ? d0 : d1;
        const int candidates = channelFirst ? d1 : d0;

        if (channels < 5 || candidates <= 0)
            continue;

        const float *data = static_cast<const float *>(outputs[outIndex].buf);

        for (int i = 0; i < candidates; ++i) {
            const auto valueAt = [&](int c) -> float {
                if (channelFirst)
                    return data[c * candidates + i];
                return data[i * channels + c];
            };

            if (channels == 6 && (labels.isEmpty() || labels.size() != 2)) {
                float x1 = valueAt(0);
                float y1 = valueAt(1);
                float x2 = valueAt(2);
                float y2 = valueAt(3);
                const float score = valueAt(4);
                const int classId = static_cast<int>(std::round(valueAt(5)));

                if (score < confThreshold)
                    continue;

                if (std::max(std::max(x1, y1), std::max(x2, y2)) <= 2.0f) {
                    x1 *= inputWidth;
                    x2 *= inputWidth;
                    y1 *= inputHeight;
                    y2 *= inputHeight;
                }

                x1 = (x1 - letterBox.padX) / letterBox.scale;
                y1 = (y1 - letterBox.padY) / letterBox.scale;
                x2 = (x2 - letterBox.padX) / letterBox.scale;
                y2 = (y2 - letterBox.padY) / letterBox.scale;

                int left = clampInt(static_cast<int>(std::round(x1)), 0, imageWidth - 1);
                int top = clampInt(static_cast<int>(std::round(y1)), 0, imageHeight - 1);
                int right = clampInt(static_cast<int>(std::round(x2)), 0, imageWidth - 1);
                int bottom = clampInt(static_cast<int>(std::round(y2)), 0, imageHeight - 1);

                if (right <= left || bottom <= top)
                    continue;

                DetectionResult det;
                det.classId = classId;
                det.label = labelForClass(classId);
                det.score = score;
                det.box = QRect(left, top, right - left, bottom - top);
                detections.push_back(det);
                continue;
            }

            if (labels.size() <= 1 && channels >= 15) {
                const int landmarkValues = channels - 5;
                if (landmarkValues % 2 == 0 || landmarkValues % 3 == 0) {
                    const int valuesPerPoint = (landmarkValues % 3 == 0) ? 3 : 2;
                    const int pointCount = landmarkValues / valuesPerPoint;
                    const float score = valueAt(4);

                    if (score < confThreshold)
                        continue;

                    float cx = valueAt(0);
                    float cy = valueAt(1);
                    float w = valueAt(2);
                    float h = valueAt(3);

                    if (std::max(std::max(cx, cy), std::max(w, h)) <= 2.0f) {
                        cx *= inputWidth;
                        w *= inputWidth;
                        cy *= inputHeight;
                        h *= inputHeight;
                    }

                    float x1 = (cx - w * 0.5f - letterBox.padX) / letterBox.scale;
                    float y1 = (cy - h * 0.5f - letterBox.padY) / letterBox.scale;
                    float x2 = (cx + w * 0.5f - letterBox.padX) / letterBox.scale;
                    float y2 = (cy + h * 0.5f - letterBox.padY) / letterBox.scale;

                    int left = clampInt(static_cast<int>(std::round(x1)), 0, imageWidth - 1);
                    int top = clampInt(static_cast<int>(std::round(y1)), 0, imageHeight - 1);
                    int right = clampInt(static_cast<int>(std::round(x2)), 0, imageWidth - 1);
                    int bottom = clampInt(static_cast<int>(std::round(y2)), 0, imageHeight - 1);

                    if (right <= left || bottom <= top)
                        continue;

                    DetectionResult det;
                    det.classId = 0;
                    det.label = labelForClass(0);
                    det.score = score;
                    det.box = QRect(left, top, right - left, bottom - top);
                    for (int k = 0; k < pointCount; ++k) {
                        const int base = 5 + k * valuesPerPoint;
                        if (valuesPerPoint == 3 && valueAt(base + 2) < 0.2f)
                            continue;
                        det.landmarks.push_back(mapPointToImage(valueAt(base),
                                                                valueAt(base + 1),
                                                                inputWidth,
                                                                inputHeight,
                                                                imageWidth,
                                                                imageHeight,
                                                                letterBox));
                    }
                    detections.push_back(det);
                    continue;
                }
            }

            int classOffset = 4;
            int classCount = channels - classOffset;
            bool hasObjectness = false;

            if (!labels.isEmpty()) {
                if (labels.size() == channels - 5) {
                    hasObjectness = true;
                    classOffset = 5;
                    classCount = labels.size();
                } else if (labels.size() == channels - 4) {
                    hasObjectness = false;
                    classOffset = 4;
                    classCount = labels.size();
                }
            }

            float cx = valueAt(0);
            float cy = valueAt(1);
            float w = valueAt(2);
            float h = valueAt(3);

            if (std::max(std::max(cx, cy), std::max(w, h)) <= 2.0f) {
                cx *= inputWidth;
                w *= inputWidth;
                cy *= inputHeight;
                h *= inputHeight;
            }

            int bestClass = -1;
            float bestScore = 0.0f;
            for (int c = 0; c < classCount; ++c) {
                float score = valueAt(classOffset + c);
                if (score > bestScore) {
                    bestScore = score;
                    bestClass = c;
                }
            }

            if (hasObjectness)
                bestScore *= valueAt(4);

            if (bestClass < 0 || bestScore < confThreshold)
                continue;

            float x1 = (cx - w * 0.5f - letterBox.padX) / letterBox.scale;
            float y1 = (cy - h * 0.5f - letterBox.padY) / letterBox.scale;
            float x2 = (cx + w * 0.5f - letterBox.padX) / letterBox.scale;
            float y2 = (cy + h * 0.5f - letterBox.padY) / letterBox.scale;

            int left = clampInt(static_cast<int>(std::round(x1)), 0, imageWidth - 1);
            int top = clampInt(static_cast<int>(std::round(y1)), 0, imageHeight - 1);
            int right = clampInt(static_cast<int>(std::round(x2)), 0, imageWidth - 1);
            int bottom = clampInt(static_cast<int>(std::round(y2)), 0, imageHeight - 1);

            if (right <= left || bottom <= top)
                continue;

            DetectionResult det;
            det.classId = bestClass;
            det.label = labelForClass(bestClass);
            det.score = bestScore;
            det.box = QRect(left, top, right - left, bottom - top);
            detections.push_back(det);
        }
    }

    return detections;
}

QVector<DetectionResult> YoloDetector::nms(const QVector<DetectionResult> &detections) const
{
    QVector<DetectionResult> sorted = detections;
    std::sort(sorted.begin(), sorted.end(), [](const DetectionResult &a, const DetectionResult &b) {
        return a.score > b.score;
    });

    QVector<DetectionResult> kept;
    std::vector<bool> removed(static_cast<size_t>(sorted.size()), false);

    for (int i = 0; i < sorted.size(); ++i) {
        if (removed[static_cast<size_t>(i)])
            continue;

        kept.push_back(sorted[i]);
        if (kept.size() >= 30)
            break;

        for (int j = i + 1; j < sorted.size(); ++j) {
            if (removed[static_cast<size_t>(j)])
                continue;
            if (sorted[i].classId == sorted[j].classId &&
                boxIou(sorted[i].box, sorted[j].box) > nmsThreshold) {
                removed[static_cast<size_t>(j)] = true;
            }
        }
    }

    return kept;
}
