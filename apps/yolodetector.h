#ifndef YOLODETECTOR_H
#define YOLODETECTOR_H

#include "detectionresult.h"

#include <QImage>
#include <QString>
#include <QStringList>

#include <rknn_api.h>

#include <vector>

class YoloDetector
{
public:
    struct LetterBoxInfo
    {
        float scale;
        int padX;
        int padY;
    };

    YoloDetector();
    ~YoloDetector();

    bool init(const QString &modelPath,
              const QString &labelPath,
              float confThreshold = 0.35f,
              float nmsThreshold = 0.45f);
    void release();

    bool isReady() const;
    QVector<DetectionResult> detect(const QImage &image);

private:
    bool queryModelInfo();
    QString labelForClass(int classId) const;
    QVector<DetectionResult> parseOutput(const std::vector<rknn_output> &outputs,
                                         int imageWidth,
                                         int imageHeight,
                                         const LetterBoxInfo &letterBox) const;
    QVector<DetectionResult> nms(const QVector<DetectionResult> &detections) const;

private:
    rknn_context context;
    bool ready;

    rknn_input_output_num ioNum;
    std::vector<rknn_tensor_attr> inputAttrs;
    std::vector<rknn_tensor_attr> outputAttrs;

    int inputWidth;
    int inputHeight;
    int inputChannels;

    QStringList labels;
    float confThreshold;
    float nmsThreshold;
};

#endif
