#include "gesturethread.h"

#include <QDebug>

GestureThread::GestureThread(const QString &modelPath,
                             const QString &labelPath,
                             QObject *parent)
    : QThread(parent),
      modelPath(modelPath),
      labelPath(labelPath),
      hasFrame(false),
      running(false)
{
}

GestureThread::~GestureThread()
{
    stop();
    wait();
}

void GestureThread::stop()
{
    mutex.lock();
    running = false;
    condition.wakeOne();
    mutex.unlock();
}

void GestureThread::submitFrame(const QImage &img, const QSize &originalSize)
{
    mutex.lock();

    latestFrame = img.copy();
    latestOriginalSize = originalSize;
    hasFrame = true;

    condition.wakeOne();
    mutex.unlock();
}

void GestureThread::run()
{
    running = true;

    if (!detector.init(modelPath, labelPath)) {
        emit errorOccurred(QString("AI模型初始化失败: %1").arg(modelPath));
        running = false;
        return;
    }

    while (true) {
        mutex.lock();

        while (!hasFrame && running) {
            condition.wait(&mutex);
        }

        if (!running) {
            mutex.unlock();
            break;
        }

        QImage frame = latestFrame;
        QSize originalSize = latestOriginalSize;
        hasFrame = false;

        mutex.unlock();

        QVector<DetectionResult> detections = detectObjects(frame, originalSize);
        emit detectionsReady(detections);
    }

    detector.release();
}

QVector<DetectionResult> GestureThread::detectObjects(const QImage &img,
                                                      const QSize &originalSize)
{
    QVector<DetectionResult> detections = detector.detect(img);

    if (img.isNull() || originalSize.isEmpty() || img.size() == originalSize)
        return detections;

    const float scaleX = originalSize.width() / static_cast<float>(img.width());
    const float scaleY = originalSize.height() / static_cast<float>(img.height());

    for (int i = 0; i < detections.size(); ++i) {
        QRect box = detections[i].box;
        detections[i].box = QRect(static_cast<int>(box.x() * scaleX),
                                  static_cast<int>(box.y() * scaleY),
                                  static_cast<int>(box.width() * scaleX),
                                  static_cast<int>(box.height() * scaleY));
        for (int j = 0; j < detections[i].landmarks.size(); ++j) {
            QPointF point = detections[i].landmarks[j];
            detections[i].landmarks[j] = QPointF(point.x() * scaleX, point.y() * scaleY);
        }
    }

    return detections;
}
