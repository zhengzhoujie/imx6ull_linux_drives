#ifndef GESTURETHREAD_H
#define GESTURETHREAD_H

#include "detectionresult.h"
#include "yolodetector.h"

#include <QImage>
#include <QMutex>
#include <QSize>
#include <QString>
#include <QThread>
#include <QWaitCondition>

class GestureThread : public QThread
{
    Q_OBJECT

public:
    explicit GestureThread(const QString &modelPath,
                           const QString &labelPath,
                           QObject *parent = nullptr);
    ~GestureThread();

    void submitFrame(const QImage &img, const QSize &originalSize);
    void stop();

signals:
    void detectionsReady(const QVector<DetectionResult> &detections);
    void errorOccurred(const QString &message);

protected:
    void run() override;

private:
    QVector<DetectionResult> detectObjects(const QImage &img,
                                           const QSize &originalSize);

private:
    QMutex mutex;
    QWaitCondition condition;

    QImage latestFrame;
    QSize latestOriginalSize;
    QString modelPath;
    QString labelPath;
    YoloDetector detector;

    bool hasFrame;
    bool running;
};

#endif
