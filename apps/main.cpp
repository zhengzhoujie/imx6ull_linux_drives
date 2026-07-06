#include <QApplication>
#include <QColor>
#include <QDebug>
#include <QFont>
#include <QLabel>
#include <QMetaType>
#include <QPainter>
#include <QPen>
#include <QPointF>
#include <QPixmap>
#include <QRect>
#include <QTransform>
#include <QVBoxLayout>
#include <QWidget>

#include "camerathread.h"
#include "detectionresult.h"
#include "gesturethread.h"

static QColor colorForLabel(const QString &label)
{
    const QString lower = label.toLower();
    if (lower.contains("face"))
        return QColor(0, 220, 120);
    if (lower.contains("hand") || lower.contains("gesture"))
        return QColor(255, 70, 70);
    return QColor(255, 190, 0);
}

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);

    qRegisterMetaType<DetectionResult>("DetectionResult");
    qRegisterMetaType<QVector<DetectionResult> >("QVector<DetectionResult>");

    QString videoDev = "/dev/video0";
    QString modelPath = "/userdata/models/yolov8.rknn";
    QString labelPath = "/userdata/models/labels.txt";

    if (argc > 1)
        modelPath = QString::fromLocal8Bit(argv[1]);
    if (argc > 2)
        labelPath = QString::fromLocal8Bit(argv[2]);

    QVector<DetectionResult> latestDetections;

    QWidget window;
    window.setWindowTitle("RK3568 Camera AI Preview");

    QVBoxLayout *layout = new QVBoxLayout(&window);

    QLabel *title = new QLabel("RK3568 YOLOv8 NPU Detection");
    title->setAlignment(Qt::AlignCenter);
    title->setFont(QFont("Arial", 24));
    title->setFixedHeight(60);

    QLabel *imageLabel = new QLabel;
    imageLabel->setAlignment(Qt::AlignCenter);
    imageLabel->setText("Opening camera...");
    imageLabel->setFont(QFont("Arial", 24));

    layout->addWidget(title);
    layout->addWidget(imageLabel, 1);

    CameraThread camera(videoDev, 1920, 1080);
    GestureThread gesture(modelPath, labelPath);

    int frameCount = 0;

    QObject::connect(&camera, &CameraThread::imageReady,
                     [&gesture, &frameCount](const QImage &img) {
        frameCount++;

        if (frameCount % 5 != 0)
            return;

        gesture.submitFrame(img, img.size());
    });

    QObject::connect(&gesture, &GestureThread::detectionsReady,
                     &window,
                     [&latestDetections](const QVector<DetectionResult> &detections) {
        latestDetections = detections;
    });

    QObject::connect(&gesture, &GestureThread::errorOccurred,
                     &window,
                     [title](const QString &err) {
        qWarning() << err;
        title->setText(err);
    });

    QObject::connect(&camera, &CameraThread::imageReady,
                     [imageLabel, &latestDetections](const QImage &img) {
        QImage show = img.copy();
        QPainter painter(&show);
        painter.setFont(QFont("Arial", 42));

        for (int i = 0; i < latestDetections.size(); ++i) {
            const DetectionResult &det = latestDetections[i];
            const QColor color = colorForLabel(det.label);
            painter.setPen(QPen(color, 4));
            painter.drawRect(det.box);

            if (!det.landmarks.isEmpty()) {
                painter.setPen(QPen(QColor(0, 220, 255), 3));
                painter.setBrush(QColor(0, 220, 255));
                for (int j = 0; j < det.landmarks.size(); ++j)
                    painter.drawEllipse(det.landmarks[j], 5, 5);

                painter.setPen(QPen(QColor(0, 220, 255), 2));
                if (det.landmarks.size() == 5) {
                    const int pairs[][2] = {{0, 1}, {0, 2}, {1, 2}, {2, 3}, {2, 4}, {3, 4}};
                    for (size_t j = 0; j < sizeof(pairs) / sizeof(pairs[0]); ++j)
                        painter.drawLine(det.landmarks[pairs[j][0]], det.landmarks[pairs[j][1]]);
                } else {
                    for (int j = 1; j < det.landmarks.size(); ++j)
                        painter.drawLine(det.landmarks[j - 1], det.landmarks[j]);
                }
            }

            const QString text = QString("%1 %2").arg(det.label).arg(det.score, 0, 'f', 2);
            const int textY = det.box.y() > 50 ? det.box.y() - 10 : det.box.y() + 50;
            painter.setPen(QPen(color, 4));
            painter.drawText(det.box.x(), textY, text);
        }

        painter.end();

        QImage rotated = show.transformed(QTransform().rotate(-90));
        imageLabel->setPixmap(QPixmap::fromImage(rotated).scaled(
            imageLabel->size(),
            Qt::KeepAspectRatio,
            Qt::SmoothTransformation));
    });

    QObject::connect(&camera, &CameraThread::errorOccurred,
                     [imageLabel](const QString &err) {
        imageLabel->setText(err);
    });

    qDebug() << "启动了, model:" << modelPath << "labels:" << labelPath;
    gesture.start();
    camera.start();

    window.showFullScreen();

    int ret = app.exec();

    camera.stop();
    camera.wait();

    gesture.stop();
    gesture.wait();

    return ret;
}
