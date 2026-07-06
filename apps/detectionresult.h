#ifndef DETECTIONRESULT_H
#define DETECTIONRESULT_H

#include <QMetaType>
#include <QPointF>
#include <QRect>
#include <QString>
#include <QVector>

struct DetectionResult
{
    QString label;
    QRect box;
    QVector<QPointF> landmarks;
    float score;
    int classId;
};

Q_DECLARE_METATYPE(DetectionResult)
Q_DECLARE_METATYPE(QVector<DetectionResult>)

#endif
