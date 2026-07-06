QT += core gui widgets
CONFIG += c++11
TARGET = camera_qt
CONFIG += link_pkgconfig
PKGCONFIG += opencv4

RKNN_API_DIR = $$PWD/../third_party/rknn_runtime_2.3.2

INCLUDEPATH += $$RKNN_API_DIR/include
LIBS += -L$$RKNN_API_DIR/aarch64 -lrknnrt

SOURCES += \
    main.cpp \
    camerathread.cpp \
    gesturethread.cpp \
    yolodetector.cpp

HEADERS += \
    camerathread.h \
    detectionresult.h \
    gesturethread.h \
    yolodetector.h
