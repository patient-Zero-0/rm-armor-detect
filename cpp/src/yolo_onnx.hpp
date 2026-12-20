// yolo_onnx.hpp — YOLOv8n ONNX 推理 (ONNX Runtime C++ API)
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <array>
#include <string>
#include <vector>

struct Detection {
  cv::Rect2f bbox;   // xyxy (像素, 原图坐标)
  int cls;           // 类别索引
  float conf;        // 置信度
};

class YoloOnnx {
 public:
  YoloOnnx(const std::string& onnx_path, int imgsz = 640, float conf = 0.25f,
           float iou = 0.45f);
  ~YoloOnnx();

  // 输入 BGR 图, 返回检测结果 (xyxy 版)
  std::vector<Detection> detect(const cv::Mat& img);

  int imgsz() const { return imgsz_; }

 private:
  struct Impl;
  Impl* p_;
  int imgsz_;
  float conf_;
  float iou_;
  std::string onnx_path_;
};
