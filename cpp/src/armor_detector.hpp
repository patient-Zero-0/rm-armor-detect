// armor_detector.hpp — 检测 + 跟踪 + PnP 整合入口
#pragma once

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

#include "pnp_pose.hpp"
#include "tracker.hpp"
#include "yolo_onnx.hpp"

// 与训练一致的类别表
extern const char* kArmorClassNames[6];

struct ArmorResult {
  int tid;
  int cls_id;
  std::string class_name;
  float conf;
  cv::Rect2f bbox;  // xyxy
  PoseResult pose;
  bool has_pose;
};

class ArmorDetector {
 public:
  ArmorDetector(const std::string& onnx_path, float conf = 0.25f,
                float iou = 0.45f, bool enable_pnp = false, float fx = 0,
                float fov_factor = 1.05f);

  std::vector<ArmorResult> process(const cv::Mat& frame);

  // 在 frame 上画框/标签/位姿 (就地修改)
  void draw(cv::Mat& frame, const std::vector<ArmorResult>& results);

  int num_classes() const { return 6; }

 private:
  std::unique_ptr<YoloOnnx> model_;
  std::unique_ptr<SimpleTracker> tracker_;
  std::unique_ptr<ArmorPnP> pnp_;
  bool pnp_enabled_;
  float fx_;
  float fov_factor_;
  int last_w_ = 0, last_h_ = 0;
};
