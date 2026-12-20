// tracker.hpp — 基于 IoU 的贪心匹配跟踪器 + 中值平滑
#pragma once

#include <opencv2/core.hpp>

#include <deque>
#include <map>
#include <tuple>
#include <vector>

#include "yolo_onnx.hpp"

struct TrackedObject {
  int tid;
  cv::Rect2f bbox;   // xyxy
  int cls;
  float conf;
};

class SimpleTracker {
 public:
  explicit SimpleTracker(float iou_thresh = 0.3f, int max_lost = 15,
                         int smooth_len = 5);

  // dets -> 带稳定 tid 的结果
  std::vector<TrackedObject> update(const std::vector<Detection>& dets);

  // 该 tid 最近 N 帧中值 bbox (抗抖动)
  cv::Rect2f smooth_bbox(int tid) const;

  bool has_track(int tid) const { return tracks_.count(tid) > 0; }

  static float iou(const cv::Rect2f& a, const cv::Rect2f& b);

 private:
  struct Track {
    cv::Rect2f bbox;
    int cls;
    float conf;
    int lost = 0;
    std::deque<cv::Rect2f> hist;
  };

  std::map<int, Track> tracks_;
  int next_id_ = 0;
  float iou_thresh_;
  int max_lost_;
  int smooth_len_;
};
