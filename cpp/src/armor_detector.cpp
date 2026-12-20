// armor_detector.cpp — 检测 + 跟踪 + PnP 整合入口
#include "armor_detector.hpp"

#include <opencv2/imgproc.hpp>

#include <cstdio>

const char* kArmorClassNames[6] = {"red2", "red1", "blue2",
                                    "blue1", "blue3", "red3"};

namespace {

// 画框颜色 (BGR), 与 Python 版一致
cv::Scalar class_color(int cls) {
  switch (cls) {
    case 0: return cv::Scalar(0, 0, 255);     // red2
    case 1: return cv::Scalar(0, 0, 200);     // red1
    case 2: return cv::Scalar(255, 0, 0);     // blue2
    case 3: return cv::Scalar(200, 0, 0);     // blue1
    case 4: return cv::Scalar(255, 128, 0);   // blue3
    case 5: return cv::Scalar(0, 0, 128);     // red3
    default: return cv::Scalar(0, 255, 0);
  }
}

}  // namespace

ArmorDetector::ArmorDetector(const std::string& onnx_path, float conf,
                             float iou, bool enable_pnp, float fx,
                             float fov_factor)
    : pnp_enabled_(enable_pnp), fx_(fx), fov_factor_(fov_factor) {
  model_ = std::make_unique<YoloOnnx>(onnx_path, 640, conf, iou);
  tracker_ = std::make_unique<SimpleTracker>();
}

std::vector<ArmorResult> ArmorDetector::process(const cv::Mat& frame) {
  auto dets = model_->detect(frame);
  auto tracked = tracker_->update(dets);

  int w = frame.cols, h = frame.rows;
  if (pnp_enabled_ && (pnp_ == nullptr || w != last_w_ || h != last_h_)) {
    pnp_ = std::make_unique<ArmorPnP>(w, h, fx_, 0, 0, 0, fov_factor_);
    last_w_ = w;
    last_h_ = h;
  }

  std::vector<ArmorResult> out;
  out.reserve(tracked.size());
  for (auto& t : tracked) {
    ArmorResult r;
    r.tid = t.tid;
    r.cls_id = t.cls;
    r.class_name = (t.cls >= 0 && t.cls < 6) ? kArmorClassNames[t.cls] : "?";
    r.conf = t.conf;
    r.bbox = t.bbox;
    r.has_pose = false;
    if (pnp_) {
      r.pose = pnp_->solve(t.bbox, t.cls);
      r.has_pose = r.pose.valid;
    }
    out.push_back(r);
  }
  return out;
}

void ArmorDetector::draw(cv::Mat& frame,
                         const std::vector<ArmorResult>& results) {
  for (auto& r : results) {
    int x1 = (int)r.bbox.x, y1 = (int)r.bbox.y;
    int x2 = (int)(r.bbox.x + r.bbox.width);
    int y2 = (int)(r.bbox.y + r.bbox.height);
    cv::Scalar color = class_color(r.cls_id);

    cv::rectangle(frame, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);

    // 平滑框 (细黄线)
    if (tracker_->has_track(r.tid)) {
      cv::Rect2f sb = tracker_->smooth_bbox(r.tid);
      cv::rectangle(frame, cv::Point((int)sb.x, (int)sb.y),
                    cv::Point((int)(sb.x + sb.width), (int)(sb.y + sb.height)),
                    cv::Scalar(0, 255, 255), 1);
    }

    char label[128];
    std::snprintf(label, sizeof(label), "#%d %s %.2f", r.tid,
                  r.class_name.c_str(), r.conf);
    cv::putText(frame, label, cv::Point(x1, std::max(14, y1 - 7)),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);

    if (r.has_pose) {
      char pl[128];
      std::snprintf(pl, sizeof(pl), "%.1fm y%.0f p%.0f", r.pose.dist_m,
                    r.pose.yaw, r.pose.pitch);
      cv::putText(frame, pl,
                  cv::Point(x1, std::min(frame.rows - 6, y2 + 20)),
                  cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 2);
    }
  }
}
