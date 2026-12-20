// yolo_onnx.cpp — YOLOv8n ONNX 推理 (ONNX Runtime C++ API)
#include "yolo_onnx.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>

namespace {

// 与训练一致的类别数 (nc=6)
constexpr int kNumClasses = 6;

float iou_xyxy(const cv::Rect2f& a, const cv::Rect2f& b) {
  float x1 = std::max(a.x, b.x);
  float y1 = std::max(a.y, b.y);
  float x2 = std::min(a.x + a.width, b.x + b.width);
  float y2 = std::min(a.y + a.height, b.y + b.height);
  float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
  if (inter <= 0.f) return 0.f;
  float ua = a.width * a.height + b.width * b.height - inter;
  return ua > 0.f ? inter / ua : 0.f;
}

// 经典 NMS (按 conf 降序, 同类别抑制)
std::vector<int> nms(const std::vector<Detection>& dets, float iou_thresh) {
  std::vector<int> order(dets.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return dets[a].conf > dets[b].conf; });
  std::vector<int> keep;
  std::vector<bool> suppressed(dets.size(), false);
  for (size_t i = 0; i < order.size(); ++i) {
    int idx = order[i];
    if (suppressed[idx]) continue;
    keep.push_back(idx);
    for (size_t j = i + 1; j < order.size(); ++j) {
      int jdx = order[j];
      if (suppressed[jdx]) continue;
      if (dets[idx].cls != dets[jdx].cls) continue;
      if (iou_xyxy(dets[idx].bbox, dets[jdx].bbox) > iou_thresh)
        suppressed[jdx] = true;
    }
  }
  return keep;
}

}  // namespace

struct YoloOnnx::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "rm_armor"};
  Ort::SessionOptions opts;
  std::unique_ptr<Ort::Session> session;
  std::vector<std::string> input_names, output_names;
  std::vector<const char*> input_names_c, output_names_c;
  std::string input_name, output_name;
  std::vector<int64_t> input_shape;
  int num_classes = kNumClasses;
  int num_anchors = 8400;
};

YoloOnnx::YoloOnnx(const std::string& onnx_path, int imgsz, float conf,
                   float iou)
    : p_(new Impl()), imgsz_(imgsz), conf_(conf), iou_(iou), onnx_path_(onnx_path) {
  p_->opts.SetIntraOpNumThreads(4);
  p_->opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

  p_->session = std::make_unique<Ort::Session>(p_->env, onnx_path.c_str(),
                                               p_->opts);

  Ort::AllocatorWithDefaultOptions alloc;
  size_t n_in = p_->session->GetInputCount();
  size_t n_out = p_->session->GetOutputCount();
  for (size_t i = 0; i < n_in; ++i) {
    auto name = p_->session->GetInputNameAllocated(i, alloc);
    p_->input_names.emplace_back(name.get());
  }
  for (size_t i = 0; i < n_out; ++i) {
    auto name = p_->session->GetOutputNameAllocated(i, alloc);
    p_->output_names.emplace_back(name.get());
  }
  for (auto& s : p_->input_names) p_->input_names_c.push_back(s.c_str());
  for (auto& s : p_->output_names) p_->output_names_c.push_back(s.c_str());
  p_->input_name = p_->input_names[0];
  p_->output_name = p_->output_names[0];

  auto io = p_->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
  p_->input_shape = io.GetShape();  // [1,3,640,640]

  std::cout << "[YoloOnnx] " << onnx_path << "  input=" << p_->input_name
            << std::endl;
}

YoloOnnx::~YoloOnnx() { delete p_; }

std::vector<Detection> YoloOnnx::detect(const cv::Mat& img) {
  if (img.empty()) return {};

  const int h0 = img.rows, w0 = img.cols;
  const float r = std::min((float)imgsz_ / h0, (float)imgsz_ / w0);
  const int nh = (int)std::round(h0 * r), nw = (int)std::round(w0 * r);

  cv::Mat resized;
  cv::resize(img, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);

  // letterbox 到 imgsz x imgsz, 填充 114
  cv::Mat canvas(imgsz_, imgsz_, CV_8UC3, cv::Scalar(114, 114, 114));
  const int top = (imgsz_ - nh) / 2;
  const int left = (imgsz_ - nw) / 2;
  resized.copyTo(canvas(cv::Rect(left, top, nw, nh)));

  // BGR -> RGB, HWC -> CHW, /255
  cv::Mat rgb;
  cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
  std::vector<float> blob(3 * imgsz_ * imgsz_);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < imgsz_; ++y) {
      const uchar* row = rgb.ptr<uchar>(y);
      float* dst = blob.data() + c * imgsz_ * imgsz_ + y * imgsz_;
      for (int x = 0; x < imgsz_; ++x) dst[x] = row[x * 3 + c] / 255.0f;
    }
  }

  std::array<int64_t, 4> in_dims = {1, 3, imgsz_, imgsz_};
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(
      OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
      mem, blob.data(), blob.size(), in_dims.data(), in_dims.size());

  std::vector<const char*> in_names = {p_->input_names_c[0]};
  std::vector<const char*> out_names = {p_->output_names_c[0]};
  auto outs = p_->session->Run(Ort::RunOptions{nullptr}, in_names.data(),
                               &in_tensor, 1, out_names.data(), 1);

  auto shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
  const float* out = outs[0].GetTensorData<float>();

  // shape: [1, 4+nc, N] (YOLO 常见: 通道在前) 或 [1, N, 4+nc]
  // 先归一化成: ch_ = 通道数, n_ = anchors, 访问 out[ch * n_ + i]
  int ch_, n_;
  bool ch_first;
  if (shape.size() == 3) {
    ch_ = (int)shape[1];
    n_ = (int)shape[2];
  } else {
    ch_ = (int)shape[0];
    n_ = (int)shape[1];
  }
  // 通道数远小于 anchors (通常是 10 vs 8400)
  ch_first = (ch_ < n_ && ch_ < 100);
  if (!ch_first) std::swap(ch_, n_);

  // at(ch, i) -> 第 ch 个通道、第 i 个 anchor
  auto at = [&](int ch, int i) -> float {
    return ch_first ? out[ch * n_ + i] : out[i * ch_ + ch];
  };

  int nc = ch_ - 4;
  if (nc <= 0) nc = kNumClasses;

  std::vector<Detection> dets;
  for (int i = 0; i < n_; ++i) {
    float best = -1e9f;
    int best_c = -1;
    for (int c = 0; c < nc; ++c) {
      float v = at(4 + c, i);
      if (v > best) {
        best = v;
        best_c = c;
      }
    }
    if (best <= conf_) continue;

    float cx = at(0, i);
    float cy = at(1, i);
    float w = at(2, i);
    float h = at(3, i);

    float x1 = ((cx - w / 2) - left) / r;
    float y1 = ((cy - h / 2) - top) / r;
    float x2 = ((cx + w / 2) - left) / r;
    float y2 = ((cy + h / 2) - top) / r;

    x1 = std::max(0.f, std::min(x1, (float)w0));
    y1 = std::max(0.f, std::min(y1, (float)h0));
    x2 = std::max(0.f, std::min(x2, (float)w0));
    y2 = std::max(0.f, std::min(y2, (float)h0));
    if (x2 <= x1 || y2 <= y1) continue;

    Detection d;
    d.bbox = cv::Rect2f(x1, y1, x2 - x1, y2 - y1);
    d.cls = best_c;
    d.conf = best;
    dets.push_back(d);
  }

  auto keep = nms(dets, iou_);
  std::vector<Detection> result;
  result.reserve(keep.size());
  for (int k : keep) result.push_back(dets[k]);
  return result;
}
