// tracker.cpp — 基于 IoU 的贪心匹配跟踪器 + 中值平滑
#include "tracker.hpp"

#include <algorithm>
#include <set>

SimpleTracker::SimpleTracker(float iou_thresh, int max_lost, int smooth_len)
    : iou_thresh_(iou_thresh), max_lost_(max_lost), smooth_len_(smooth_len) {}

float SimpleTracker::iou(const cv::Rect2f& a, const cv::Rect2f& b) {
  float x1 = std::max(a.x, b.x);
  float y1 = std::max(a.y, b.y);
  float x2 = std::min(a.x + a.width, b.x + b.width);
  float y2 = std::min(a.y + a.height, b.y + b.height);
  float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
  if (inter <= 0.f) return 0.f;
  float ua = a.width * a.height + b.width * b.height - inter;
  return ua > 0.f ? inter / ua : 0.f;
}

std::vector<TrackedObject> SimpleTracker::update(
    const std::vector<Detection>& dets) {
  // 候选未匹配轨迹
  std::set<int> unmatched;
  for (auto& kv : tracks_) unmatched.insert(kv.first);

  std::vector<bool> used(dets.size(), false);
  std::vector<TrackedObject> matched;
  matched.reserve(dets.size());

  // 贪心: 每个检测找同类别、IoU 最高且未匹配的轨迹
  for (size_t di = 0; di < dets.size(); ++di) {
    auto& d = dets[di];
    int best_tid = -1;
    float best_iou = iou_thresh_;
    for (int tid : unmatched) {
      const Track& tr = tracks_[tid];
      if (tr.cls != d.cls) continue;
      float v = iou(tr.bbox, d.bbox);
      if (v > best_iou) {
        best_iou = v;
        best_tid = tid;
      }
    }
    if (best_tid >= 0) {
      unmatched.erase(best_tid);
      used[di] = true;
      matched.push_back({best_tid, d.bbox, d.cls, d.conf});
    }
  }

  // 没匹配上的检测 -> 新轨迹
  for (size_t di = 0; di < dets.size(); ++di) {
    if (used[di]) continue;
    auto& d = dets[di];
    int tid = next_id_++;
    Track tr;
    tr.bbox = d.bbox;
    tr.cls = d.cls;
    tr.conf = d.conf;
    tr.lost = 0;
    tr.hist.push_back(d.bbox);
    tracks_[tid] = tr;
    matched.push_back({tid, d.bbox, d.cls, d.conf});
  }

  // 更新已有轨迹历史
  for (auto& m : matched) {
    Track& tr = tracks_[m.tid];
    tr.bbox = m.bbox;
    tr.conf = m.conf;
    tr.lost = 0;
    tr.hist.push_back(m.bbox);
    while ((int)tr.hist.size() > smooth_len_) tr.hist.pop_front();
  }

  // 未匹配轨迹 lost++
  for (int tid : unmatched) tracks_[tid].lost += 1;

  // 清理超时轨迹
  for (auto it = tracks_.begin(); it != tracks_.end();) {
    if (it->second.lost > max_lost_)
      it = tracks_.erase(it);
    else
      ++it;
  }

  return matched;
}

cv::Rect2f SimpleTracker::smooth_bbox(int tid) const {
  auto it = tracks_.find(tid);
  if (it == tracks_.end()) return cv::Rect2f();
  const auto& h = it->second.hist;
  if (h.empty()) return cv::Rect2f();

  std::vector<float> xs, ys, ws, hs;
  xs.reserve(h.size());
  ys.reserve(h.size());
  ws.reserve(h.size());
  hs.reserve(h.size());
  for (auto& r : h) {
    xs.push_back(r.x);
    ys.push_back(r.y);
    ws.push_back(r.width);
    hs.push_back(r.height);
  }
  auto med = [](std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
  };
  return cv::Rect2f(med(xs), med(ys), med(ws), med(hs));
}
