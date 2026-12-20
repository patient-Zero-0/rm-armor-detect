// pnp_pose.cpp — RoboMaster 装甲板 PnP 3D 位姿解算
#include "pnp_pose.hpp"

#include <opencv2/calib3d.hpp>

#include <cmath>
#include <map>

namespace {

// 与训练一致的类别顺序
const char* kClassNames[] = {"red2", "red1", "blue2", "blue1", "blue3", "red3"};

// RM 官方装甲尺寸 (mm)
const std::map<std::string, std::pair<float, float>> kArmorSize = {
    {"small", {140.0f, 125.0f}},  // AM01
    {"large", {235.0f, 127.0f}},  // AM11
};

// 类别 -> 装甲尺寸归属 (1号=英雄, 大装甲)
const std::map<std::string, std::string> kClassArmorSize = {
    {"red1", "large"},  {"red2", "small"}, {"red3", "small"},
    {"blue1", "large"}, {"blue2", "small"}, {"blue3", "small"},
};

}  // namespace

ArmorPnP::ArmorPnP(int width, int height, float fx, float fy, float cx,
                   float cy, float fov_factor)
    : width_(width), height_(height) {
  float f = fx > 0 ? fx : width * fov_factor;
  float g = fy > 0 ? fy : f;
  float c_x = cx > 0 ? cx : width / 2.0f;
  float c_y = cy > 0 ? cy : height / 2.0f;

  K_ = cv::Mat::eye(3, 3, CV_64F);
  K_.at<double>(0, 0) = f;
  K_.at<double>(1, 1) = g;
  K_.at<double>(0, 2) = c_x;
  K_.at<double>(1, 2) = c_y;
  dist_ = cv::Mat::zeros(4, 1, CV_64F);  // 假设已去畸变
}

PoseResult ArmorPnP::solve(const cv::Rect2f& bbox, int cls,
                           const std::string& size_override) const {
  PoseResult res;
  std::string name =
      (cls >= 0 && cls < 6) ? std::string(kClassNames[cls]) : "red2";

  std::string size_key = size_override;
  if (size_key.empty()) {
    auto it = kClassArmorSize.find(name);
    size_key = (it != kClassArmorSize.end()) ? it->second : "small";
  }
  res.size_key = size_key;

  auto sz = kArmorSize.at(size_key);
  float hw = sz.first / 2.0f, hh = sz.second / 2.0f;

  // 物点 (板中心为原点, Z=0) — 左上, 右上, 右下, 左下
  std::vector<cv::Point3f> obj_pts = {
      {-hw, -hh, 0}, {hw, -hh, 0}, {hw, hh, 0}, {-hw, hh, 0}};

  float x1 = bbox.x, y1 = bbox.y;
  float x2 = bbox.x + bbox.width, y2 = bbox.y + bbox.height;
  std::vector<cv::Point2f> img_pts = {
      {x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}};

  cv::Mat rvec, tvec;
  bool ok = cv::solvePnP(obj_pts, img_pts, K_, dist_, rvec, tvec, false,
                         cv::SOLVEPNP_IPPE);
  if (!ok) return res;

  cv::Mat t64;
  tvec.convertTo(t64, CV_64F);
  double tz = t64.at<double>(2, 0);
  if (tz <= 0) return res;

  cv::Mat R;
  cv::Rodrigues(rvec, R);

  // 装甲板法向 (Z轴) 在相机系下的方向
  cv::Vec3d z_axis(R.at<double>(0, 2), R.at<double>(1, 2), R.at<double>(2, 2));
  double yaw = std::atan2(z_axis[0], z_axis[2]);
  double pitch = std::asin(std::max(-1.0, std::min(1.0, -z_axis[1])));
  cv::Vec3d x_axis(R.at<double>(0, 0), R.at<double>(1, 0), R.at<double>(2, 0));
  double roll = std::atan2(x_axis[1], x_axis[0]);

  double tx = t64.at<double>(0, 0) / 1000.0;
  double ty = t64.at<double>(1, 0) / 1000.0;
  double tz_m = t64.at<double>(2, 0) / 1000.0;

  res.valid = true;
  res.dist_m = (float)std::sqrt(tx * tx + ty * ty + tz_m * tz_m);
  res.yaw = (float)(yaw * 180.0 / CV_PI);
  res.pitch = (float)(pitch * 180.0 / CV_PI);
  res.roll = (float)(roll * 180.0 / CV_PI);
  res.tvec = cv::Vec3d(tx, ty, tz_m);
  res.rvec = cv::Vec3d(rvec.at<double>(0, 0), rvec.at<double>(1, 0),
                       rvec.at<double>(2, 0));
  return res;
}
