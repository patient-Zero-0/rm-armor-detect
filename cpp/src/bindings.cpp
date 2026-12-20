// bindings.cpp — pybind11 绑定: C++ 核心暴露给 Python
//
// 设计: Python 传 numpy 数组 (H,W,3 uint8 BGR), 返回 list[dict]
//       跟原 Python 版 ArmorDetector 的返回结构一致, 便于无缝替换。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <opencv2/core.hpp>

#include "armor_detector.hpp"

namespace py = pybind11;

namespace {

// numpy (H,W,3) uint8 BGR -> cv::Mat (不拷贝: 借用 numpy 内存)
cv::Mat np_to_bgr(const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& arr) {
  auto buf = arr.request();
  if (buf.ndim != 3 || buf.shape[2] != 3) {
    throw py::value_error("需要 (H, W, 3) uint8 的 BGR 图像");
  }
  int h = (int)buf.shape[0], w = (int)buf.shape[1];
  return cv::Mat(h, w, CV_8UC3, buf.ptr);
}

py::dict result_to_dict(const ArmorResult& r) {
  py::dict d;
  d["tid"] = r.tid;
  d["cls"] = r.cls_id;
  d["class"] = r.class_name;
  d["conf"] = r.conf;
  d["bbox"] = py::make_tuple(r.bbox.x, r.bbox.y,
                             r.bbox.x + r.bbox.width,
                             r.bbox.y + r.bbox.height);
  if (r.has_pose) {
    py::dict p;
    p["valid"] = true;
    p["dist_m"] = r.pose.dist_m;
    p["yaw"] = r.pose.yaw;
    p["pitch"] = r.pose.pitch;
    p["roll"] = r.pose.roll;
    p["size_key"] = r.pose.size_key;
    d["pose"] = p;
  }
  return d;
}

}  // namespace

PYBIND11_MODULE(_armor_native, m) {
  m.doc() = "RoboMaster 装甲板检测 C++17 核心 (ONNX Runtime + OpenCV)";

  py::class_<ArmorDetector>(m, "ArmorDetector")
      .def(py::init<const std::string&, float, float, bool, float, float>(),
           py::arg("onnx_path"), py::arg("conf") = 0.25f,
           py::arg("iou") = 0.45f, py::arg("enable_pnp") = false,
           py::arg("fx") = 0.0f, py::arg("fov_factor") = 1.05f)
      .def(
          "process",
          [](ArmorDetector& self,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& img) {
            cv::Mat mat = np_to_bgr(img);
            auto results = self.process(mat);
            py::list out;
            for (auto& r : results) out.append(result_to_dict(r));
            return out;
          },
          py::arg("frame"))
      .def(
          "draw",
          [](ArmorDetector& self,
             const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& img,
             py::object results_obj) {
            // 把 Python 的 results 列表转回 ArmorResult 太重, 这里只支持不改结果的画框:
            // 传 results 就重新 process 一遍不现实, 所以 draw 接受 bbox/class/conf 三元组
            cv::Mat mat = np_to_bgr(img).clone();
            // 这里用 process 结果直接画 (简单起见: 调用方传回自己结果的数据)
            // 实际用法: det.draw(frame_png, res) -> res 来自 process()
            auto list = results_obj.cast<py::list>();
            std::vector<ArmorResult> rs;
            rs.reserve(list.size());
            for (auto item : list) {
              py::dict d = item.cast<py::dict>();
              ArmorResult r;
              r.tid = d["tid"].cast<int>();
              r.cls_id = d["cls"].cast<int>();
              r.class_name = d["class"].cast<std::string>();
              r.conf = d["conf"].cast<float>();
              auto bb = d["bbox"].cast<py::tuple>();
              float x1 = bb[0].cast<float>(), y1 = bb[1].cast<float>();
              float x2 = bb[2].cast<float>(), y2 = bb[3].cast<float>();
              r.bbox = cv::Rect2f(x1, y1, x2 - x1, y2 - y1);
              r.has_pose = d.contains("pose");
              if (r.has_pose) {
                py::dict p = d["pose"].cast<py::dict>();
                r.pose.valid = true;
                r.pose.dist_m = p["dist_m"].cast<float>();
                r.pose.yaw = p["yaw"].cast<float>();
                r.pose.pitch = p["pitch"].cast<float>();
                r.pose.roll = p["roll"].cast<float>();
                r.pose.size_key = p["size_key"].cast<std::string>();
              }
              rs.push_back(r);
            }
            self.draw(mat, rs);
            // cv::Mat -> numpy: 自己分配 numpy 数组再拷数据
            py::array_t<uint8_t> out({mat.rows, mat.cols, 3});
            auto info = out.mutable_unchecked<3>();
            for (int y = 0; y < mat.rows; ++y) {
              const uint8_t* row = mat.ptr<uint8_t>(y);
              for (int x = 0; x < mat.cols * 3; ++x)
                info(y, x / 3, x % 3) = row[x];
            }
            return out;
          },
          py::arg("frame"), py::arg("results"))
      .def_property_readonly("num_classes", &ArmorDetector::num_classes);

  m.def("class_names", []() {
    py::list names;
    for (int i = 0; i < 6; ++i) names.append(kArmorClassNames[i]);
    return names;
  });
}
