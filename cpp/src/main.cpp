// main.cpp — RoboMaster 装甲板识别 CLI (摄像头 / 图片 / 视频)
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#ifdef RM_ARMOR_HIGHGUI
#include <opencv2/highgui.hpp>
#endif

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "armor_detector.hpp"

namespace {

struct Args {
  std::string source = "0";
  std::string model = "models/best.onnx";
  float conf = 0.25f;
  float iou = 0.45f;
  bool pnp = false;
  float fx = 0;
  float fov_factor = 1.05f;
  std::string save;
  bool no_show = false;
  bool valid = true;
};

void print_usage(const char* prog) {
  std::cout << "用法: " << prog << " --source <0|图片|视频> [选项]\n"
            << "  --source     摄像头索引(0=内置,1=外接) / 图片 / 视频\n"
            << "  --model      ONNX 模型路径 (默认 models/best.onnx)\n"
            << "  --conf       置信度阈值 (0.25)\n"
            << "  --iou        NMS IoU 阈值 (0.45)\n"
            << "  --pnp        启用 PnP 3D 位姿 (距离/偏航/俯仰)\n"
            << "  --fx         相机内参 fx (像素)\n"
            << "  --fov-factor 无内参时 fx=width*k (1.05)\n"
            << "  --save       输出路径 (图片另存 / 视频 mp4)\n"
            << "  --no-show    不弹窗 (机器人/服务器)\n"
            << "  -h, --help   显示本帮助\n";
}

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto need = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "缺少参数值: " << name << "\n";
        a.valid = false;
        return "";
      }
      return argv[++i];
    };
    if (k == "--source") a.source = need(k);
    else if (k == "--model") a.model = need(k);
    else if (k == "--conf") a.conf = std::stof(need(k));
    else if (k == "--iou") a.iou = std::stof(need(k));
    else if (k == "--pnp") a.pnp = true;
    else if (k == "--fx") a.fx = std::stof(need(k));
    else if (k == "--fov-factor") a.fov_factor = std::stof(need(k));
    else if (k == "--save") a.save = need(k);
    else if (k == "--no-show") a.no_show = true;
    else if (k == "-h" || k == "--help") {
      print_usage(argv[0]);
      std::exit(0);
    } else {
      std::cerr << "未知参数: " << k << "\n";
      a.valid = false;
    }
  }
  return a;
}

bool is_image(const std::string& s) {
  if (s.size() < 4) return false;
  std::string e;
  for (char c : s) e.push_back((char)std::tolower(c));
  return e.find(".jpg") != std::string::npos ||
         e.find(".jpeg") != std::string::npos ||
         e.find(".png") != std::string::npos ||
         e.find(".bmp") != std::string::npos ||
         e.find(".webp") != std::string::npos;
}

bool is_digits(const std::string& s) {
  if (s.empty()) return false;
  for (char c : s)
    if (!std::isdigit((unsigned char)c)) return false;
  return true;
}

// 单张图片
int run_image(const Args& a) {
  cv::Mat img = cv::imread(a.source);
  if (img.empty()) {
    std::cerr << "图片读不了: " << a.source << "\n";
    return 1;
  }
  ArmorDetector det(a.model, a.conf, a.iou, a.pnp, a.fx, a.fov_factor);

  auto t0 = std::chrono::steady_clock::now();
  auto results = det.process(img);
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
  det.draw(img, results);

  std::string out_path = a.save.empty() ? "out_det.jpg" : a.save;
  cv::imwrite(out_path, img);

  std::cout << "\n检测到 " << results.size() << " 个装甲板  (" << ms
            << "ms)  ->  " << out_path << "\n";
  for (auto& r : results) {
    std::printf("  #%d %s  conf=%.2f  bbox=[%d, %d, %d, %d]\n", r.tid,
                r.class_name.c_str(), r.conf, (int)r.bbox.x, (int)r.bbox.y,
                (int)(r.bbox.x + r.bbox.width),
                (int)(r.bbox.y + r.bbox.height));
    if (r.has_pose) {
      std::printf("       dist=%.2fm  yaw=%.1f  pitch=%.1f  roll=%.1f\n",
                  r.pose.dist_m, r.pose.yaw, r.pose.pitch, r.pose.roll);
    }
  }

#ifdef RM_ARMOR_HIGHGUI
  if (!a.no_show) {
    cv::imshow("RM Armor Detect", img);
    cv::waitKey(0);
    cv::destroyAllWindows();
  }
#endif
  return 0;
}

// 摄像头 / 视频
int run_stream(const Args& a) {
  bool is_cam = is_digits(a.source);
  cv::VideoCapture cap = is_cam ? cv::VideoCapture(std::stoi(a.source))
                                : cv::VideoCapture(a.source);
  if (!cap.isOpened()) {
    std::cerr << "打不开输入源: " << a.source
              << "\n提示: 摄像头索引试试 0 / 1 / 2\n";
    return 1;
  }

  ArmorDetector det(a.model, a.conf, a.iou, a.pnp, a.fx, a.fov_factor);

  cv::VideoWriter writer;
  int frames = 0;
  auto fps_t0 = std::chrono::steady_clock::now();
  std::cout << "\n输入: " << (is_cam ? "摄像头 " + a.source : a.source) << "\n";
  std::cout << "按 q / ESC 退出\n";

  while (true) {
    cv::Mat frame;
    if (!cap.read(frame)) {
      if (is_cam) {
#ifdef RM_ARMOR_HIGHGUI
        cv::waitKey(5);
#else
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
#endif
        continue;
      }
      break;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto results = det.process(frame);
    det.draw(frame, results);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0).count();
    ++frames;

    double secs = std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - fps_t0).count();
    double fps = frames / std::max(1e-6, secs);

    char bar[128];
    std::snprintf(bar, sizeof(bar), "%.1f fps | %ldms | dets=%zu", fps,
                  (long)ms, results.size());
    cv::putText(frame, bar, cv::Point(10, 26), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                cv::Scalar(255, 255, 255), 2);

    if (!a.save.empty()) {
      if (!writer.isOpened()) {
        writer.open(a.save, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), 30,
                    cv::Size(frame.cols, frame.rows));
      }
      writer.write(frame);
    }

#ifdef RM_ARMOR_HIGHGUI
    if (!a.no_show) {
      cv::imshow("RM Armor Detect", frame);
      int key = cv::waitKey(1) & 0xFF;
      if (key == 'q' || key == 27) break;
    }
#endif

    if (!is_cam && frames % 30 == 0) {
      std::printf("[%d帧] %.1ffps %ldms dets=%zu\n", frames, fps, (long)ms,
                  results.size());
      std::fflush(stdout);
    }
  }

  cap.release();
#ifdef RM_ARMOR_HIGHGUI
  writer.release();
  cv::destroyAllWindows();
#else
  writer.release();
#endif
  if (!a.save.empty()) std::cout << "已保存 -> " << a.save << "\n";
  std::cout << "完成, 共 " << frames << " 帧\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Args a = parse_args(argc, argv);
  if (!a.valid) {
    print_usage(argv[0]);
    return 1;
  }
  if (is_image(a.source)) return run_image(a);
  return run_stream(a);
}
