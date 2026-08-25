#include "ovinf/ovinf_amp_buffer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace ovinf {

AmpBufferPolicy::~AmpBufferPolicy() {
  exiting_.store(true);
  if (worker_thread_.joinable()) {
    worker_thread_.join();
  }
}

AmpBufferPolicy::AmpBufferPolicy(const YAML::Node &config)
    : BasePolicy(config) {
  // Read config
  size_t joint_counter = 0;
  for (auto const &name : config["policy_joint_names"]) {
    joint_names_[name.as<std::string>()] = joint_counter++;
  }

  cycle_time_ = config["cycle_time"].as<float>();
  phase_offset_left_ = config["phase_offset_left"].as<float>();
  phase_offset_right_ = config["phase_offset_right"].as<float>();

  stand_threshold_ = config["stand_threshold"].as<float>();
  single_obs_size_ = config["single_obs_size"].as<size_t>();
  obs_buffer_size_ = config["obs_buffer_size"].as<size_t>();
  action_size_ = config["action_size"].as<size_t>();
  if (action_size_ != joint_counter) {
    throw std::runtime_error("Action size mismatch");
  }
  action_scale_ = config["action_scale"].as<float>();
  obs_scale_ang_vel_ = config["obs_scales"]["ang_vel"].as<float>();
  obs_scale_lin_vel_ = config["obs_scales"]["lin_vel"].as<float>();
  obs_scale_command_ = config["obs_scales"]["command"].as<float>();
  obs_scale_dof_pos_ = config["obs_scales"]["dof_pos"].as<float>();
  obs_scale_dof_vel_ = config["obs_scales"]["dof_vel"].as<float>();
  obs_scale_proj_gravity_ = config["obs_scales"]["proj_gravity"].as<float>();
  clip_action_ = config["clip_action"].as<float>();
  joint_default_position_ = VectorT(joint_names_.size());
  stick_to_core_ = config["stick_to_core"].as<size_t>();
  log_name_ = config["log_name"].as<std::string>();
  use_absolute_clock_ = config["use_absolute_clock"].as<bool>();
  control_period_ = config["control_period"].as<float>();

  // ------------------------------------------------------------
  // Self-buffer configuration.
  //
  // All fields are optional. This keeps the existing YAML usable:
  // policy_type: "AmpBuffer" alone is enough to use defaults.
  // ------------------------------------------------------------
  if (config["self_buffer"]) {
    const auto sb = config["self_buffer"];
    buffer_enabled_ =
        sb["enabled"] ? sb["enabled"].as<bool>() : true;

    virtual_mass_ =
        ReadCfgFloat(sb, "virtual_mass", virtual_mass_);

    buffer_response_time_ =
        ReadCfgFloat(
            sb,
            "buffer_response_time",
            buffer_response_time_);

    damping_ratio_ =
        ReadCfgFloat(sb, "damping_ratio", damping_ratio_);

    impact_stiffness_scale_ =
        ReadCfgFloat(
            sb,
            "impact_stiffness_scale",
            impact_stiffness_scale_);

    max_compression_ =
        ReadCfgFloat(
            sb,
            "max_compression",
            max_compression_);

    max_joint_correction_ =
        ReadCfgFloat(
            sb,
            "max_joint_correction",
            max_joint_correction_);

    impact_velocity_threshold_ =
        ReadCfgFloat(
            sb,
            "impact_velocity_threshold",
            impact_velocity_threshold_);
  }

  const float omega_n =
      4.0f / std::max(buffer_response_time_, 1.0e-4f);

  buffer_stiffness_ =
      virtual_mass_ * omega_n * omega_n;

  buffer_damping_ =
      2.0f * damping_ratio_ *
      std::sqrt(
          std::max(
              0.0f,
              virtual_mass_ * buffer_stiffness_));


  for (auto const &pair : joint_names_) {
    joint_default_position_(pair.second, 0) =
        config["policy_default_position"][pair.first].as<float>();
  }

  // Create buffer
  obs_buffer_ = std::make_shared<HistoryBuffer<float>>(single_obs_size_,
                                                       obs_buffer_size_);
  input_queue_ = moodycamel::ReaderWriterQueue<VectorT>(obs_buffer_size_ * 2);
  last_action_ = VectorT(action_size_).setZero();
  latest_target_ = VectorT(action_size_).setZero();
  latest_joint_pos_ = VectorT(action_size_).setZero();
  latest_joint_vel_ = VectorT(action_size_).setZero();

  buffer_pos_ = VectorT(2).setZero();
  buffer_vel_ = VectorT(2).setZero();
  buffer_acc_ = VectorT(2).setZero();

  auto find_joint_id =
      [&](const std::string& name) -> int {
        auto it = joint_names_.find(name);
        if (it == joint_names_.end()) {
          return -1;
        }
        return static_cast<int>(it->second);
      };

  l_hip_p_id_ = find_joint_id("l_hip_p");
  l_knee_id_ = find_joint_id("l_knee");
  l_ankle_p_id_ = find_joint_id("l_ankle_p");

  r_hip_p_id_ = find_joint_id("r_hip_p");
  r_knee_id_ = find_joint_id("r_knee");
  r_ankle_p_id_ = find_joint_id("r_ankle_p");

  if (l_hip_p_id_ < 0 ||
      l_knee_id_ < 0 ||
      l_ankle_p_id_ < 0 ||
      r_hip_p_id_ < 0 ||
      r_knee_id_ < 0 ||
      r_ankle_p_id_ < 0) {
    throw std::runtime_error(
        "AmpBufferPolicy requires l/r hip_p, knee and ankle_p joints.");
  }


  // Create logger
  log_flag_ = config["log_data"].as<bool>();
  if (log_flag_) {
    CreateLog(config);
  }

  // Create model
  compiled_model_ = ov::Core().compile_model(model_path_, device_);
  if (compiled_model_.input().get_element_type() != ov::element::f32) {
    throw std::runtime_error(
        "Model input type is not f32. Please convert the model to f32.");
  }

  infer_request_ = compiled_model_.create_infer_request();
  input_info_ = compiled_model_.input();

  inference_done_.store(true);
  exiting_.store(false);
  worker_thread_ = std::thread(&AmpBufferPolicy::WorkerThread, this);
}

bool AmpBufferPolicy::WarmUp(RobotObservation<float> const &obs_pack) {
  double gait_time_value = 0.0;

  VectorT obs(single_obs_size_);
  obs.setZero();
  gait_start_ = false;

  if (!inference_done_.load()) {
    input_queue_.enqueue(obs);
    return false;
  } else {
    while (input_queue_.peek() != nullptr) {
      VectorT old_obs;
      input_queue_.try_dequeue(old_obs);
      obs_buffer_->AddObservation(old_obs);
    }
    obs_buffer_->AddObservation(obs);

    {
      std::lock_guard<std::mutex> lock(latest_obs_mutex_);
      latest_joint_pos_ = obs_pack.joint_pos;
      latest_joint_vel_ = obs_pack.joint_vel;
      latest_command_norm_ = obs_pack.command.norm();
    }

    ov::Tensor input_tensor(input_info_.get_element_type(),
                            input_info_.get_shape(),
                            obs_buffer_->GetObsHistory().data());
    infer_start_time_ = std::chrono::high_resolution_clock::now();

    infer_request_.set_input_tensor(input_tensor);
    inference_done_.store(false);

    return true;
  }
}

bool AmpBufferPolicy::InferUnsync(RobotObservation<float> const &obs_pack) {
  if (gait_start_ == false && obs_pack.command.norm() > stand_threshold_) {
    gait_start_ = true;
    current_gait_time_ = 0.0;
    gait_start_time_ = std::chrono::steady_clock::now();
  } else if (gait_start_ == true &&
             obs_pack.command.norm() < stand_threshold_ &&
             std::abs(std::sin(2 * M_PI * current_gait_time_ / cycle_time_)) <
                 0.05 &&
             std::cos(2 * M_PI * current_gait_time_ / cycle_time_) > 0.0) {
    gait_start_ = false;
  }

  double gait_time_value = 0.0;
  if (gait_start_) {
    if (use_absolute_clock_) {
      current_gait_time_ =
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        gait_start_time_)
              .count();
    } else {
      current_gait_time_ += control_period_;
    }

    gait_time_value = current_gait_time_ / cycle_time_;
  }

  // if (gait_start_ == false) {
  //   gait_start_ = true;
  //   gait_start_time_ = std::chrono::steady_clock::now();
  //   current_gait_time_ = 0.0;
  // }
  // if (use_absolute_clock_) {
  //   current_gait_time_ =
  //       std::chrono::duration<double>(std::chrono::steady_clock::now() -
  //                                     gait_start_time_)
  //           .count();
  // } else {
  //   current_gait_time_ += control_period_;
  // }
  // double gait_time_value = current_gait_time_ / cycle_time_;

  VectorT obs(single_obs_size_);
  obs.setZero();
  // obs.segment(0, 2) =
  //     Eigen::Vector2f{std::sin(2 * M_PI * (gait_time_value + this->phase_offset_left_)), 
  //                     std::sin(2 * M_PI * (gait_time_value + this->phase_offset_right_))};
  // obs.segment(2, 2) =
  //     Eigen::Vector2f{std::cos(2 * M_PI * (gait_time_value + this->phase_offset_left_)), 
  //                     std::cos(2 * M_PI * (gait_time_value + this->phase_offset_right_))};
  if (gait_start_==false) {
  obs.segment(0, 2) = Eigen::Vector2f{0.0, 0.0};  // sin = 0
  obs.segment(2, 2) = Eigen::Vector2f{1.0, 1.0};  // cos = 1
} else {
  double phase_l = gait_time_value + this->phase_offset_left_;
  double phase_r = gait_time_value + this->phase_offset_right_;

  obs.segment(0, 2) =
      Eigen::Vector2f{std::sin(2 * M_PI * phase_l),
                      std::sin(2 * M_PI * phase_r)};
  obs.segment(2, 2) =
      Eigen::Vector2f{std::cos(2 * M_PI * phase_l),
                      std::cos(2 * M_PI * phase_r)};
}
  VectorT command_scaled(3);
  command_scaled.segment(0, 2) =
      obs_pack.command.segment(0, 2) * obs_scale_lin_vel_;
  command_scaled(2) = obs_pack.command(2) * obs_scale_ang_vel_;
  obs.segment(4, 3) = command_scaled * obs_scale_command_;
  obs.segment(7, action_size_) =
      (obs_pack.joint_pos - joint_default_position_) * obs_scale_dof_pos_;
  obs.segment(7 + action_size_, action_size_) =
      obs_pack.joint_vel * obs_scale_dof_vel_;
  obs.segment(7 + 2 * action_size_, action_size_) = last_action_;
  obs.segment(7 + 3 * action_size_, 3) = obs_pack.ang_vel * obs_scale_ang_vel_;
  obs.segment(10 + 3 * action_size_, 3) =
      obs_pack.proj_gravity * obs_scale_proj_gravity_;

  {
    std::lock_guard<std::mutex> lock(latest_obs_mutex_);
    latest_joint_pos_ = obs_pack.joint_pos;
    latest_joint_vel_ = obs_pack.joint_vel;
    latest_command_norm_ = obs_pack.command.norm();
  }

  if (!inference_done_.load()) {
    input_queue_.enqueue(obs);
    return false;
  } else {
    while (input_queue_.peek() != nullptr) {
      VectorT old_obs;
      input_queue_.try_dequeue(old_obs);
      obs_buffer_->AddObservation(old_obs);
    }
    obs_buffer_->AddObservation(obs);

    ov::Tensor input_tensor(input_info_.get_element_type(),
                            input_info_.get_shape(),
                            obs_buffer_->GetObsHistory().data());
    infer_start_time_ = std::chrono::high_resolution_clock::now();

    infer_request_.set_input_tensor(input_tensor);
    inference_done_.store(false);

    if (log_flag_) {
      WriteLog(obs_pack);
    }

    return true;
  }
}

std::optional<AmpPolicy::VectorT> AmpBufferPolicy::GetResult(
    const size_t timeout) {
  if (inference_done_.load()) [[unlikely]] {
    return latest_target_;
  } else {
    std::this_thread::sleep_for(std::chrono ::microseconds(timeout));
    if (inference_done_.load()) [[likely]] {
      return latest_target_;
    }
    return std::nullopt;
  }
}

void AmpBufferPolicy::PrintInfo() {
  std::cout << "Load model: " << this->model_path_ << std::endl;
  std::cout << "Device: " << device_ << std::endl;
  std::cout << "Single obs size: " << single_obs_size_ << std::endl;
  std::cout << "Obs buffer size: " << obs_buffer_size_ << std::endl;
  std::cout << "Action size: " << action_size_ << std::endl;
  std::cout << "Action scale: " << action_scale_ << std::endl;
  std::cout << "  - Obs scale ang vel: " << obs_scale_ang_vel_ << std::endl;
  std::cout << "  - Obs scale lin vel: " << obs_scale_lin_vel_ << std::endl;
  std::cout << "  - Obs scale command: " << obs_scale_command_ << std::endl;
  std::cout << "  - Obs scale dof pos: " << obs_scale_dof_pos_ << std::endl;
  std::cout << "  - Obs scale dof vel: " << obs_scale_dof_vel_ << std::endl;
  std::cout << "  - Obs scale proj gravity: " << obs_scale_proj_gravity_
            << std::endl;
  std::cout << "Clip action: " << clip_action_ << std::endl;
  std::cout << "Joint default position: " << joint_default_position_.transpose()
            << std::endl;
  std::cout << "Self-buffer enabled: "
            << buffer_enabled_ << std::endl;
  std::cout << "Self-buffer virtual mass: "
            << virtual_mass_ << std::endl;
  std::cout << "Self-buffer response time: "
            << buffer_response_time_ << std::endl;
  std::cout << "Self-buffer damping ratio: "
            << damping_ratio_ << std::endl;
  std::cout << "Self-buffer stiffness: "
            << buffer_stiffness_ << std::endl;
  std::cout << "Self-buffer damping: "
            << buffer_damping_ << std::endl;
  std::cout << "Self-buffer impact K scale: "
            << impact_stiffness_scale_ << std::endl;
  std::cout << "Self-buffer max compression: "
            << max_compression_ << std::endl;
  std::cout << "Self-buffer max joint correction: "
            << max_joint_correction_ << std::endl;

  std::cout << "Joint names: " << std::endl;
  for (const auto &pair : joint_names_) {
    std::cout << "  - " << pair.first << ": " << pair.second << std::endl;
  }
}

void AmpBufferPolicy::WorkerThread() {
  if (realtime_) {
    if (!setProcessHighPriority(99)) {
      std::cerr << "Failed to set process high priority." << std::endl;
    }
    if (!StickThisThreadToCore(stick_to_core_)) {
      std::cerr << "Failed to stick thread to core." << std::endl;
    }
  }

  while (exiting_.load() == false) {
    if (!inference_done_.load()) {
      infer_request_.infer();
      auto action_tensor = infer_request_.get_output_tensor();
      infer_end_time_ = std::chrono::high_resolution_clock::now();
      std::chrono::duration<double> elapsed_seconds =
          infer_end_time_ - infer_start_time_;
      // std::cout << "Inference time: " << elapsed_seconds.count() * 1000
      //           << "ms" << std::endl;
      inference_time_ = elapsed_seconds.count() * 1000;

      VectorT action_eigen =
          Eigen::Map<VectorT>(action_tensor.data<float>(), action_size_)
              .cwiseMin(clip_action_)
              .cwiseMax(-clip_action_);

      last_action_ = action_eigen;

      VectorT policy_target =
          action_eigen * action_scale_ +
          joint_default_position_;

      VectorT joint_pos;
      VectorT joint_vel;
      float command_norm = 0.0f;

      {
        std::lock_guard<std::mutex> lock(latest_obs_mutex_);
        joint_pos = latest_joint_pos_;
        joint_vel = latest_joint_vel_;
        command_norm = latest_command_norm_;
      }

      if (buffer_enabled_ &&
          command_norm > stand_threshold_) {
        latest_target_ =
            ApplySelfBuffer(
                policy_target,
                joint_pos,
                joint_vel,
                control_period_);
      } else {
        ResetBuffer();
        latest_target_ = policy_target;
      }
    }
    inference_done_.store(true);
    std::this_thread::sleep_for(std::chrono::microseconds(10));
  }
}


float AmpBufferPolicy::ReadCfgFloat(
    const YAML::Node& node,
    const char* key,
    float default_value) const {
  if (!node[key]) {
    return default_value;
  }
  return node[key].as<float>();
}

void AmpBufferPolicy::ResetBuffer() {
  buffer_pos_.setZero();
  buffer_vel_.setZero();
  buffer_acc_.setZero();
  buffer_active_[0] = false;
  buffer_active_[1] = false;
}

void AmpBufferPolicy::UpdateBufferFoot(
    int foot,
    const VectorT& joint_pos,
    const VectorT& joint_vel,
    float dt) {
  const int hip_id =
      (foot == 0) ? l_hip_p_id_ : r_hip_p_id_;
  const int knee_id =
      (foot == 0) ? l_knee_id_ : r_knee_id_;
  const int ankle_id =
      (foot == 0) ? l_ankle_p_id_ : r_ankle_p_id_;

  if (hip_id < 0 ||
      knee_id < 0 ||
      ankle_id < 0 ||
      hip_id >= joint_vel.size() ||
      knee_id >= joint_vel.size() ||
      ankle_id >= joint_vel.size()) {
    buffer_active_[foot] = false;
    return;
  }

  // ------------------------------------------------------------
  // Worker-only predictive impact proxy.
  //
  // Since RobotObservation does not expose ContactSensor or foot
  // Cartesian velocity, we use the velocity of the leg-compression
  // synergy as the trigger:
  //
  //   s_dot = 0.25 qdot_hip + 1.0 qdot_knee + 0.25 qdot_ankle
  //
  // Positive s_dot means the leg is moving toward a more compressed
  // configuration under the current robot joint convention.
  // ------------------------------------------------------------
  const float compression_velocity =
      0.25f * joint_vel(hip_id) +
      1.00f * joint_vel(knee_id) +
      0.25f * joint_vel(ankle_id);

  const bool trigger =
      compression_velocity >
      impact_velocity_threshold_;

  if (!buffer_active_[foot] &&
      trigger) {
    buffer_active_[foot] = true;
    buffer_pos_(foot) = 0.0f;
    buffer_vel_(foot) = 0.0f;
    buffer_acc_(foot) = 0.0f;
  }

  if (!buffer_active_[foot]) {
    return;
  }

  float K = buffer_stiffness_;
  float D = buffer_damping_;

  // During active impact the virtual spring is softened, while D
  // is recomputed from the same damping ratio rather than scaled
  // independently.
  K *= impact_stiffness_scale_;

  D =
      2.0f *
      damping_ratio_ *
      std::sqrt(
          std::max(
              0.0f,
              virtual_mass_ * K));

  const float effective_speed =
      std::max(
          0.0f,
          compression_velocity -
              impact_velocity_threshold_);

  // Predictive impact force proxy:
  //
  //   F ≈ M * v_excess / dt
  //
  const float force =
      virtual_mass_ *
      effective_speed /
      std::max(dt, 1.0e-4f);

  const float x =
      buffer_pos_(foot);

  const float v =
      buffer_vel_(foot);

  float acceleration =
      (force -
       D * v -
       K * x) /
      std::max(
          virtual_mass_,
          1.0e-6f);

  const float max_acc =
      6.0f *
      max_compression_ /
      std::max(
          buffer_response_time_ *
              buffer_response_time_,
          1.0e-6f);

  acceleration =
      std::clamp(
          acceleration,
          -max_acc,
          max_acc);

  float velocity =
      v + acceleration * dt;

  const float max_vel =
      3.0f *
      max_compression_ /
      std::max(
          buffer_response_time_,
          1.0e-4f);

  velocity =
      std::clamp(
          velocity,
          -max_vel,
          max_vel);

  float position =
      x + velocity * dt;

  position =
      std::clamp(
          position,
          0.0f,
          max_compression_);

  buffer_acc_(foot) = acceleration;
  buffer_vel_(foot) = velocity;
  buffer_pos_(foot) = position;

  // Release once the predictive compression pulse has decayed.
  const bool settled =
      std::abs(compression_velocity) <
          0.25f * impact_velocity_threshold_ &&
      position <
          0.05f * max_compression_;

  if (settled) {
    buffer_active_[foot] = false;
    buffer_pos_(foot) = 0.0f;
    buffer_vel_(foot) = 0.0f;
    buffer_acc_(foot) = 0.0f;
  }
}

AmpBufferPolicy::VectorT AmpBufferPolicy::ApplySelfBuffer(
    const VectorT& policy_target,
    const VectorT& joint_pos,
    const VectorT& joint_vel,
    float dt) {
  VectorT output = policy_target;

  if (!buffer_enabled_ ||
      joint_pos.size() != static_cast<int>(action_size_) ||
      joint_vel.size() != static_cast<int>(action_size_)) {
    return output;
  }

  UpdateBufferFoot(
      0,
      joint_pos,
      joint_vel,
      dt);

  UpdateBufferFoot(
      1,
      joint_pos,
      joint_vel,
      dt);

  // ------------------------------------------------------------
  // Fixed leg synergy mapping.
  //
  // This is intentionally the worker-only fallback. It avoids
  // modifying ControllerBase / MuJoCo files, but is not the exact
  // Cartesian Jacobian mapping used by Isaac Lab.
  //
  // Compression ratio:
  //
  //   r = x_buffer / x_max
  //
  // Joint correction:
  //
  //   hip_pitch   += 0.25 * max_dq * r
  //   knee        += 1.00 * max_dq * r
  //   ankle_pitch += 0.25 * max_dq * r
  // ------------------------------------------------------------
  for (int foot = 0; foot < 2; ++foot) {
    if (!buffer_active_[foot]) {
      continue;
    }

    const float ratio =
        std::clamp(
            buffer_pos_(foot) /
                std::max(
                    max_compression_,
                    1.0e-6f),
            0.0f,
            1.0f);

    const float knee_dq =
        max_joint_correction_ * ratio;

    const float hip_dq =
        0.25f * knee_dq;

    const float ankle_dq =
        0.25f * knee_dq;

    const int hip_id =
        (foot == 0) ? l_hip_p_id_ : r_hip_p_id_;
    const int knee_id =
        (foot == 0) ? l_knee_id_ : r_knee_id_;
    const int ankle_id =
        (foot == 0) ? l_ankle_p_id_ : r_ankle_p_id_;

    if (hip_id >= 0 && hip_id < output.size()) {
      output(hip_id) += hip_dq;
    }

    if (knee_id >= 0 && knee_id < output.size()) {
      output(knee_id) += knee_dq;
    }

    if (ankle_id >= 0 && ankle_id < output.size()) {
      output(ankle_id) += ankle_dq;
    }
  }

  // Safety clamp around the policy target.
  for (size_t i = 0; i < action_size_; ++i) {
    const float diff =
        output(static_cast<int>(i)) -
        policy_target(static_cast<int>(i));

    const float clamped_diff =
        std::clamp(
            diff,
            -max_joint_correction_,
            max_joint_correction_);

    output(static_cast<int>(i)) =
        policy_target(static_cast<int>(i)) +
        clamped_diff;
  }

  return output;
}

void AmpBufferPolicy::CreateLog(YAML::Node const &config) {
  auto now = std::chrono::system_clock::now();
  std::time_t now_time = std::chrono::system_clock::to_time_t(now);
  std::tm *now_tm = std::localtime(&now_time);
  std::stringstream ss;
  ss << std::put_time(now_tm, "%Y-%m-%d-%H-%M-%S");
  std::string current_time = ss.str();

  std::string log_dir = config["log_dir"].as<std::string>();
  std::filesystem::path config_file_path(log_dir);
  if (config_file_path.is_relative()) {
    config_file_path = canonical(config_file_path);
  }

  if (!exists(config_file_path)) {
    create_directories(config_file_path);
  }

  std::string logger_file = config_file_path.string() + "/" + current_time +
                            "_amp_" + log_name_ + ".csv";

  // Get headers
  std::vector<std::string> headers;

  headers.push_back("clock_sin");
  headers.push_back("clock_cos");
  headers.push_back("command_vel_x");
  headers.push_back("command_vel_y");
  headers.push_back("command_vel_w");
  for (size_t i = 0; i < action_size_; ++i) {
    headers.push_back("joint_pos_" + std::to_string(i));
  }
  for (size_t i = 0; i < action_size_; ++i) {
    headers.push_back("joint_vel_" + std::to_string(i));
  }
  for (size_t i = 0; i < action_size_; ++i) {
    headers.push_back("last_action_" + std::to_string(i));
  }
  headers.push_back("ang_vel_x");
  headers.push_back("ang_vel_y");
  headers.push_back("ang_vel_z");
  headers.push_back("prog_gravity_x");
  headers.push_back("prog_gravity_y");
  headers.push_back("prog_gravity_z");
  headers.push_back("inference_time_ms");

  csv_logger_ = std::make_shared<CsvLogger>(logger_file, headers);
}

void AmpBufferPolicy::WriteLog(RobotObservation<float> const &obs_pack) {
  std::vector<CsvLogger::Number> datas;

  double gait_time_value = 2 * M_PI * current_gait_time_ / cycle_time_;

  datas.push_back(std::sin(gait_time_value + this->phase_offset_left_));
  datas.push_back(std::cos(gait_time_value + this->phase_offset_right_));

  for (size_t i = 0; i < 3; ++i) {
    datas.push_back(obs_pack.command(i));
  }
  for (size_t i = 0; i < action_size_; ++i) {
    datas.push_back(obs_pack.joint_pos(i));
  }
  for (size_t i = 0; i < action_size_; ++i) {
    datas.push_back(obs_pack.joint_vel(i));
  }
  for (size_t i = 0; i < action_size_; ++i) {
    datas.push_back(last_action_(i));
  }
  for (size_t i = 0; i < 3; ++i) {
    datas.push_back(obs_pack.ang_vel(i));
  }
  for (size_t i = 0; i < 3; ++i) {
    datas.push_back(obs_pack.proj_gravity(i));
  }
  datas.push_back(inference_time_);

  csv_logger_->Write(datas);
}

}  // namespace ovinf
