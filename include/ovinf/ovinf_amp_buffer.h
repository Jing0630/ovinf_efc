/**
 * @file ovinf_amp_buffer.h
 * @brief AMP policy worker with predictive self-buffer for MuJoCo sim2sim.
 *
 * The policy network and observation definition are kept identical to AmpPolicy.
 * Self-buffer is applied only to the execution target after policy inference.
 */
#ifndef OVINF_AMP_BUFFER_H
#define OVINF_AMP_BUFFER_H

#include <yaml-cpp/yaml.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <array>
#include <atomic>
#include <chrono>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "atomicops.h"
#include "ovinf.hpp"
#include "readerwriterqueue.h"
#include "utils/csv_logger.hpp"
#include "utils/history_buffer.hpp"
#include "utils/realtime_setting.h"

namespace ovinf {

class AmpBufferPolicy : public BasePolicy<float> {
  using MatrixT = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic>;
  using VectorT = Eigen::Matrix<float, Eigen::Dynamic, 1>;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

 public:
  AmpBufferPolicy() = delete;
  ~AmpBufferPolicy();

  explicit AmpBufferPolicy(const YAML::Node& config);

  virtual bool WarmUp(RobotObservation<float> const& obs_pack) final;
  virtual bool InferUnsync(RobotObservation<float> const& obs_pack) final;
  virtual std::optional<VectorT> GetResult(const size_t timeout = 100) final;
  virtual void PrintInfo() final;

 private:
  void WorkerThread();
  void CreateLog(YAML::Node const& config);
  void WriteLog(RobotObservation<float> const& obs_pack);

  // Predictive self-buffer. This worker-only version does not require
  // changes to the rest of the MuJoCo controller stack.
  VectorT ApplySelfBuffer(
      const VectorT& policy_target,
      const VectorT& joint_pos,
      const VectorT& joint_vel,
      float dt);

  void ResetBuffer();
  void UpdateBufferFoot(
      int foot,
      const VectorT& joint_pos,
      const VectorT& joint_vel,
      float dt);

  float ReadCfgFloat(
      const YAML::Node& node,
      const char* key,
      float default_value) const;

 private:
  // Threading
  std::atomic<bool> inference_done_{false};
  std::atomic<bool> exiting_{false};
  std::thread worker_thread_;

  // OpenVINO inference
  ov::CompiledModel compiled_model_;
  ov::InferRequest infer_request_;
  ov::Output<const ov::Node> input_info_;

  // Infer data
  std::map<std::string, size_t> joint_names_;
  float cycle_time_;
  float phase_offset_left_;
  float phase_offset_right_;
  float stand_threshold_;
  VectorT joint_default_position_;

  size_t single_obs_size_;
  size_t obs_buffer_size_;
  size_t action_size_;

  float action_scale_;
  float obs_scale_ang_vel_;
  float obs_scale_lin_vel_;
  float obs_scale_command_;
  float obs_scale_dof_pos_;
  float obs_scale_dof_vel_;
  float obs_scale_proj_gravity_;
  float clip_action_;

  // Policy / observation buffers
  moodycamel::ReaderWriterQueue<VectorT> input_queue_;
  std::shared_ptr<HistoryBuffer<float>> obs_buffer_;
  VectorT last_action_;
  VectorT latest_target_;

  // Latest observation state used by the worker for the buffer.
  VectorT latest_joint_pos_;
  VectorT latest_joint_vel_;
  float latest_command_norm_ = 0.0f;
  mutable std::mutex latest_obs_mutex_;

  // ------------------------------------------------------------------
  // Self-buffer parameters.
  //
  // These are intentionally few. K and D are derived automatically:
  //
  //   omega_n = 4 / response_time
  //   K       = M * omega_n^2
  //   D       = 2 * zeta * sqrt(M*K)
  //
  // Since this worker cannot access ContactSensor/Jacobian directly,
  // the trigger is a predictive leg-compression velocity proxy.
  // ------------------------------------------------------------------
  bool buffer_enabled_ = true;
  float virtual_mass_ = 5.0f;
  float buffer_response_time_ = 0.12f;
  float damping_ratio_ = 1.0f;
  float impact_stiffness_scale_ = 0.35f;
  float max_compression_ = 0.06f;
  float max_joint_correction_ = 0.20f;

  // Minimal additional trigger parameter. Kept conservative by default.
  float impact_velocity_threshold_ = 1.0f;

  // Internal derived parameters.
  float buffer_stiffness_ = 0.0f;
  float buffer_damping_ = 0.0f;

  // Joint mapping in policy action ordering.
  int l_hip_p_id_ = -1;
  int l_knee_id_ = -1;
  int l_ankle_p_id_ = -1;
  int r_hip_p_id_ = -1;
  int r_knee_id_ = -1;
  int r_ankle_p_id_ = -1;

  // Buffer state: positive compression, internally stored as meters.
  VectorT buffer_pos_;
  VectorT buffer_vel_;
  VectorT buffer_acc_;
  std::array<bool, 2> buffer_active_{{false, false}};

  // Clock
  bool gait_start_ = false;
  std::chrono::steady_clock::time_point gait_start_time_;
  double current_gait_time_ = 0.0;
  std::chrono::high_resolution_clock::time_point infer_start_time_;
  std::chrono::high_resolution_clock::time_point infer_end_time_;

  // Logger
  bool log_flag_ = false;
  CsvLogger::Ptr csv_logger_;
  std::string log_name_;
  float inference_time_ = 0.0f;

  // Realtime
  size_t stick_to_core_ = 0;
  bool use_absolute_clock_ = true;
  float control_period_ = 0.01f;
};

}  // namespace ovinf

#endif  // OVINF_AMP_BUFFER_H
