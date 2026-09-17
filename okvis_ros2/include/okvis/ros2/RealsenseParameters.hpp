/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense
 * Depth or LiDAR, and GNSS
 *
 * SPDX-License-Identifier: BSD-3-Clause, see LICENSE file for details.
 */

#ifndef INCLUDE_OKVIS_ROS2_REALSENSE_PARAMETERS_HPP_
#define INCLUDE_OKVIS_ROS2_REALSENSE_PARAMETERS_HPP_

#include <memory>
#include <string>
#include <vector>

#include <rcl_interfaces/msg/set_parameters_result.hpp>
#include <rclcpp/rclcpp.hpp>

#include <okvis/RealsenseRgbd.hpp>

namespace okvis {
namespace ros2 {

/**
 * @brief Register runtime parameters for D455 IR exposure control.
 *
 * The parameters are declared by the executable because the executable owns
 * the node. This helper only installs the callback that applies updates to a
 * running RGB-D RealSense sensor.
 */
inline rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr
registerRealsenseIrExposureParameters(const std::shared_ptr<rclcpp::Node>& node,
                                      RealsenseRgbd* sensor) {
  return node->add_on_set_parameters_callback(
      [sensor](const std::vector<rclcpp::Parameter>& parameters) {
        rcl_interfaces::msg::SetParametersResult result;
        result.successful = true;

        if(sensor == nullptr) {
          return result;
        }

        const auto current = sensor->irExposureSettings();
        bool autoExposure = current.autoExposure;
        float exposure = current.exposure;
        float gain = current.gain;
        bool changed = false;

        for(const auto& parameter : parameters) {
          const auto& name = parameter.get_name();
          if(name == "realsense_ir_auto_exposure") {
            if(parameter.get_type() != rclcpp::ParameterType::PARAMETER_BOOL) {
              result.successful = false;
              result.reason = "realsense_ir_auto_exposure must be boolean";
              return result;
            }
            autoExposure = parameter.as_bool();
            changed = true;
          } else if(name == "realsense_ir_exposure") {
            if(parameter.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE) {
              result.successful = false;
              result.reason = "realsense_ir_exposure must be a number";
              return result;
            }
            exposure = static_cast<float>(parameter.as_double());
            changed = true;
          } else if(name == "realsense_ir_gain") {
            if(parameter.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE) {
              result.successful = false;
              result.reason = "realsense_ir_gain must be a number";
              return result;
            }
            gain = static_cast<float>(parameter.as_double());
            changed = true;
          }
        }

        if(!changed) {
          return result;
        }

        std::string error;
        if(!sensor->setIrExposureSettings(autoExposure, exposure, gain, &error)) {
          result.successful = false;
          result.reason = error.empty() ? "RealSense rejected the IR exposure settings" : error;
        }
        return result;
      });
}

}  // namespace ros2
}  // namespace okvis

#endif  // INCLUDE_OKVIS_ROS2_REALSENSE_PARAMETERS_HPP_
