/**
 * OKVIS2-X - Open Keyframe-based Visual-Inertial SLAM Configurable with Dense 
 * Depth or LiDAR, and GNSS
 *
 * Copyright (c) 2015, Autonomous Systems Lab / ETH Zurich
 * Copyright (c) 2020, Smart Robotics Lab / Imperial College London
 * Copyright (c) 2025, Mobile Robotics Lab / Technical University of Munich 
 * and ETH Zurich
 *
 * SPDX-License-Identifier: BSD-3-Clause, see LICENESE file for details
 */

/**
 * @file RealsenseRgbd.cpp
 * @brief Source file for the Realsense Rgbd class.
 * @author Simon Schaefer
 */

#include <okvis/RealsenseRgbd.hpp>

#include <chrono>
#include <cmath>
#include <thread>

namespace okvis {

RealsenseRgbd::RealsenseRgbd(okvis::Realsense::SensorType sensorType, bool enableRgb, 
                             bool alignDepthToRgb, double emitterPower, float rgbExposure,
                             float irExposure)
  : Realsense(sensorType, enableRgb, rgbExposure), alignDepthToRgb_(alignDepthToRgb), 
    emitterPower_(emitterPower), irExposure_(irExposure) {
  OKVIS_ASSERT_TRUE(Exception, sensorType == okvis::Realsense::SensorType::D455,
                    "Depth channel not supported")
}

void RealsenseRgbd::processFrame(const rs2::frame &frame) {
  if(!streaming_) {
    return; // be sure the emitter stuff is set up first
  }
  if(!checkFrameAndUpdate(frame)) {
    return;
  }

  if(const auto &fs = frame.as<rs2::frameset>()) {
    // outputs
    bool call = false;
    std::map<size_t,cv::Mat> outFrame;
    std::map<size_t,cv::Mat> outDepthFrame;
    Time timestamp;
    
    // sometimes in the beginning, the realsense driver will get duplicate frames...
    static unsigned long long lastFrameTimeMs = 0;
    const unsigned long long  frameTimeMs = fs.get_frame_number();
    if(frameTimeMs <= lastFrameTimeMs) {
      LOG(WARNING)<< "RealSense duplicate frame time -- skip: " << frameTimeMs << " <= " << lastFrameTimeMs;
      return;
    }
    lastFrameTimeMs = frameTimeMs;
    
    // Process IR frames
    const auto ir0 = fs.get_infrared_frame(1);
    const auto ir1 = fs.get_infrared_frame(2);
    bool emitter_on = false;
    if(ir0 && ir1 && imuStreamStarted_) {
    
      // unfortunately, we cannot do the following, as it resets the on-off option and won't turn on
      // fast enough...
      /*if (ir0.supports_frame_metadata(RS2_FRAME_METADATA_ACTUAL_EXPOSURE)) {
        auto exposure = ir0.get_frame_metadata(RS2_FRAME_METADATA_ACTUAL_EXPOSURE);
        const float laser_power = 640000.0f/float(exposure);
        rs2::device selected_device = profile_.get_device();
        auto depth_sensor = selected_device.first<rs2::depth_sensor>();
        depth_sensor.set_option(RS2_OPTION_LASER_POWER, laser_power);
        depth_sensor.set_option(RS2_OPTION_EMITTER_ON_OFF, 1.f);
      }*/

      // Status of the emitter
      const bool supports_md_0 = ir0.supports_frame_metadata(RS2_FRAME_METADATA_FRAME_EMITTER_MODE);
      const bool supports_md_1 = ir1.supports_frame_metadata(RS2_FRAME_METADATA_FRAME_EMITTER_MODE);
      if(supportsMetadata_ && (!supports_md_0 || !supports_md_1)) {
        LOG(WARNING)<< "reading the emitter mode is not supported, turning off emitter";
        std::lock_guard<std::mutex> lock(irSettingsMutex_);
        rs2::device selected_device = profile_.get_device();
        auto depth_sensor = selected_device.first<rs2::depth_sensor>();
        depth_sensor.set_option(RS2_OPTION_EMITTER_ON_OFF, 0.f);
        depth_sensor.set_option(RS2_OPTION_EMITTER_ENABLED, 0.f);
        depth_sensor.set_option(RS2_OPTION_LASER_POWER, 0.f);
        supportsMetadata_ = false;
        return;
      }
      rs2_metadata_type emitter_status_0 = 0;
      rs2_metadata_type emitter_status_1 = 0;
      if(supportsMetadata_) {
        emitter_status_0 = ir0.get_frame_metadata(RS2_FRAME_METADATA_FRAME_EMITTER_MODE);
        emitter_status_1 = ir1.get_frame_metadata(RS2_FRAME_METADATA_FRAME_EMITTER_MODE);
        emitter_on = (emitter_status_0!=0 && emitter_status_1!=0);
      }

      // Process IR or RGB frames, depending on the emitter status and frame number.
      // todo:  RS2_FRAME_METADATA_SENSOR_TIMESTAMP does not work for global time???
      if (supportsMetadata_ && !emitter_on) {
        if(processIr_(fs, outFrame, timestamp)) {
          call = true;
        }
      }
    }
    
    // Process colour
    if(fs.get_color_frame() && imuStreamStarted_) {
      if(processRgb_(fs, outFrame, timestamp)) {
        call = true;
      }
    }

    // Process depth frame.
    const auto depth = fs.get_depth_frame();
    if(depth && imuStreamStarted_) {
      if(emitter_on && supportsMetadata_) {
        if(processDepth_(fs, outDepthFrame, timestamp)) {
          call = true;
        }
      }
    }

    // callback!
    if(call) {
      imageReceivedCounter_++;
      // startup frames are always bad.
      if(imageReceivedCounter_ > 15) {
        for (auto &imagesCallback : imagesCallbacks_) {
          imagesCallback(timestamp, outFrame, outDepthFrame);
        }
      }
    }
  }

  // Otherwise the frame is a motion frame. Collect and process the IMU data.
  bool imu_valid = processImu_(frame);
  if(!imuStreamStarted_ && imu_valid) {
    imuStreamStarted_ = true;
  }
}

bool RealsenseRgbd::processDepth_(const rs2::frameset &frame, std::map<size_t, cv::Mat> & outFrame,
                                  Time & timestamp) {
  const auto depth_frame = frame.get_depth_frame();  // implicitly assumes that fs is not None
  if (!depth_frame)
    return false;

  computeTimeStampFromFrame_(frame, RS2_FRAME_METADATA_SENSOR_TIMESTAMP, timestamp);

  // todo: RS2_FRAME_METADATA_SENSOR_TIMESTAMP

  if(alignDepthToRgb_) {
    // depth frame aligned to the RGB frame idx 2
    rs2::align align_to_color(RS2_STREAM_COLOR);
    const auto aligned_frameset = align_to_color.process(frame);
    const auto depth_frame_aligned = aligned_frameset.get_depth_frame();

    // Convert to OpenCV Mat
    auto depth_frame_aligned_mat = frame2Mat(
          depth_frame_aligned, rgbSize_.width, rgbSize_.height, CV_16UC1).clone();
    depth_frame_aligned_mat.convertTo(depth_frame_aligned_mat, CV_32F);
    outFrame[2] = depth_frame_aligned_mat * depth_scale_; // now in m
  } else {
    // leave aligned with IR frame idx 0
    auto depth_mat = frame2Mat(depth_frame, 640, 480, CV_16UC1).clone();
    depth_mat.convertTo(depth_mat, CV_32F);
    outFrame[0] = depth_mat * depth_scale_;  // now in m
  }

  return true;
}

bool RealsenseRgbd::applyIrExposureSettingsLocked_(rs2::depth_sensor& depthSensor,
                                                   std::string& error) {
  error.clear();
  try {
    // Pause alternating emitter mode while changing the sensor controls. The
    // D455 firmware can reject exposure writes while alternation is active.
    depthSensor.set_option(RS2_OPTION_EMITTER_ON_OFF, 0.0f);

    if(irAutoExposure_) {
      depthSensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 1.0f);
      depthSensor.set_option(RS2_OPTION_EMITTER_ON_OFF, 1.0f);
      return true;
    }

    depthSensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 0.0f);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for(int attempt = 1; attempt <= 5; ++attempt) {
      try {
        depthSensor.set_option(RS2_OPTION_EXPOSURE, irExposure_);
        depthSensor.set_option(RS2_OPTION_GAIN, irGain_);
        depthSensor.set_option(RS2_OPTION_EMITTER_ON_OFF, 1.0f);
        return true;
      } catch(const rs2::error& optionError) {
        if(attempt == 5) {
          error = optionError.what();
        } else {
          LOG(WARNING) << "Could not set IR exposure (attempt " << attempt
                       << "/5): " << optionError.what() << ". Retrying.";
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
      }
    }
  } catch(const rs2::error& optionError) {
    error = optionError.what();
  }

  // Keep the stream usable if a runtime manual setting is rejected. The
  // caller records auto-exposure as the active mode after this fallback.
  try {
    depthSensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 1.0f);
    depthSensor.set_option(RS2_OPTION_EMITTER_ON_OFF, 1.0f);
  } catch(const rs2::error& fallbackError) {
    if(error.empty()) {
      error = fallbackError.what();
    } else {
      error += "; auto-exposure fallback failed: ";
      error += fallbackError.what();
    }
  }
  return false;
}

bool RealsenseRgbd::setIrExposureSettings(bool autoExposure, float exposure,
                                          float gain, std::string* error) {
  if(!std::isfinite(exposure) || exposure <= 0.0f) {
    if(error) {
      *error = "IR exposure must be finite and greater than zero";
    }
    return false;
  }
  if(!std::isfinite(gain) || gain < 0.0f) {
    if(error) {
      *error = "IR gain must be finite and non-negative";
    }
    return false;
  }

  std::lock_guard<std::mutex> lock(irSettingsMutex_);
  irAutoExposure_ = autoExposure;
  irExposure_ = exposure;
  irGain_ = gain;

  if(!streaming_) {
    if(error) {
      error->clear();
    }
    return true;
  }

  try {
    auto depthSensor = profile_.get_device().first<rs2::depth_sensor>();
    std::string applyError;
    if(applyIrExposureSettingsLocked_(depthSensor, applyError)) {
      if(error) {
        error->clear();
      }
      return true;
    }

    // applyIrExposureSettingsLocked_ falls back to auto-exposure after a
    // failed manual update, so keep the cached mode consistent with hardware.
    irAutoExposure_ = true;
    if(error) {
      *error = applyError;
    }
    return false;
  } catch(const rs2::error& deviceError) {
    if(error) {
      *error = deviceError.what();
    }
    return false;
  }
}

RealsenseRgbd::IrExposureSettings RealsenseRgbd::irExposureSettings() const {
  std::lock_guard<std::mutex> lock(irSettingsMutex_);
  return {irAutoExposure_, irExposure_, irGain_};
}

bool RealsenseRgbd::startStreaming() {
  bool success = startStreaming_(irSize_, 30, rgbSize_, 15);
  cfg_.enable_stream(RS2_STREAM_DEPTH, irSize_.width, irSize_.height, RS2_FORMAT_ANY, 30);
  profile_ = pipe_.start(cfg_, std::bind(&Realsense::processFrame, this, std::placeholders::_1));

  rs2::device selected_device = profile_.get_device();
  auto depth_sensor = selected_device.first<rs2::depth_sensor>();
  // Set maximum laser power [0, 360].
  depth_sensor.set_option(RS2_OPTION_EMITTER_ON_OFF, 0.f);
  depth_sensor.set_option(RS2_OPTION_LASER_POWER, emitterPower_);
  // Enable the emitter
  depth_sensor.set_option(RS2_OPTION_EMITTER_ENABLED, 1.f);

  {
    std::lock_guard<std::mutex> lock(irSettingsMutex_);
    std::string exposureError;
    if(!applyIrExposureSettingsLocked_(depth_sensor, exposureError)) {
      irAutoExposure_ = true;
      LOG(ERROR) << "Could not configure IR exposure; using auto-exposure fallback: "
                 << exposureError;
    }
  }
  // Enable global timestamps, shared across the sensors.
  selected_device.first<rs2::depth_sensor>().set_option(RS2_OPTION_GLOBAL_TIME_ENABLED, true);
  selected_device.first<rs2::motion_sensor>().set_option(RS2_OPTION_GLOBAL_TIME_ENABLED, true);
  selected_device.first<rs2::color_sensor>().set_option(RS2_OPTION_GLOBAL_TIME_ENABLED, true);

  // set RGB exposure
  rs2::color_sensor rgb_sensor = selected_device.first<rs2::color_sensor>();
  if(rgbExposure_ > 0.0){
    rgb_sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 0);
    rgb_sensor.set_option(RS2_OPTION_EXPOSURE, rgbExposure_);
    rgb_sensor.set_option(RS2_OPTION_WHITE_BALANCE, 4500);
    rgb_sensor.set_option(RS2_OPTION_BACKLIGHT_COMPENSATION, false);
  } else {
    rgb_sensor.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 1.0f);
  }

  // Make sure depth scale is initialised properly.
  depth_scale_ = selected_device.first<rs2::depth_sensor>().get_depth_scale();

  streaming_ = true;
  return success;
}

}
