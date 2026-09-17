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
 * @file okvis2x_node_subscriber.cpp
 * @brief This file includes the ROS node implementation -- subscribe to sensor topics.
 * @author Stefan Leutenegger
 * @author Andreas Forster
 * @author Jaehyung Jung
 */

#include <functional>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <iostream>
#include <signal.h>
#include <stdlib.h>

#include <glog/logging.h>

#ifdef SRL_NAV_USE_REALSENSE
  #include <okvis/Realsense.hpp>
  #include <okvis/RealsenseRgbd.hpp>
  #include <okvis/ros2/RePublisher.hpp>
#else
  #include <okvis/ros2/Subscriber.hpp>
#endif
#include <okvis/ros2/Publisher.hpp>
#include <okvis/ros2/RealsenseParameters.hpp>
#include <okvis/ThreadedSlam.hpp>
#include <okvis/DatasetWriter.hpp>
#include <okvis/ViParametersReader.hpp>
#include <okvis/SubmappingInterface.hpp>
#include <okvis/Processor.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#if defined(OKVIS_STEREO_NETWORK_PROCESSOR) || defined(OKVIS_DFUSION_NETWORK_PROCESSOR)
  #if defined(OKVIS_STEREO_NETWORK_PROCESSOR)
    #include <okvis/Stereo2DepthProcessor.hpp>
  #endif
  #if defined(OKVIS_DFUSION_NETWORK_PROCESSOR)
    #include <okvis/DepthFusionProcessor.hpp>
  #endif
#elif defined(OKVIS_LANGUAGE_NETWORK_PROCESSOR)
  #include <okvis/VisionLanguageProcessor.hpp>
  #include <language_feature_msgs/msg/tensor.hpp>
  #include <language_feature_msgs/srv/find_object_locations_by_embedding.hpp>
#else
  #error "One of (OKVIS_STEREO_NETWORK_PROCESSOR || OKVIS_DFUSION_NETWORK_PROCESSOR) / OKVIS_LANGUAGE_NETWORK_PROCESSOR must be defined"
#endif

#include <std_srvs/srv/set_bool.hpp>
#include <tf2/exceptions.h>
#include <tf2/time.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>


std::atomic_bool shtdown; ///< Shutdown requested?

/// \brief Main
/// \param argc argc.
/// \param argv argv.
int main(int argc, char **argv) {

  google::InitGoogleLogging(argv[0]);
  FLAGS_stderrthreshold = 0;  // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 1;

  // ros2 setup
  rclcpp::init(argc, argv);

  // set up the node
  std::shared_ptr<rclcpp::Node> node = rclcpp::Node::make_shared("okvis_node_subscriber");
  
  // Setting up paramaters
  std::string configFilename("");
  std::string seConfigFilename("");

  node->declare_parameter("config_filename", "");
  node->declare_parameter("se_config_filename", "");
  node->declare_parameter("imu_propagated_state_publishing_rate", 0.0);
  node->declare_parameter("mesh_cutoff_z", std::numeric_limits<float>::max());
  node->declare_parameter("save_submap_meshes", false);
  node->declare_parameter("csv_path", "/tmp/");

  node->get_parameter("config_filename", configFilename);
  if (configFilename.compare("")==0){
    LOG(ERROR) << "ros parameter 'config_filename' not set";
    return EXIT_FAILURE;
  }
  node->get_parameter("se_config_filename", seConfigFilename);
  if (seConfigFilename.compare("")==0){
    LOG(ERROR) << "ros parameter 'se_config_filename' not set";
    return EXIT_FAILURE;
  }
  double imu_propagated_state_publishing_rate = 0.0;
  node->get_parameter("imu_propagated_state_publishing_rate", imu_propagated_state_publishing_rate);


  bool save_meshes = false;
  if(!node->get_parameter("save_submap_meshes", save_meshes)){
    LOG(WARNING) << "save_submap_meshes not defined. Will not save submap meshes.";
  }
  std::string csv_path = "/tmp/";
  if(!node->get_parameter("csv_path", csv_path)){
    LOG(INFO) << "csv_path not defined. Will save trajectory to /tmp/.";
  }

  // publisher
  auto threadedOdometryPublisher = std::make_shared<okvis::ThreadedPublisher>(node);
  auto threadedImagePublisher = std::make_shared<okvis::ThreadedPublisher>(node);
  auto threadedPublisher = std::make_shared<okvis::ThreadedPublisher>(node);
  okvis::Publisher publisher(
    node,
    threadedOdometryPublisher,
    threadedImagePublisher,
    threadedPublisher);
    
  // Check for mesh cutoff
  double mesh_cutoff_z = std::numeric_limits<float>::max();
  if(node->get_parameter("mesh_cutoff_z", mesh_cutoff_z)){
    publisher.setMeshCutoffZ(mesh_cutoff_z);
  }

  // construct OKVIS side
  okvis::ViParametersReader viParametersReader(configFilename);
  okvis::ViParameters parameters;
  viParametersReader.getParameters(parameters);

  // Read supereight2 config file.
  se::SubMapConfig submapConfig(seConfigFilename);
  okvis::SupereightMapType::Config  mapConfig;
  mapConfig.readYaml(seConfigFilename);
  okvis::SupereightMapType::DataConfigType dataConfig;
  dataConfig.readYaml(seConfigFilename);

  // also check DBoW2 vocabulary
  boost::filesystem::path executable(argv[0]);
  std::string dBowVocDir = executable.remove_filename().string() + "/../../share/okvis/resources/";
  std::ifstream infile(dBowVocDir+"/small_voc.yml.gz");
  if(!infile.good()) {
    LOG(ERROR)<<"DBoW2 vocabulary " << dBowVocDir << "/small_voc.yml.gz not found.";
    return EXIT_FAILURE;
  }

  // Setereo or depth fusion or vision-language fusion
  okvis::DeepLearningProcessor* dlProcessor;
  #if defined(OKVIS_STEREO_NETWORK_PROCESSOR)
    dlProcessor = new okvis::Stereo2DepthProcessor(parameters, dBowVocDir);
  #elif defined(OKVIS_DFUSION_NETWORK_PROCESSOR)
    dlProcessor = new okvis::DepthFusionProcessor(parameters, dBowVocDir);
  #elif defined(OKVIS_LANGUAGE_NETWORK_PROCESSOR)
    dlProcessor = new okvis::VLProcessor(parameters, dBowVocDir);
  #endif
  
  okvis::Processor processor(
    parameters, 
    dlProcessor,
    dBowVocDir,
    mapConfig, 
    dataConfig, 
    submapConfig
  );
  processor.setBlocking(false);
  processor.setT_BS(parameters.imu.T_BS);

  #ifdef SRL_NAV_USE_REALSENSE

    // Read Exposure settings and emitter power from launch file
    float rs_rgb_exposure = 0.0f;
    node->declare_parameter("realsense_rgb_exposure", 0.0f);
    if(!node->get_parameter("realsense_rgb_exposure", rs_rgb_exposure)) {
      LOG(WARNING) << "Realsense RGB Exposure not specified. Set to a default of " << std::to_string(rs_rgb_exposure) << " [ms].";
    } else {
      LOG(INFO) << "Realsense RGB Exposure set to " << std::to_string(rs_rgb_exposure) << " [ms]";
    }

    float rs_ir_exposure = 200.0f;
    node->declare_parameter("realsense_ir_exposure", 200.0f);
    if(!node->get_parameter("realsense_ir_exposure", rs_ir_exposure)) {
      LOG(WARNING) << "Realsense IR Exposure not specified. Set to a default of "
                   << std::to_string(rs_ir_exposure) << " [us].";
    } else {
      LOG(INFO) << "Realsense IR Exposure set to " << std::to_string(rs_ir_exposure) << " [us]";
    }

    bool rs_ir_auto_exposure = false;
    node->declare_parameter("realsense_ir_auto_exposure", false);
    node->get_parameter("realsense_ir_auto_exposure", rs_ir_auto_exposure);

    float rs_ir_gain = 16.0f;
    node->declare_parameter("realsense_ir_gain", 16.0f);
    node->get_parameter("realsense_ir_gain", rs_ir_gain);

    float rs_emitter_power = 360.0f;
    node->declare_parameter("realsense_emitter_power", 360.0f);
    if(!node->get_parameter("realsense_emitter_power", rs_emitter_power)) {
      LOG(WARNING) << "Realsense Emitter Power not specified. Set to a default of " << std::to_string(rs_emitter_power);
    } else {
      LOG(INFO) << "Realsense Emitter Power set to " << std::to_string(rs_emitter_power);
    }

    bool republish_images = true;
    node->declare_parameter("republish_images", true);
    if(!node->get_parameter("republish_images", republish_images)) {
      LOG(INFO) << "Republishing not specified. Will republish images.";
    }

    // determine RGB/Depth modes
    bool rgb = false;
    bool depth = false;
    bool alignDepthToRgb = false;
    if(parameters.nCameraSystem.numCameras() == 3) {
      if(parameters.nCameraSystem.cameraType(2).isColour) {
        rgb = true;
      }
    }
    if(parameters.nCameraSystem.isDepthCamera(0)) {
      depth = true;
      alignDepthToRgb = false;
    } else if (parameters.nCameraSystem.numCameras() == 3
               && parameters.nCameraSystem.isDepthCamera(2)) {
      depth = true;
      alignDepthToRgb = true;
    }

    // realsense sensor
    std::unique_ptr<okvis::Realsense> realsense;
    okvis::RealsenseRgbd* realsenseRgbd = nullptr;
    std::shared_ptr<rclcpp::node_interfaces::OnSetParametersCallbackHandle>
        realsenseIrParameterCallback;
    #if defined(OKVIS_STEREO_NETWORK_PROCESSOR) || defined(OKVIS_DFUSION_NETWORK_PROCESSOR)
      realsense.reset(new okvis::Realsense(okvis::Realsense::SensorType::D455, rgb, rs_rgb_exposure));
      realsense->setIrSize(parameters.nCameraSystem.cameraGeometry(0)->imageWidth(),
                             parameters.nCameraSystem.cameraGeometry(0)->imageHeight());
      if(depth) {
        LOG(WARNING) << "Specified Depth Camera. but currently not supported with stereo or depth fusion network";
      }
      if(rgb) {
        realsense->setRgbSize(parameters.nCameraSystem.cameraGeometry(2)->imageWidth(),
                              parameters.nCameraSystem.cameraGeometry(2)->imageHeight());
        LOG(INFO) << "RGB camera enabled";
      }
    #else
      auto rgbd = std::make_unique<okvis::RealsenseRgbd>(
          okvis::Realsense::SensorType::D455, true, false,
          rs_emitter_power, rs_rgb_exposure, rs_ir_exposure);
      realsenseRgbd = rgbd.get();
      realsense = std::move(rgbd);
    #endif
    if(realsenseRgbd != nullptr) {
      std::string irSettingsError;
      if(!realsenseRgbd->setIrExposureSettings(
             rs_ir_auto_exposure, rs_ir_exposure, rs_ir_gain, &irSettingsError)) {
        LOG(ERROR) << "Invalid initial IR exposure settings: " << irSettingsError;
        return EXIT_FAILURE;
      }
      realsenseIrParameterCallback = okvis::ros2::registerRealsenseIrExposureParameters(
          node, realsenseRgbd);
    }
  #else
    // subscriber
    #if defined(OKVIS_LANGUAGE_NETWORK_PROCESSOR)
        std::shared_ptr<okvis::Subscriber> subscriber(new okvis::Subscriber(node, &processor, &publisher, parameters, &processor.se_interface_, true, false));
    #elif defined(OKVIS_STEREO_NETWORK_PROCESSOR) || defined(OKVIS_DFUSION_NETWORK_PROCESSOR)
        std::shared_ptr<okvis::Subscriber> subscriber(new okvis::Subscriber(node, &processor, &publisher, parameters, &processor.se_interface_, false, false));
    #endif
  #endif


  // output publishing
  publisher.setBodyTransform(parameters.imu.T_BS);
  publisher.setOdometryPublishingRate(imu_propagated_state_publishing_rate);
  publisher.setupImageTopics(parameters.nCameraSystem);
  #ifdef OKVIS_STEREO_NETWORK_PROCESSOR
  publisher.setupNetworkTopics("stereo");
  #endif
  #ifdef OKVIS_DFUSION_NETWORK_PROCESSOR
  publisher.setupNetworkTopics("fuse");
  #endif

  #ifdef SRL_NAV_USE_REALSENSE
    bool use_rgb = false;
    for(size_t i = 0; i < parameters.nCameraSystem.numCameras(); i++) {
      if(parameters.nCameraSystem.cameraType(i).isColour) {
        use_rgb = true;
      }
    }
    // re-publishing
    okvis::RePublisher rePublisher(node, parameters, &processor, threadedImagePublisher, threadedPublisher);
    realsense->setImuCallback(
            std::bind(&okvis::Processor::addImuMeasurement, &processor,
                      std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));
    realsense->setImuCallback(
          std::bind(&okvis::Publisher::realtimePredictAndPublish, &publisher,
                    std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));
    realsense->setImuCallback(
          std::bind(&okvis::RePublisher::publishImuMeasurement, &rePublisher,
                    std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));
    realsense->setImagesCallback(
          std::bind(&okvis::RePublisher::addImages, &rePublisher, std::placeholders::_1,
                    std::placeholders::_2, std::placeholders::_3));
    if(republish_images){
      realsense->setImagesCallback(
            std::bind(&okvis::RePublisher::publishImages, &rePublisher, std::placeholders::_1,
                      std::placeholders::_2, std::placeholders::_3));
    }
    std::string depthTopic = "";

    #ifdef OKVIS_LANGUAGE_NETWORK_PROCESSOR
      depthTopic = "depth";
    #endif

    LOG(INFO) << "Depth topic is " << depthTopic;
    if(use_rgb) {
      rePublisher.setTopics("imu0", "cam", "rgb", depthTopic);
    } else {
      rePublisher.setTopics("imu0", "cam", "", depthTopic);
    }
    
  #endif
      

  // Setup processor callbacks
  processor.setOptimizedGraphCallback(
        std::bind(&okvis::Publisher::publishEstimatorUpdate, &publisher,
                  std::placeholders::_1, std::placeholders::_2,
                  std::placeholders::_3, std::placeholders::_4));
  processor.setAlignmentPublishCallback([&](const okvis::Time& timestamp, const okvis::kinematics::Transformation& T_WS,
    const std::vector<Eigen::Vector3f, Eigen::aligned_allocator<Eigen::Vector3f>>& alignPointCloud, bool isMapFrame)
    {publisher.publishAlignmentPointsAsCallback(timestamp, T_WS, alignPointCloud, isMapFrame);}
  );
  processor.setSubmapCallback(std::bind(
    &okvis::Publisher::publishSubmapsAsCallback, 
    &publisher, 
    std::placeholders::_1, std::placeholders::_2, std::placeholders::_3)
  );

  // Setup Language Query Node (if needed)
  #ifdef OKVIS_LANGUAGE_NETWORK_PROCESSOR
      std::string objectQuerySourceFrame = "map";
      node->declare_parameter("object_query_source_frame", objectQuerySourceFrame);
      node->get_parameter("object_query_source_frame", objectQuerySourceFrame);

      auto tfBuffer = std::make_shared<tf2_ros::Buffer>(node->get_clock());
      auto tfListener = std::make_shared<tf2_ros::TransformListener>(*tfBuffer);

      // Also set up query node
      rclcpp::Subscription<language_feature_msgs::msg::Tensor>::SharedPtr subLanuageEmbedding = 
            node->create_subscription<language_feature_msgs::msg::Tensor>("/language_processor/embedding", 1,
                          [&](language_feature_msgs::msg::Tensor::SharedPtr msg){
                              LOG(ERROR) << "Received Text Query: " << msg->query.c_str();
                              // now convert float32[] vector to Tensor
                              Descriptor embedding_vector;
                              for(int i = 0; i < Descriptor::SizeAtCompileTime; i++){
                                embedding_vector[i] = static_cast<float> ((*msg).tensor.at(i));
                              }
                            static_cast<okvis::VLProcessor*> (dlProcessor)->setLanguageEmbedding(embedding_vector);
                            publisher.setTextEmbeddingVector(embedding_vector);
                            publisher.setMeshPublishingMode((*msg).display_mode);
                            
                            // Re-Color Previous Meshes
                            publisher.republishMeshes();
                            processor.se_interface_.setLanguageEmbedding(embedding_vector);
                          });

      using FindObjectLocationsByEmbedding = language_feature_msgs::srv::FindObjectLocationsByEmbedding;
      static std::atomic<uint64_t> objectLocationRequestCounter{0};
      rclcpp::Service<FindObjectLocationsByEmbedding>::SharedPtr findObjectLocationsByEmbedding =
        node->create_service<FindObjectLocationsByEmbedding>(
          "/okvis/find_object_locations_by_embedding",
          [&, tfBuffer, tfListener, objectQuerySourceFrame](
            const std::shared_ptr<FindObjectLocationsByEmbedding::Request> request,
            std::shared_ptr<FindObjectLocationsByEmbedding::Response> response) {

            (void)tfListener;
            response->locations.clear();
            const uint64_t requestId = ++objectLocationRequestCounter;
            const auto requestStart = std::chrono::steady_clock::now();
            const size_t requestedMaxResults = request->max_results == 0 ? 1 : request->max_results;
            const std::string requestedTargetFrame =
              request->target_frame.empty() ? "map" : request->target_frame;

            LOG(INFO) << "[object-location " << requestId << "] Received embedding lookup request: "
                      << "tensor_size=" << request->tensor.size()
                      << ", max_results=" << request->max_results
                      << " (effective " << requestedMaxResults << ")"
                      << ", target_frame='" << requestedTargetFrame
                      << "', source_frame='" << objectQuerySourceFrame << "'";

            if (request->tensor.size() != Descriptor::SizeAtCompileTime) {
              LOG(WARNING) << "[object-location " << requestId
                           << "] Object-location query embedding has size "
                           << request->tensor.size()
                           << ", expected " << Descriptor::SizeAtCompileTime
                           << ". Returning an empty response.";
              const auto totalMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - requestStart).count();
              LOG(INFO) << "[object-location " << requestId << "] Finished request in "
                        << totalMs << " ms; candidates=0, response_locations=0, "
                        << "transformed_or_copied=0, transform_failures=0";
              return;
            }

            const auto embeddingCopyStart = std::chrono::steady_clock::now();
            Descriptor embedding_vector;
            for(int i = 0; i < Descriptor::SizeAtCompileTime; i++){
              embedding_vector[i] = static_cast<float>(request->tensor.at(i));
            }
            const auto embeddingCopyMs = std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - embeddingCopyStart).count();
            LOG(INFO) << "[object-location " << requestId << "] Copied embedding in "
                      << embeddingCopyMs << " ms";

            const auto lookupStart = std::chrono::steady_clock::now();
            LOG(INFO) << "[object-location " << requestId
                      << "] Calling SubmappingInterface::findObjectLocations";
            const auto objectLocations =
              processor.se_interface_.findObjectLocations(embedding_vector, requestedMaxResults);
            const auto lookupMs = std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - lookupStart).count();
            LOG(INFO) << "[object-location " << requestId
                      << "] SubmappingInterface::findObjectLocations returned "
                      << objectLocations.size() << " locations in " << lookupMs << " ms";

            geometry_msgs::msg::TransformStamped sourceToTargetTransform;
            int64_t transformLookupMs = 0;
            if (requestedTargetFrame != objectQuerySourceFrame) {
              const auto transformLookupStart = std::chrono::steady_clock::now();
              try {
                // Object locations are map positions in the OKVIS world frame, not
                // measurements tied to the service callback time. Use one latest
                // transform snapshot for every candidate in this response.
                sourceToTargetTransform = tfBuffer->lookupTransform(
                  requestedTargetFrame, objectQuerySourceFrame, tf2::TimePointZero,
                  tf2::durationFromSec(0.2));
                transformLookupMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - transformLookupStart).count();
                LOG(INFO) << "[object-location " << requestId
                          << "] Looked up latest transform from source_frame='"
                          << objectQuerySourceFrame << "' to target_frame='"
                          << requestedTargetFrame << "' in " << transformLookupMs << " ms";
              } catch (const tf2::TransformException& ex) {
                transformLookupMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - transformLookupStart).count();
                LOG(WARNING) << "[object-location " << requestId
                             << "] Could not look up latest transform from source_frame='"
                             << objectQuerySourceFrame << "' to target_frame='"
                             << requestedTargetFrame << "': " << ex.what()
                             << ". Returning an empty response.";
                const auto totalMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - requestStart).count();
                LOG(INFO) << "[object-location " << requestId << "] Finished request in "
                          << totalMs << " ms; candidates=" << objectLocations.size()
                          << ", response_locations=0, transformed_or_copied=0"
                          << ", transform_lookup_failed=1"
                          << ", transform_lookup_ms=" << transformLookupMs
                          << ", transform_failures=0";
                return;
              }
            }

            size_t transformedLocations = 0;
            size_t transformFailures = 0;
            for (const auto& objectLocation : objectLocations) {
              geometry_msgs::msg::PointStamped pointIn;
              pointIn.header.stamp = builtin_interfaces::msg::Time{};
              pointIn.header.frame_id = objectQuerySourceFrame;
              pointIn.point.x = objectLocation.position_W.x();
              pointIn.point.y = objectLocation.position_W.y();
              pointIn.point.z = objectLocation.position_W.z();

              LOG(INFO) << "[object-location " << requestId << "] Candidate "
                        << response->locations.size() + transformFailures
                        << " in source frame: x=" << pointIn.point.x
                        << ", y=" << pointIn.point.y
                        << ", z=" << pointIn.point.z;

              if (requestedTargetFrame == objectQuerySourceFrame) {
                pointIn.header.frame_id = requestedTargetFrame;
                response->locations.push_back(pointIn);
                transformedLocations++;
                continue;
              }

              try {
                geometry_msgs::msg::PointStamped pointOut;
                tf2::doTransform(pointIn, pointOut, sourceToTargetTransform);
                pointOut.header.frame_id = requestedTargetFrame;
                response->locations.push_back(pointOut);
                transformedLocations++;
              } catch (const tf2::TransformException& ex) {
                transformFailures++;
                LOG(WARNING) << "[object-location " << requestId
                             << "] Could not transform object location from "
                             << objectQuerySourceFrame << " to " << requestedTargetFrame
                             << ": " << ex.what();
              }
            }
            const auto totalMs = std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - requestStart).count();
            LOG(INFO) << "[object-location " << requestId << "] Finished request in "
                      << totalMs << " ms; candidates=" << objectLocations.size()
                      << ", response_locations=" << response->locations.size()
                      << ", transformed_or_copied=" << transformedLocations
                      << ", transform_lookup_failed=0"
                      << ", transform_lookup_ms=" << transformLookupMs
                      << ", transform_failures=" << transformFailures;
          });
  #endif

  // require a special termination handler to properly close
  shtdown = false;
  signal(SIGINT, [](int) { 
    shtdown = true; 
  });

  // Setup Serivce for proper shutdown including post-processing steps
  auto service = node->create_service<std_srvs::srv::SetBool>(
    "shutdown",
    [&](const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
        std::shared_ptr<std_srvs::srv::SetBool::Response> response) {

        (void)request; // if you don't use the request data
        shtdown = true;
        response->success = true;
        response->message = "Requested Shutdown. Starting offline processing.";
  });

  threadedOdometryPublisher->startThread();
  threadedImagePublisher->startThread();
  threadedPublisher->startThread();

  // Start streaming (if Realsense)
  #ifdef SRL_NAV_USE_REALSENSE
    if(!realsense->startStreaming()) {
      return EXIT_FAILURE;
    }
  #endif
  
  // Main loop
  while (true) {
    rclcpp::spin_some(node);
    processor.processFrame();
    std::map<std::string, cv::Mat> images;
    processor.display(images);
    publisher.publishImages(images);
    if(shtdown) {
      break;
    }
  }
  #ifdef SRL_NAV_USE_REALSENSE
    realsense->stopStreaming();
  #else
    subscriber->shutdown();
  #endif
    
  // final BA if needed
  if(parameters.estimator.do_final_ba) {
    LOG(INFO) << "Final full BA...";
    processor.slam_.doFinalBa();
  }

  processor.finish();
  processor.slam_.setFinalTrajectoryCsvFile(csv_path + "/okvis2-final_trajectory.csv", false);
  processor.slam_.writeFinalTrajectoryCsv();
  if(save_meshes){
    LOG(WARNING) << "Saving the submap meshes of the submapping interface";
    processor.se_interface_.saveAllSubmapMeshes();
  } else {
    LOG(WARNING) << "Not saving the submap meshes of the submapping interface";
  }
  cv::destroyAllWindows();

  LOG(INFO) << "Closing program";

  return EXIT_SUCCESS;
}
