cmake_minimum_required(VERSION 3.16)
project(a1_small_house LANGUAGES CXX)

set(A1_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../namuhx_a1_gazebo" CACHE PATH "namuhx_a1_gazebo package")
set(AGENT "${A1_PACKAGE_DIR}/agent/nav2")

find_package(gz-sim8 REQUIRED)
find_package(gz-transport13 REQUIRED)

add_library(a1_drive_guard SHARED "${AGENT}/control/watchdog/drive_guard.cc")
target_compile_features(a1_drive_guard PRIVATE cxx_std_17)
target_link_libraries(a1_drive_guard PRIVATE gz-sim8::gz-sim8 gz-transport13::core)

add_library(pedestrian SHARED "${A1_PACKAGE_DIR}/simulation/small_house/pedestrian.cc")
target_compile_features(pedestrian PRIVATE cxx_std_17)

find_package(ament_cmake REQUIRED)
find_package(nlohmann_json REQUIRED)
set(mission_deps action_msgs rclcpp rclcpp_action nav2_msgs nav_msgs geometry_msgs std_msgs std_srvs tf2 tf2_ros)
foreach(dependency IN LISTS mission_deps)
  find_package(${dependency} REQUIRED)
endforeach()

add_library(a1_policy STATIC "${AGENT}/navigation/mission/policy.cc")
target_compile_features(a1_policy PUBLIC cxx_std_17)
target_link_libraries(a1_policy PUBLIC nlohmann_json::nlohmann_json)

add_executable(a1_mission "${AGENT}/navigation/mission/node.cc")
target_link_libraries(a1_mission a1_policy)
ament_target_dependencies(a1_mission ${mission_deps})

include(CTest)
if(BUILD_TESTING)
  add_executable(a1_policy_test "${AGENT}/navigation/mission/policy_test.cc")
  target_link_libraries(a1_policy_test PRIVATE a1_policy)
  add_test(NAME mission_policy COMMAND a1_policy_test)
endif()
