#include "policy.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace a1
{
namespace
{
constexpr double kTimeout = 420.;
constexpr double kStationaryDelay = 1.;
constexpr double kStopDelay = .3;
constexpr double kMaxSampleGap = .3;
constexpr double kRadius = .30;
}  // namespace

void MissionPolicy::track(double now, Position target)
{
  state_ = "tracking";
  target_ = target;
  detail_.clear();
  started_ = last_time_ = now;
  stationary_since_.reset();
}

void MissionPolicy::stop(double now)
{
  state_ = "stopping";
  started_ = last_time_ = now;
  stationary_since_.reset();
  target_.reset();
  detail_.clear();
}

void MissionPolicy::fail(std::string detail)
{
  state_ = "failed";
  detail_ = std::move(detail);
}

void MissionPolicy::navigation_succeeded()
{
  if (state_ == "tracking")
    state_ = "settling";
}

// Inspect every delivered odometry sample, including motion between 10 Hz policy ticks.
void MissionPolicy::observe_odometry(double stamp, bool stationary)
{
  if (state_ != "settling" && state_ != "stopping")
    return;
  if (!stationary || !std::isfinite(stamp) || stamp <= 0.)
  {
    stationary_since_.reset();
    return;
  }
  if (!stationary_since_ || stamp < last_sample_ || stamp - last_sample_ > kMaxSampleGap)
    stationary_since_ = stamp;
  last_sample_ = stamp;
}

void MissionPolicy::advance(double now, const std::optional<Position> &position, bool action_pending)
{
  if (!active())
    return;
  if (!std::isfinite(now) || now < last_time_ || now - started_ >= kTimeout)
  {
    fail("Simulation clock reset or navigation timed out");
    return;
  }
  last_time_ = now;
  if (state_ == "tracking")
    return;

  const bool stopping = state_ == "stopping";
  const bool at_goal = position && target_ &&
    std::hypot((*position)[0] - (*target_)[0], (*position)[1] - (*target_)[1]) < kRadius;
  // A stop needs no map transform, but must wait for Nav2 to release the goal.
  // A frozen odometry stream cannot complete either interval.
  if (action_pending || (!stopping && !at_goal) || std::abs(now - last_sample_) > kMaxSampleGap)
    stationary_since_.reset();
  else if (stationary_since_ &&
           std::min(now, last_sample_) - *stationary_since_ >= (stopping ? kStopDelay : kStationaryDelay))
    state_ = stopping ? "stopped" : "arrived";
}

nlohmann::json MissionPolicy::status(bool action_pending) const
{
  using Json = nlohmann::json;
  return {{"state", state_}, {"busy", active() || action_pending},
          {"target", target_ ? Json(*target_) : Json(nullptr)},
          {"detail", detail_.empty() ? Json(nullptr) : Json(detail_)}};
}
}  // namespace a1
