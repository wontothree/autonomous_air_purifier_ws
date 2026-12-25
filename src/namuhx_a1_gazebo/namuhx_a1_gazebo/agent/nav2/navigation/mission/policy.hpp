#pragma once

#include <array>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

namespace a1
{
// One explicit map goal at a time. Only a new click can start tracking.
class MissionPolicy
{
public:
  using Position = std::array<double, 2>;

  void track(double now, Position target);
  void stop(double now);
  void fail(std::string detail);
  void navigation_succeeded();
  void advance(double now, const std::optional<Position> &position, bool action_pending);
  void observe_odometry(double stamp, bool stationary);

  const std::string &state() const { return state_; }
  bool active() const { return state_ == "tracking" || state_ == "settling" || state_ == "stopping"; }
  nlohmann::json status(bool action_pending) const;

private:
  std::string state_{"idle"};
  std::optional<Position> target_;
  std::string detail_;
  double started_{0.};
  double last_time_{0.};
  std::optional<double> stationary_since_;
  double last_sample_{0.};
};
}  // namespace a1
