#include "policy.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{
using a1::MissionPolicy;
using Json = nlohmann::json;
constexpr MissionPolicy::Position kA{1.25, -2.};
constexpr MissionPolicy::Position kB{2.5, 3.};

// Keep checks enabled in optimized and Release builds.
void check(bool passed, const char *message)
{
  if (!passed)
    throw std::runtime_error(message);
}

void arrival()
{
  MissionPolicy policy;
  const auto idle = Json{{"state", "idle"}, {"busy", false}, {"target", nullptr}, {"detail", nullptr}};
  policy.advance(700., kA, false);
  check(policy.status(false) == idle, "no autonomous dispatch");
  policy.track(701., kA);
  policy.advance(702., kA, true);
  check(policy.state() == "tracking" && policy.status(false).at("busy"), "require Nav2 success");
  policy.navigation_succeeded();
  auto rest = [&](double stamp, const std::optional<MissionPolicy::Position> &position) {
    policy.observe_odometry(stamp, true);
    policy.advance(stamp, position, false);
  };
  for (int i = 0; i < 12; ++i)
    rest(703. + .1 * i, kB);
  rest(704.2, kA);
  rest(704.3, std::nullopt);
  rest(704.4, kA);
  rest(705.5, kA);  // A long gap breaks the interval.
  for (int i = 1; i <= 12; ++i)
  {
    policy.observe_odometry(705.45 + .1 * i, false);
    rest(705.5 + .1 * i, kA);
  }
  check(policy.state() == "settling" && policy.active(), "inter-tick movement resets settling");
  for (int i = 0; i <= 7; ++i)
    rest(706.8 + .1 * i, kA);
  policy.advance(707.75, kA, false);
  check(policy.active(), "time alone cannot finish a stationary interval");
  rest(707.8, kA);
  check(policy.status(false) == Json{{"state", "arrived"}, {"busy", false},
                                    {"target", kA}, {"detail", nullptr}}, "arrived");
  policy.advance(2000., kB, false);
  check(policy.state() == "arrived", "no automatic next point");
}

void interruptions()
{
  MissionPolicy policy;
  policy.track(10., kA);
  policy.navigation_succeeded();
  policy.advance(11., kA, true);
  policy.track(12., kB);
  policy.navigation_succeeded();
  policy.advance(13., kB, true);
  check(policy.state() == "settling" && policy.status(false).at("target") == kB, "fresh click");
  policy.stop(14.);
  policy.navigation_succeeded();
  for (int i = 0; i < 6; ++i)
  {
    policy.observe_odometry(14. + .1 * i, true);
    policy.advance(14. + .1 * i, std::nullopt, true);
  }
  check(policy.state() == "stopping" && policy.status(true).at("busy"), "stop awaits action release");
  policy.observe_odometry(14.6, false);
  policy.advance(14.6, std::nullopt, false);
  check(policy.state() == "stopping" && policy.status(false).at("busy"), "still moving");
  for (int i = 0; i < 5; ++i)
  {
    policy.observe_odometry(14.7 + .1 * i, true);
    policy.advance(14.7 + .1 * i, std::nullopt, false);
  }
  check(policy.state() == "stopped", "measured stop without localization");
  check(!policy.status(false).at("busy") && policy.status(false).at("target").is_null(), "stop complete");
  for (double now : {103., 520., std::numeric_limits<double>::quiet_NaN()})
  {
    policy.track(100., kA);
    policy.advance(104., kB, false);
    policy.advance(now, kA, true);
    check(policy.state() == "failed" && !policy.active(), "timeout or clock reset");
    check(policy.status(false).at("detail").is_string(), "failure detail");
  }
  policy.track(610., kB);
  check(policy.status(false).at("detail").is_null(), "retry clears failure");
  policy.fail("Nav2 aborted");
  check(policy.status(false).at("detail") == "Nav2 aborted", "action failure");
}
}  // namespace

int main()
{
  try
  {
    arrival();
    interruptions();
    std::cout << "Point-goal policy checks passed.\n";
    return 0;
  }
  catch (const std::exception &error)
  {
    std::cerr << "Point-goal policy check failed: " << error.what() << '\n';
    return 1;
  }
}
