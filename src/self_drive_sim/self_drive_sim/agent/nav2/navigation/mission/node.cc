#include "policy.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <action_msgs/msg/goal_status.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

namespace
{
using GoalStatus = action_msgs::msg::GoalStatus;
using Steady = std::chrono::steady_clock;
using Action = nav2_msgs::action::NavigateToPose;
using Client = rclcpp_action::Client<Action>;
using Handle = rclcpp_action::ClientGoalHandle<Action>;
using Result = rclcpp_action::ResultCode;
using Pose = geometry_msgs::msg::PoseStamped;
using Odom = nav_msgs::msg::Odometry;
using Status = std_msgs::msg::String;
using Trigger = std_srvs::srv::Trigger;
using Position = a1::MissionPolicy::Position;

constexpr auto kReplyTimeout = std::chrono::seconds(5);
constexpr auto kCancelRetry = std::chrono::seconds(1);
constexpr double kTfAge = 1., kOdomAge = .3;
constexpr double kLinearLimit = .02, kAngularLimit = .05;

// /clock, TF and odometry travel independently. Permit small delivery skew,
// but reject stale samples and stamps from a different simulation epoch.
bool fresh(const builtin_interfaces::msg::Time &stamp, double now, double limit)
{
  if (stamp.sec < 0 || stamp.nanosec >= 1000000000u ||
      (stamp.sec == 0 && stamp.nanosec == 0))
    return false;
  return std::abs(now - (stamp.sec + stamp.nanosec * 1e-9)) <= limit;
}

// All callbacks share one executor, including TF updates and action replies.
class Mission final : public rclcpp::Node
{
public:
  Mission()
  : Node("a1_mission", rclcpp::NodeOptions().parameter_overrides({
      rclcpp::Parameter("use_sim_time", true)})),
    tf_(get_clock()), listener_(tf_, this, false)
  {
    action_ = rclcpp_action::create_client<Action>(this, "/navigate_to_pose");
    status_ = create_publisher<Status>("/a1/mission/status", 10);
    odom_ = create_subscription<Odom>("/odom", rclcpp::SensorDataQoS().keep_last(10),
      [this](const Odom &message) {
        odom_stamp_ = message.header.stamp;
        const auto &v = message.twist.twist;
        const bool stationary = !in_flight_ && fresh(odom_stamp_, now().seconds(), kOdomAge) &&
          std::abs(v.linear.x) < kLinearLimit && std::abs(v.angular.z) < kAngularLimit;
        policy_.observe_odometry(odom_stamp_.sec + odom_stamp_.nanosec * 1e-9, stationary);
      });
    goals_ = create_subscription<Pose>("/goal_pose", 10, [this](const Pose &pose) {
      const auto &p = pose.pose.position;
      if (pose.header.frame_id != "map" || !std::isfinite(p.x) || !std::isfinite(p.y))
      {
        RCLCPP_WARN(get_logger(), "Goal needs finite coordinates in the map frame");
        return;
      }
      // While an earlier request is awaiting acceptance or cancellation, keep
      // only the most recent click. Never overlap two NavigateToPose actions.
      if (in_flight_ && policy_.state() == "failed")
      {
        RCLCPP_WARN(get_logger(), "Previous Nav2 goal unresolved; ignoring click");
        return;
      }
      pending_ = Position{p.x, p.y};
      policy_.track(now().seconds(), *pending_);
      cancel();
    });
    stop_ = create_service<Trigger>("/a1/mission/stop",
      [this](Trigger::Request::SharedPtr, Trigger::Response::SharedPtr reply) {
        pending_.reset();
        policy_.stop(now().seconds());
        if (blocked_)
        {
          // An explicit Stop may retry cancellation, never resume an expired click.
          blocked_ = false;
          cancelling_ = false;
        }
        cancel();
        reply->success = true;
        reply->message = "Stop requested";
      });
    watchdog_ = create_wall_timer(std::chrono::milliseconds(100), [this]() { watch_action(); });
    timer_ = create_timer(std::chrono::milliseconds(100), [this]() { tick(); });
  }

private:
  std::optional<Position> position(double t) const
  {
    try
    {
      const auto tf = tf_.lookupTransform("map", "base_link", tf2::TimePointZero);
      const auto &p = tf.transform.translation;
      if (fresh(tf.header.stamp, t, kTfAge) && std::isfinite(p.x) && std::isfinite(p.y))
        return Position{p.x, p.y};
    }
    catch (const tf2::TransformException &)
    {
      // AMCL can be temporarily unavailable. Never settle on an old position.
    }
    return std::nullopt;
  }

  void cancel()
  {
    if (!in_flight_ || cancelling_)
      return;
    cancelling_ = true;
    deadline_ = Steady::now() + kReplyTimeout;
    if (handle_)
      send_cancel();
  }

  void send_cancel()
  {
    next_retry_ = Steady::now() + kCancelRetry;
    const auto id = handle_->get_goal_id();
    action_->async_cancel_goal(handle_, [this, id](Client::CancelResponse::SharedPtr reply) {
      // A cancel acknowledgement alone only means CANCELING, not terminal.
      if (handle_ && handle_->get_goal_id() == id &&
          reply->return_code == Client::CancelResponse::ERROR_GOAL_TERMINATED)
        finish_without_result(Result::CANCELED);
    });
  }

  void finish_without_result(Result terminal)
  {
    action_->stop_callbacks(handle_);
    done(terminal);
  }

  void watch_action()
  {
    if (!in_flight_)
      return;
    // The action client's status stream is keyed by goal UUID and independent
    // of the result service. It can release a goal even if its result was lost.
    if (handle_)
    {
      switch (handle_->get_status())
      {
        case GoalStatus::STATUS_SUCCEEDED: return finish_without_result(Result::SUCCEEDED);
        case GoalStatus::STATUS_CANCELED: return finish_without_result(Result::CANCELED);
        case GoalStatus::STATUS_ABORTED: return finish_without_result(Result::ABORTED);
      }
      if (!cancelling_)
        return;
    }
    const auto wall = Steady::now();
    if (blocked_)
      return;
    if (wall >= deadline_)
    {
      // Silence is not evidence of a stop. Drop queued clicks, keep the
      // outstanding handle and allow a late reply or a manual Stop to recover.
      blocked_ = cancelling_ = true;
      pending_.reset();
      policy_.fail("Nav2 response timed out; goal unresolved. Retry Stop before another goal.");
      publish_status();
    }
    else if (handle_ && wall >= next_retry_ &&
             handle_->get_status() != GoalStatus::STATUS_CANCELING && action_->action_server_is_ready())
      send_cancel();
  }

  void done(Result code)
  {
    in_flight_ = false;
    handle_.reset();
    if (blocked_)
    {
      blocked_ = false;
      policy_.fail("Previous Nav2 goal released after timeout. Select a new goal.");
    }
    // Late results belong to the superseded goal, even if it succeeded.
    if (std::exchange(cancelling_, false))
      return;
    if (code == Result::SUCCEEDED)
      policy_.navigation_succeeded();
    else if (code == Result::UNKNOWN)
      policy_.fail("Nav2 rejected the goal");
    else
      policy_.fail("Nav2 returned status " + std::to_string(static_cast<int>(code)));
  }

  void dispatch(double t)
  {
    const auto goal_xy = *pending_;
    pending_.reset();
    if (!action_->action_server_is_ready())
    {
      policy_.fail("Nav2 action server unavailable");
      return;
    }
    if (!fresh(odom_stamp_, t, kOdomAge) || !position(t))
    {
      policy_.fail("Need fresh localization and odometry");
      return;
    }

    // A floor click specifies only XY. Never forward a browser-supplied
    // timestamp, height or quaternion into Nav2.
    Action::Goal goal;
    goal.pose.header.frame_id = "map";
    goal.pose.header.stamp = now();
    goal.pose.pose.position.x = goal_xy[0];
    goal.pose.pose.position.y = goal_xy[1];
    goal.pose.pose.orientation.w = 1.;
    Client::SendGoalOptions callbacks;
    callbacks.goal_response_callback = [this](Handle::SharedPtr handle) {
      handle_ = std::move(handle);
      if (!handle_)
        done(Result::UNKNOWN);
      else if (cancelling_)  // A newer click or stop preceded Nav2 acceptance.
        send_cancel();
    };
    callbacks.result_callback = [this](const Handle::WrappedResult &result) {
      if (handle_ && result.goal_id == handle_->get_goal_id())
        done(result.code);
    };
    in_flight_ = true;
    deadline_ = Steady::now() + kReplyTimeout;
    action_->async_send_goal(goal, callbacks);
  }

  void tick()
  {
    if (policy_.active())
    {
      const double t = now().seconds();
      policy_.advance(t, policy_.state() == "settling" ? position(t) : std::nullopt, in_flight_);
      if (policy_.state() == "failed")
      {
        pending_.reset();
        cancel();
      }
      else if (pending_ && !in_flight_)
        dispatch(t);
    }
    publish_status();
  }

  void publish_status()
  {
    if (policy_.state() != last_state_)
    {
      last_state_ = policy_.state();
      RCLCPP_INFO(get_logger(), "%s", last_state_.c_str());
    }
    Status message;
    message.data = policy_.status(in_flight_).dump();
    status_->publish(message);
  }

  a1::MissionPolicy policy_;
  std::optional<Position> pending_;
  std::string last_state_;
  Handle::SharedPtr handle_;
  bool in_flight_{false}, cancelling_{false}, blocked_{false};
  Steady::time_point deadline_{}, next_retry_{};
  builtin_interfaces::msg::Time odom_stamp_;
  tf2_ros::Buffer tf_;
  tf2_ros::TransformListener listener_;
  Client::SharedPtr action_;
  rclcpp::Publisher<Status>::SharedPtr status_;
  rclcpp::Subscription<Odom>::SharedPtr odom_;
  rclcpp::Subscription<Pose>::SharedPtr goals_;
  rclcpp::Service<Trigger>::SharedPtr stop_;
  rclcpp::TimerBase::SharedPtr timer_, watchdog_;
};
}  // namespace

int main(int argc, char **argv)
{
  try
  {
    if (argc == 2 && std::string_view(argv[1]) == "--describe")
    {
      std::cout << R"({"mode":"point_goal","frame":"map"})" << '\n';
      return 0;
    }
    const auto args = rclcpp::init_and_remove_ros_arguments(argc, argv);
    if (args.size() != 1)
      throw std::invalid_argument("Usage: a1_mission [--describe]");
    rclcpp::spin(std::make_shared<Mission>());
    rclcpp::shutdown();
    return 0;
  }
  catch (const std::exception &error)
  {
    std::cerr << "A1 navigation failed: " << error.what() << '\n';
    return 1;
  }
}
