#include <chrono>
#include <cmath>
#include <mutex>

#include <gz/msgs/pose.pb.h>
#include <gz/msgs/twist.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/transport/Node.hh>

namespace rtrnc
{
class DriveGuard final : public gz::sim::System,
                         public gz::sim::ISystemConfigure,
                         public gz::sim::ISystemPreUpdate,
                         public gz::sim::ISystemPostUpdate
{
public:
  void Configure(const gz::sim::Entity &entity,
                 const std::shared_ptr<const sdf::Element> &,
                 gz::sim::EntityComponentManager &, gz::sim::EventManager &) override
  {
    body = entity;
    wheels = node.Advertise<gz::msgs::Twist>("/model/a1/drive_target");
    truth = node.Advertise<gz::msgs::Pose>("/model/a1/evaluation_pose");
    node.Subscribe("/model/a1/cmd_vel", &DriveGuard::Receive, this);
  }

  void PreUpdate(const gz::sim::UpdateInfo &info, gz::sim::EntityComponentManager &) override
  {
    if (info.paused)
      return;

    gz::msgs::Twist next;
    bool publish;
    {
      std::lock_guard<std::mutex> lock(mutex);
      // A command can expire even while Gazebo is paused.
      const bool fresh = received && Clock::now() - receivedAt < kCommandTimeout;
      if (fresh)
        next = command;
      // A transition to stale sends the default (zero) twist once.
      publish = (fresh && pending) || (fresh != wasFresh);
      wasFresh = fresh;
      pending = false;
    }
    if (publish)
      wheels.Publish(next);
  }

  void PostUpdate(const gz::sim::UpdateInfo &info,
                  const gz::sim::EntityComponentManager &manager) override
  {
    // Publish evaluation poses on simulation time, including after a rewind.
    if (info.paused || (info.simTime >= lastPose && info.simTime - lastPose < kPosePeriod))
      return;

    lastPose = info.simTime;
    const auto pose = gz::sim::worldPose(body, manager);
    gz::msgs::Pose message;
    auto *header = message.mutable_header();
    const auto secs = std::chrono::duration_cast<std::chrono::seconds>(info.simTime);
    auto *stamp = header->mutable_stamp();
    stamp->set_sec(secs.count());
    stamp->set_nsec(
      std::chrono::duration_cast<std::chrono::nanoseconds>(info.simTime - secs).count());
    auto *frame = header->add_data();
    frame->set_key("frame_id");
    frame->add_value("world");
    message.set_name("a1");
    message.mutable_position()->set_x(pose.Pos().X());
    message.mutable_position()->set_y(pose.Pos().Y());
    message.mutable_position()->set_z(pose.Pos().Z());
    message.mutable_orientation()->set_x(pose.Rot().X());
    message.mutable_orientation()->set_y(pose.Rot().Y());
    message.mutable_orientation()->set_z(pose.Rot().Z());
    message.mutable_orientation()->set_w(pose.Rot().W());
    truth.Publish(message);
  }

private:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::milliseconds kCommandTimeout{500};
  static constexpr std::chrono::milliseconds kPosePeriod{100};

  void Receive(const gz::msgs::Twist &msg)
  {
    std::lock_guard<std::mutex> lock(mutex);
    received = std::isfinite(msg.linear().x()) && std::isfinite(msg.angular().z());
    if (received)
    {
      command.mutable_linear()->set_x(msg.linear().x());
      command.mutable_angular()->set_z(msg.angular().z());
      receivedAt = Clock::now();
      pending = true;
    }
  }

  gz::sim::Entity body{gz::sim::kNullEntity};
  gz::transport::Node::Publisher wheels, truth;
  std::mutex mutex;
  gz::msgs::Twist command;
  Clock::time_point receivedAt{};
  Clock::duration lastPose{};
  bool received{false};
  bool pending{false};
  bool wasFresh{false};
  // Unsubscribe before destroying the mutex and command used by Receive().
  gz::transport::Node node;
};
}

GZ_ADD_PLUGIN(rtrnc::DriveGuard, gz::sim::System, gz::sim::ISystemConfigure,
              gz::sim::ISystemPreUpdate, gz::sim::ISystemPostUpdate)
