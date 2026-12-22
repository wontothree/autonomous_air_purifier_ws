#include <gz/gui/Application.hh>
#include <gz/gui/GuiEvents.hh>
#include <gz/gui/MainWindow.hh>
#include <gz/gui/Plugin.hh>
#include <gz/plugin/Register.hh>
#include <gz/transport/Node.hh>
#include <gz/msgs/vector3d.pb.h>
#include <gz/msgs/stringmsg.pb.h>

class A1Goal : public gz::gui::Plugin
{
  Q_OBJECT
  public: void LoadConfig(const tinyxml2::XMLElement *) override
  {
    this->title = "A1";
    goal = node.Advertise<gz::msgs::Vector3d>("/a1/goal");
    node.Subscribe("/a1/status", &A1Goal::Status, this);
    auto *window = gz::gui::App()->findChild<gz::gui::MainWindow *>();
    if (window) window->installEventFilter(this);
  }

  signals: void statusChanged(const QString &message);

  private: void Status(const gz::msgs::StringMsg &msg)
  {
    emit statusChanged(QString::fromStdString(msg.data()));
  }

  protected: bool eventFilter(QObject *, QEvent *event) override
  {
    using Click = gz::gui::events::LeftClickToScene;
    if (event->type() == Click::kType)
    {
      const auto p = static_cast<Click *>(event)->Point();
      gz::msgs::Vector3d msg;
      msg.set_x(p.X());
      msg.set_y(p.Y());
      msg.set_z(p.Z());
      goal.Publish(msg);
    }
    return false;
  }

  private: gz::transport::Node node;
  private: gz::transport::Node::Publisher goal;
};

GZ_ADD_PLUGIN(A1Goal, gz::gui::Plugin)
#include "A1Goal.moc"
