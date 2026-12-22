import QtQuick 2.12
import QtQuick.Layouts 1.12
Rectangle {
  Layout.minimumWidth: 370
  Layout.minimumHeight: 42
  width: 370
  height: 42
  color: "#e51b3044"
  radius: 8
  Text {
    id: status
    anchors.centerIn: parent
    color: "#ffffff"
    font.pixelSize: 15
    text: "A1   ·   바닥을 클릭해 목적지를 선택하세요"
  }
  Connections {
    target: A1Goal
    function onStatusChanged(message) { status.text = message }
  }
}
