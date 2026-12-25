# Small House dependencies and notices

- The A1 Xacro and meshes come from this workspace's `namuhx-a1` package.
  The supervisor replaces Classic plugins with Harmonic systems at runtime.
  The portable archive includes the [package license](deploy/LICENSE) and the
  [upstream notice](deploy/robot-LICENSE).
- The [Small House export](https://github.com/EasyNavigation/easynav_playgrounds/tree/e50bde2df22004f6eb231932fc6b5d4c321b8818/playground_kobuki/easynav_playground_kobuki_worlds)
  contains AWS RoboMaker models and world (MIT-0, `models/LICENSE`) and EasyNavigation maps
  (Apache-2.0, `LICENSE`). Both notices are part of the [verified files](assets/small_house.sha256).
  Eight JPEG textures have nonvisual metadata stripped without recompression.
- The Nav2 profiles and launch configuration adapt [Navigation2 Jazzy](https://github.com/ros-navigation/navigation2/tree/jazzy)
  to this map, drive, scan pair and velocity pipeline. See the [Apache-2.0 license](deploy/LICENSE).
- The pedestrian plugin uses [LightSFM](https://github.com/robotics-upo/lightsfm/tree/b30327cca189af2fb90443a5d0040cceb46d7195)
  with unused Boost hashing and headers removed. Its BSD-3-Clause notice is in
  `namuhx_a1_gazebo/simulation/small_house/lightsfm/LICENSE`.
