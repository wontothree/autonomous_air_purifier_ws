// C ABI for one LightSFM pedestrian and a robot with externally observed motion.
#include "lightsfm/include/sfm.hpp"

extern "C" void pedestrian_step(double dt, const double *input, double *out) {
    sfm::Agent human;
    human.id = 1;
    human.position.set(input[0], input[1]);
    human.velocity.set(input[2], input[3]);
    human.radius = .23;
    human.desiredVelocity = .75;
    human.goals.push_back({utils::Vector2d(input[4], input[5]), .03});
    human.obstacles1.emplace_back(input[6], input[7]);
    human.params.forceFactorObstacle = 2.0;
    human.params.forceSigmaObstacle = .12;

    std::vector<sfm::Agent> others(1);
    auto &robot = others.front();
    robot.id = 0;
    robot.position.set(input[8], input[9]);
    robot.velocity.set(input[10], input[11]);
    auto &model = sfm::SFM;
    model.computeForces(human, others);
    model.updatePosition(human, dt);
    out[0] = human.velocity.getX();
    out[1] = human.velocity.getY();
}
