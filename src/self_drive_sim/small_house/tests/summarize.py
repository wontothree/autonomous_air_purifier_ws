#!/usr/bin/env python3
"""Validate recorded stop times and exposure metrics for the historical fixtures."""

import math
from typing import NamedTuple

# Small House map coordinates in metres, independent of the installed ROS environment.
GOALS = {'kitchen': (7.0, -2.5), 'bedroom': (-4.75, 2.0), 'dock': (0.0, 0.0)}
ROOMS = ('kitchen', 'bedroom')


class Stop(NamedTuple):
    room: str
    time: float
    truth_to_goal: float
    estimate_to_goal: float
    localization_error: float


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_exposure(mission, mode, room, interval):
    """Reintegrate the piecewise-linear room curve from events, independently of the timer."""
    source = mission['sources'][room]
    start, end, rate = source['start'], source['end'], source['rate']
    horizon = mission['horizon_sim_s']
    on, off = interval
    removal = mission['removal_index_per_s']
    require(
        0 <= start < end <= horizon
        and 0 <= on <= off <= horizon
        and 0 < rate < math.inf
        and 0 < removal < math.inf,
        'Invalid room schedule',
    )
    times = sorted({0.0, start, end, on, off, horizon})
    level = exposure = 0.0
    for a, b in zip(times, times[1:]):
        slope = (rate if start <= a < end else 0.0) - (removal if on <= a < off else 0.0)
        dt = b - a
        if slope < 0:
            dt = min(dt, level / -slope)
        exposure += dt * (level + slope * dt / 2)
        level = max(0.0, level + slope * dt)
    metrics = mission[mode]
    # Event times are recorded to the nearest millisecond.
    for key, value, tol in (
        ('exposure_index_s', exposure, 0.025),
        ('level', level, 0.001),
        ('removed_index', rate * (end - start) - level, 0.001),
    ):
        recorded = metrics[key][room]
        require(
            recorded >= 0 and math.isclose(recorded, value, abs_tol=tol),
            f'Inconsistent {mode} {key} in {room}',
        )


def check_run(mission, acceptance):
    require(mission['passed'] is True and acceptance['passed'] is True, 'Run did not pass')
    require(
        acceptance['obstacle_pairs'] == [] and acceptance['contact_messages'] > 0,
        'Obstacle contact or missing contact evidence',
    )
    require(mission['stationary_room'] == 'kitchen', 'Expected kitchen-fixed comparison')
    final = acceptance['final_status']
    duration = mission['horizon_sim_s']
    require(
        final['state'] == 'complete'
        and not final['busy']
        and final['target'] is None
        and 0 < duration < 420
        and math.isclose(final['sim_s'], duration, abs_tol=0.0005),
        'Incomplete mission or inconsistent final time',
    )

    # The acceptance run includes interrupted trials before the final automatic run.
    events = mission['events']
    transitions = acceptance['transitions']
    observed = transitions[-len(events):]
    prefix = [e['state'] for e in transitions[: -len(events)] if e['state'] != 'idle']
    flags = ('stop_while_driving', 'manual_preemption')
    if prefix or any(key in acceptance for key in flags):
        require(
            all(acceptance.get(key) is True for key in flags)
            and prefix
            == [
                'waiting',
                'navigating',
                'stopped',
                'manual',
                'stopped',
                'waiting',
                'navigating',
                'manual',
                'stopped',
            ],
            'Missing interruption evidence',
        )
    route = [('waiting', None)]
    for room in ROOMS:
        route.extend(
            [('navigating', room), ('settling', room), ('cleaning', room), ('waiting', None)]
        )
    route.extend([('returning', 'dock'), ('docking', 'dock'), ('complete', None)])
    for log in (events, observed):
        require([(e['state'], e['target']) for e in log] == route, 'Unexpected mission order')
        times = [e['sim_s'] for e in log]
        require(
            0 <= times[0]
            and all(a <= b for a, b in zip(times, times[1:]))
            and math.isclose(times[-1], duration, abs_tol=0.0005),
            'Inconsistent event times',
        )

    stops = []
    for previous, event, recorded in zip(observed, observed[1:], events[1:]):
        if event['state'] not in ('cleaning', 'complete'):
            continue
        target = event['target'] or 'dock'
        error = math.dist(event['truth'], GOALS[target])
        require(
            event.get('fresh', True) is True
            and error < 0.30
            and abs(event['linear_mps']) < 0.02
            and abs(event['angular_rad_s']) < 0.05
            and event['sim_s'] - previous['sim_s'] >= 0.999,
            f'Invalid stop at {target}',
        )
        # Gazebo trace times use a different origin. Use the probe transition's
        # mission-relative timestamp, never the row number in either trace.
        time = event['sim_s']
        require(
            time == recorded['sim_s'], f'Observer and policy disagree on stop time at {target}'
        )
        matches = [(x, y) for t, x, y in mission['trace'] if t == time]
        require(
            len(matches) == 1 and all(map(math.isfinite, matches[0])),
            f'Missing or ambiguous AMCL sample at {time} s',
        )
        estimate = matches[0]
        stops.append(
            Stop(
                target,
                time,
                error,
                math.dist(estimate, GOALS[target]),
                math.dist(estimate, event['truth']),
            )
        )
    require(
        math.isclose(stops[-1].truth_to_goal, acceptance['dock_error_m'], abs_tol=1e-6),
        'Reported dock error disagrees with Gazebo position',
    )

    intervals = {
        e['target']: (e['sim_s'], nxt['sim_s'])
        for e, nxt in zip(events, events[1:])
        if e['state'] == 'cleaning'
    }
    for mode in ('mobile', 'stationary'):
        levels = mission[mode]['level']
        require(
            set(levels) == set(ROOMS) and levels == final[mode], f'Inconsistent {mode} residuals'
        )
        for room in ROOMS:
            fixed_interval = (1.0, duration) if room == mission['stationary_room'] else (0.0, 0.0)
            check_exposure(
                mission, mode, room, intervals[room] if mode == 'mobile' else fixed_interval
            )
    require(max(final['mobile'].values()) <= 0.10001, 'Mobile residual exceeded the limit')
    return stops
