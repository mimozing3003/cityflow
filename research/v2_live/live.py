import sys, json
from pathlib import Path
import numpy as np
import carla
from model import predict, load, digest

# Spawn index, speed reduction (%), scripted braking start (tick).
PLAN = [(0, 0, None), (11, 25, None), (22, 5, 165), (33, 35, None),
        (44, 10, None), (55, 15, 260), (66, 30, None), (77, 0, None)]


def run(client, seed, plan, models, out, town=None, predictor=predict):
    index, reduction, brake = plan
    world = client.load_world(town) if town else client.reload_world()
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = .1
    settings.no_rendering_mode = True
    world.apply_settings(settings)
    actor = tm = None
    try:
        road = world.get_map()
        spawn = road.get_spawn_points()[index]
        actor = world.spawn_actor(world.get_blueprint_library().find('vehicle.tesla.model3'), spawn)
        tm = client.get_trafficmanager(8250)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(seed)
        actor.set_autopilot(True, 8250)
        tm.vehicle_percentage_speed_difference(actor, reduction)
        poses, frames, pred, times = [], [], [], []
        for i in range(450):
            if brake is not None:
                if i == brake:
                    actor.set_autopilot(False, 8250)
                if brake <= i < brake+35:
                    actor.apply_control(carla.VehicleControl(brake=.65))
                if i == brake+35:
                    actor.set_autopilot(True, 8250)
                    tm.vehicle_percentage_speed_difference(actor, reduction)
            frames.append(world.tick(60))
            snap = world.get_snapshot()
            assert snap.frame == frames[-1]
            times.append(snap.timestamp.elapsed_seconds)
            loc = actor.get_location()
            poses.append([loc.x, loc.y])
            if 30 <= len(poses) <= 420:
                pred.append(predictor(np.array([poses[-30:]]), *models)[:, 0])
        assert np.all(np.diff(frames)==1) and np.allclose(np.diff(times), .1)
        np.savez_compressed(out/f'{seed}.npz', pose=poses, frames=frames, seconds=times,
                            predictions=pred, seed=seed, spawn=index, reduction=reduction,
                            brake=brake or -1, town=road.name, version=client.get_server_version())
        print(seed, road.name, len(pred), flush=True)
    finally:
        if actor is not None:
            actor.destroy()
        if tm is not None:
            tm.set_synchronous_mode(False)
        world.apply_settings(original)


if __name__ == '__main__':
    root, out = map(Path, sys.argv[1:3])
    meta = json.loads((out/'freeze.json').read_text())
    assert digest(out/'plus.npy') == meta['weights']
    ridge, pilot, files = load(root)
    for f in files:
        assert meta['inputs'][f.relative_to(root).as_posix()] == digest(f)
    client = carla.Client('127.0.0.1', 2250)
    client.set_timeout(90)
    print(client.get_server_version(), flush=True)
    assert client.get_server_version().startswith('0.9.16')
    for seed, plan in enumerate(PLAN, 1701):
        if seed == int(sys.argv[3]) and not (out/f'{seed}.npz').exists():
            run(client, seed, plan, (ridge, pilot, np.load(out/'plus.npy')), out)
