import sys
import carla
from braking import forecast, models, np, Path
from model import digest

PLAN = [(town,index,trigger) for town in ['Town03_Opt','Town01_Opt','Town05_Opt']
        for index,trigger in [(30,150),(30,95),(16,None)]] + [('Town05_Opt',30,50)]


def run(seed,out,weights):
    town,index,trigger = PLAN[seed-3601]
    assert not (out/f'{seed}.npz').exists()
    client = carla.Client('127.0.0.1',2250)
    client.set_timeout(120)
    version = client.get_server_version()
    assert version.startswith('0.9.16')
    world = client.load_world(town)
    original = world.get_settings()
    cfg = world.get_settings()
    cfg.synchronous_mode = True
    cfg.fixed_delta_seconds = .1
    cfg.no_rendering_mode = True
    world.apply_settings(cfg)
    actors = []
    tm = None
    try:
        road = world.get_map()
        assert road.name.endswith('/'+town)
        points = road.get_spawn_points()
        bp = world.get_blueprint_library().find('vehicle.tesla.model3')
        tm = client.get_trafficmanager(8250)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(seed)
        ego = world.spawn_actor(bp,points[index])
        actors.append(ego)
        rng = np.random.default_rng(seed)
        order = sorted(rng.permutation(len(points)),key=lambda k:
                       points[k].location.distance(points[index].location)+rng.uniform(0,80))
        for k in order:
            if points[k].location.distance(points[index].location)<18:
                continue
            vehicle = world.try_spawn_actor(bp,points[k])
            if vehicle:
                actors.append(vehicle)
            if len(actors)==16:
                break
        assert len(actors)==16
        for a in actors:
            a.set_autopilot(True,8250)
            tm.vehicle_percentage_speed_difference(a,10 if a==ego else float(rng.integers(0,30)))
        pose,traffic,frames,seconds,pred = [],[],[],[],[]
        brake = -1
        for i in range(450):
            if trigger and brake<0 and trigger<=i<=350 and ego.get_velocity().length()>=6:
                brake = i
                ego.set_autopilot(False,8250)
            if brake>=0:
                if brake<=i<brake+35:
                    ego.apply_control(carla.VehicleControl(brake=.65))
                if i==brake+35:
                    ego.set_autopilot(True,8250)
                    tm.vehicle_percentage_speed_difference(ego,10)
            frames.append(world.tick(60))
            snap = world.get_snapshot()
            assert snap.frame==frames[-1]
            seconds.append(snap.timestamp.elapsed_seconds)
            locs = [snap.find(a.id).get_transform().location for a in actors]
            pose.append([locs[0].x,locs[0].y])
            traffic.append([[l.x,l.y,l.z] for l in locs[1:]])
            if 29<=i<=419:
                pred.append(forecast(np.array([pose[-30:]]),*weights)[:,0])
        np.savez_compressed(out/f'{seed}.npz',pose=pose,traffic=traffic,frames=frames,
            seconds=seconds,predictions=pred,seed=seed,town=road.name,spawn=index,
            trigger=trigger or -1,brake=brake,version=version,model=digest(Path(__file__).with_name('braking.py')))
        print(seed,town,brake,len(pred),flush=True)
    finally:
        for a in actors:
            a.destroy()
        if tm:
            tm.set_synchronous_mode(False)
        world.apply_settings(original)


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]),models(*map(Path,sys.argv[3:6])))
