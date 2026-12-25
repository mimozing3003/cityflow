"""Separate development and locked evaluation episodes on Town10HD_Opt."""
import argparse
import importlib
import json
from pathlib import Path
import numpy as np
import carla

Scene = importlib.import_module("04_spawn_scene").CarlaScene
Engine = importlib.import_module("05_feature_engine").CarlaFeatureEngine
# index, NPC count, TM speed difference (%). Each episode has its own seed.
DEV = [(0,0,0),(10,12,-10),(20,24,15),(30,8,-20),(40,16,0),(50,4,20),(60,12,10),(70,20,-10)]
TEST = [(5,0,0),(15,12,-10),(25,24,15),(35,8,-20),(45,16,0),(55,4,20),(65,12,10),(75,20,-10)]


def episode(client, tm, root, spec, seed, frames, evaluate):
    index, count, offset = spec
    world = client.get_world()
    if not world.get_map().name.endswith("Town10HD_Opt"):
        raise RuntimeError("Unexpected map")
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)
    tm.global_percentage_speed_difference(float(offset))
    scene = Scene(world,tm,num_npcs=count,camera_width=640,camera_height=360)
    engine = Engine()
    rows, inputs, forecasts, ids = [], [], [], []
    try:
        ego, camera = scene.spawn(seed, index)
        for i in range(frames):
            frame = world.tick()
            if ids and frame != ids[-1]+1:
                raise RuntimeError("Frame gap")
            ids.append(frame)
            pose = ego.get_transform()
            engine.update(ego, [])
            rows.append([pose.location.x,pose.location.y,pose.rotation.yaw])
            if i >= 29:
                h = engine.model_history()
                inputs.append(h)
                if evaluate:
                    forecasts.append(evaluate(h, np.array(rows[-30:])))
            fid, image = scene.get_image_for_frame(frame,timeout=1)
            if fid != frame or image is None:
                raise RuntimeError(f"Camera frame missing: {frame}")
            if i == frames//2 and evaluate:
                import pygame
                pygame.image.save(pygame.surfarray.make_surface(image.swapaxes(0,1)),str(root/f"{seed}.png"))
        meta = dict(seed=seed, spawn=index, requested=count, spawned=len(scene.npc_vehicles),
                    speed_difference=offset, frames=frames, map=world.get_map().name,
                    server=client.get_server_version(), client=client.get_client_version())
        print(meta,flush=True)
        np.savez_compressed(root/f"{seed}.npz",pose=rows,inputs=inputs,frames=ids,pred=forecasts)
        (root/f"{seed}.json").write_text(json.dumps(meta,indent=2))
    finally:
        scene.destroy()
        world.tick()


CONFIRM = [(3,0,20), (13,10,0), (23,20,-15), (33,5,10), (43,18,-5), (53,12,15)]
SPLITS = {"dev": (DEV,100), "test": (TEST,200), "confirm": (CONFIRM,300)}


def run(root, split, j):
    root.mkdir(exist_ok=True,parents=True)
    specs, start = SPLITS[split]
    if not 0 <= j < len(specs):
        raise IndexError("Invalid episode index")
    spec = specs[j]
    if any((root/f"{start+j}.{ext}").exists() for ext in ("npz","json","png")):
        raise FileExistsError("Refusing to replace an existing episode")
    evaluate = None
    if split!="dev":
        from residual import Evaluator
        evaluate = Evaluator(root.parent/"residual.pt")
    client = carla.Client("127.0.0.1",2000)
    client.set_timeout(120)
    if client.get_server_version()!= "0.9.16" or client.get_client_version()!="0.9.16":
        raise RuntimeError("Require CARLA 0.9.16")
    world = client.get_world()
    old = world.get_settings()
    if old.synchronous_mode or len(world.get_actors().filter("vehicle.*")):
        raise RuntimeError("Use a dedicated empty asynchronous server")
    world = client.reload_world()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = .1
    tm = client.get_trafficmanager(8000)
    try:
        world.apply_settings(settings)
        episode(client,tm,root,spec,start+j,
                    360 if split=="dev" else 450,evaluate)
    finally:
        tm.set_synchronous_mode(False)
        client.get_world().apply_settings(old)
        print("World settings restored")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=list(SPLITS))
    parser.add_argument("out",type=Path)
    parser.add_argument("--index",type=int)
    args=parser.parse_args()
    if args.index is None:
        import sys, subprocess
        for j in range(len(SPLITS[args.split][0])):
            subprocess.run([sys.executable,"-u",__file__,args.split,str(args.out),"--index",str(j)],check=True)
    else:
        run(args.out/args.split,args.split,args.index)
