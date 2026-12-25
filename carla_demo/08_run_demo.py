"""
TrajPilot CityFlow - Stage 08: Master Live Interactive CARLA Demonstration
Assembles the complete pipeline into a robust, synchronized real-time demonstration.
"""

import sys
import time
import math
from pathlib import Path
from collections import deque
import numpy as np

# Ensure module imports work regardless of working directory
DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import importlib
mod_00 = importlib.import_module("00_environment_check")
mod_03 = importlib.import_module("03_connect_carla")
mod_04 = importlib.import_module("04_spawn_scene")
mod_05 = importlib.import_module("05_feature_engine")
mod_06 = importlib.import_module("06_live_inference")
mod_07 = importlib.import_module("07_visualization")

connect_carla = mod_03.connect_carla
CarlaScene = mod_04.CarlaScene
CarlaFeatureEngine = mod_05.CarlaFeatureEngine
TrajPilotInferenceEngine = mod_06.TrajPilotInferenceEngine
CarlaVisualizer = mod_07.CarlaVisualizer


def run_demo(max_frames=1000, fps=10, evidence=None, residual=False):
    print("=" * 78)
    print("TRAJPILOT CITYFLOW | 08 - LIVE CARLA DEMONSTRATION")
    print("=" * 78)

    # 1. Environment preflight
    if not mod_00.run_checks(residual=residual):
        print("[ABORT] Preflight environment check failed.")
        raise RuntimeError("Preflight failed")

    # 2. Connect to CARLA
    client, world, tm, original_settings = connect_carla(fps=fps)
    
    scene = visualizer = None
    try:
        scene = CarlaScene(world, tm, num_npcs=15)
        feature_engine = CarlaFeatureEngine(fps=fps, history_len=30)
        if residual:
            import torch
            from residual import ResidualGRU, prepare
            torch.set_num_threads(1)
            model = ResidualGRU()
            model.load_state_dict(torch.load(DEMO_DIR/"town10_residual.pt", weights_only=True, map_location="cpu"))
            model.eval()
            poses = deque(maxlen=30)
            inference_engine = TrajPilotInferenceEngine
        else:
            inference_engine = TrajPilotInferenceEngine()
        visualizer = CarlaVisualizer()
        past_breadcrumbs = deque(maxlen=20)
        records = []
        if evidence:
            import pygame, csv
            evidence.mkdir(parents=True, exist_ok=True)
            print("Versions", client.get_client_version(), client.get_server_version(), world.get_map().name)
            if client.get_server_version() != "0.9.16":
                raise RuntimeError("Expected CARLA 0.9.16")
        # 3. Spawn Ego & Scene Actors
        ego_veh, camera_sensor = scene.spawn()

        print("\nStarting live inference loop (Press ESC or Q on visualization window to exit)...")
        print("-" * 78)

        frame_count = 0
        t_last = time.perf_counter()

        while frame_count < max_frames:
            # Advance simulation by exactly one synchronous tick.
            simulation_frame = world.tick()
            frame_count += 1

            # Update features on every simulation tick, even if a camera frame is late.
            # Skipping feature updates when images time out would silently stretch dt.
            all_actors = world.get_actors()
            current_feats, meta_dict = feature_engine.update(ego_veh, all_actors)
            history_16 = feature_engine.model_history() if feature_engine.is_history_ready() else None

            # Do not infer from get_history_array()'s repeated-first-frame warm-up padding.
            history_ready = feature_engine.is_history_ready()
            pred_rel_traj = None
            latency_ms = None
            screen_pred_points = []

            if residual:
                tf = ego_veh.get_transform()
                poses.append([tf.location.x, tf.location.y, tf.rotation.yaw])
            if history_ready:
                if residual:
                    start = time.perf_counter()
                    x, cv, _ = prepare(np.asarray(poses))
                    with torch.inference_mode():
                        result = cv + model(torch.from_numpy(x)[None])[0].numpy()
                    if np.linalg.norm(cv[-1])/3 < .5:
                        result.fill(0)
                    pred_rel_traj = result * [1, -1]
                    latency_ms = (time.perf_counter()-start)*1000
                else:
                    pred_rel_traj, latency_ms = inference_engine.predict(history_16)

                # Project predictions relative to the current ego pose.
                ego_tf = ego_veh.get_transform()
                # Use motion heading when the last displacement resolves direction.
                if not residual and history_16[-1, 2] > 1.0:
                    ego_tf.rotation.yaw = math.degrees(math.atan2(-history_16[-1, 1], history_16[-1, 0]))
                world_pred_points = inference_engine.project_to_world(pred_rel_traj, ego_tf)
                screen_pred_points = inference_engine.project_to_camera_pixels(
                    world_pred_points, camera_sensor
                )
            else:
                ego_tf = ego_veh.get_transform()

            # Match the camera image to the exact simulation frame. If unavailable,
            # render the HUD without an image instead of pairing stale pixels with current telemetry.
            frame_id, rgb_image = scene.get_image_for_frame(
                simulation_frame, timeout=0.5
            )
            if frame_id != simulation_frame:
                rgb_image = None

            # Record and project past breadcrumbs
            past_breadcrumbs.append(ego_tf.location)
            screen_past_points = inference_engine.project_to_camera_pixels(list(past_breadcrumbs), camera_sensor)

            # Calculate live FPS
            t_now = time.perf_counter()
            live_fps = 1.0 / max(t_now - t_last, 1e-4)
            t_last = t_now

            # Telemetry dictionary
            telemetry = {
                "fps": live_fps,
                "latency_ms": latency_ms,
                "prediction_ready": history_ready,
                "history_frames": len(feature_engine.feature_history),
                "history_required": feature_engine.history_len,
                "device": "CPU" if residual else str(inference_engine.device).upper(),
                "residual": residual,
                "speed": float(current_feats[2]),  # speed_derived (m/s)
                "num_vehicles": len(scene.npc_vehicles) + 1
            }

            # Render frame
            running = visualizer.render_frame(
                rgb_image=rgb_image,
                pred_screen_points=screen_pred_points,
                past_screen_points=screen_past_points,
                telemetry=telemetry,
                features_metadata=meta_dict
            )

            if evidence:
                if history_ready != (frame_count >= 30):
                    raise RuntimeError("History mismatch")
                if history_ready and (pred_rel_traj.shape != (30, 2) or not np.isfinite(pred_rel_traj).all()):
                    raise RuntimeError("Invalid model output")
                records.append(dict(model="residual" if residual else "frozen", tick=frame_count, frame=simulation_frame,
                                    x=ego_tf.location.x, y=ego_tf.location.y, yaw=ego_tf.rotation.yaw,
                                    camera=int(rgb_image is not None), inference=int(history_ready),
                                    speed_mps=telemetry["speed"], latency_ms=latency_ms,
                                    features=sum(m.available for m in meta_dict.values()),
                                    endpoint_x=pred_rel_traj[-1, 0] if history_ready else None,
                                    endpoint_y=pred_rel_traj[-1, 1] if history_ready else None))
                if history_ready:
                    for k, point in enumerate(world_pred_points, 1):
                        records[-1][f"x{k}"] = point.x
                        records[-1][f"y{k}"] = point.y
                if history_ready and rgb_image is not None and (frame_count % 50 == 0 or frame_count == max_frames):
                    pygame.image.save(visualizer.screen, str(evidence / f"frame{frame_count}.png"))
            if not running:
                print("Exit requested by user.")
                break

            if frame_count % 50 == 0:
                avail_count = sum(1 for m in meta_dict.values() if m.available)
                latency_text = f"{latency_ms:.2f} ms" if latency_ms is not None else "not run (history warm-up)"
                prediction_text = "READY" if history_ready else f"WARM-UP {len(feature_engine.feature_history)}/{feature_engine.history_len}"
                print(f"[Frame {frame_count:4d}] FPS: {live_fps:4.1f} | Prediction: {prediction_text} | Latency: {latency_text} | Features: {avail_count}/16 | Speed: {telemetry['speed']*3.6:4.1f} km/h")

    except Exception as e:
        print(f"\n[ERROR] Demo interrupted by exception: {e}")
        import traceback
        traceback.print_exc()
        raise

    finally:
        print("\nRestoring simulator and tearing down session...")
        cleanup_error = None
        ego_veh = None
        camera_sensor = None
        all_actors = None
        try:
            visualizer.close()
        except Exception:
            pass
        try:
            if scene is not None:
                scene.destroy()
            world.tick()
        except Exception as ex:
            cleanup_error = ex
        try:
            if tm is not None:
                tm.set_synchronous_mode(False)
        except Exception:
            cleanup_error = RuntimeError('Traffic manager restore failed')
        try:
            world.apply_settings(original_settings)
            print("Restored original CARLA settings.")
        except Exception as ex:
            cleanup_error = ex
        if cleanup_error:
            raise cleanup_error
    if evidence:
        if len(records) != max_frames or max_frames < 30 or not any(r["camera"] and r["inference"] for r in records):
            raise RuntimeError("Incomplete live evidence")
        with (evidence / "ticks.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[-1])
            writer.writeheader()
            writer.writerows(records)
    print("Demo completed.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--residual", action="store_true", help="Use the CARLA-adapted GRU")
    args = parser.parse_args()
    run_demo(args.frames, evidence=args.evidence, residual=args.residual)
