#!/usr/bin/env python3
"""
PyBullet/gym-pybullet-drones:
"auto-takeoff" (simple z ramp) -> BODY-X velocity for N seconds -> zero-vel hold.
"""

import os, csv, math, time, argparse
import numpy as np

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
from gym_pybullet_drones.utils.utils import sync

def wrap_pi(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def yaw_from_obs(obs_row):
    """
    gym-pybullet-drones obs layout depends on env.
    In most Aviary envs: obs_row[0:3]=pos, obs_row[3:7]=quat (x,y,z,w) OR (w,x,y,z) depending.
    We'll try both safely.
    """
    q = obs_row[3:7]
    if len(q) != 4:
        return 0.0

    # Try assuming q = (x, y, z, w)
    x, y, z, w = q
    # yaw (Z) from quaternion
    siny_cosp = 2.0 * (w*z + x*y)
    cosy_cosp = 1.0 - 2.0 * (y*y + z*z)
    yaw1 = math.atan2(siny_cosp, cosy_cosp)

    # Try assuming q = (w, x, y, z)
    w2, x2, y2, z2 = q
    siny_cosp2 = 2.0 * (w2*z2 + x2*y2)
    cosy_cosp2 = 1.0 - 2.0 * (y2*y2 + z2*z2)
    yaw2 = math.atan2(siny_cosp2, cosy_cosp2)

    # Choose the one that’s finite (both usually are); keep yaw1 by default
    return yaw1 if math.isfinite(yaw1) else (yaw2 if math.isfinite(yaw2) else 0.0)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vx", type=float, default=0.3, help="BODY X velocity during RUN [m/s]")
    p.add_argument("--duration", type=float, default=10.0, help="RUN duration [s]")
    p.add_argument("--takeoff-alt", type=float, default=1.5, help="Takeoff altitude AGL [m]")
    p.add_argument("--ctrl-hz", type=int, default=48, help="Control frequency [Hz]")
    p.add_argument("--sim-hz", type=int, default=240, help="PyBullet frequency [Hz]")
    p.add_argument("--climb-vz-max", type=float, default=0.7, help="Max climb rate [m/s]")
    p.add_argument("--limit-v", type=float, default=2.0, help="Velocity cap [m/s]")
    p.add_argument("--gui", action="store_true", help="Enable PyBullet GUI")
    p.add_argument("--log-path", type=str, default="", help="CSV log path")
    return p.parse_args()

def main():
    args = parse_args()

    drone = DroneModel("cf2x")
    physics = Physics("pyb")
    num_drones = 1

    dt_ctrl = 1.0 / args.ctrl_hz
    dt_sim  = 1.0 / args.sim_hz

    # Environment initial position
    init_xyzs = np.array([[0.0, 0.0, 0.05]])   # start near ground
    init_rpys = np.array([[0.0, 0.0, 0.0]])

    env = VelocityAviary(
        drone_model=drone,
        num_drones=num_drones,
        initial_xyzs=init_xyzs,
        initial_rpys=init_rpys,
        physics=physics,
        neighbourhood_radius=10,
        pyb_freq=args.sim_hz,
        ctrl_freq=args.ctrl_hz,
        gui=args.gui,
        record=False,
        obstacles=False,
        user_debug_gui=False,
    )

    # Logging
    if not args.log_path:
        os.makedirs("results", exist_ok=True)
        args.log_path = os.path.join("results", f"velx_takeoff_{int(time.time())}.csv")
    f = open(args.log_path, "w", newline="")
    w = csv.writer(f)
    w.writerow(["t_sec","phase","cmd_vx","cmd_vy","cmd_vz","x","y","z","yaw","vx","vy","vz"])

    # Phase machine
    phase = "climb"
    run_t0 = None
    target_z = float(args.takeoff_alt)

    # Action format for VelocityAviary: [vx, vy, vz, (0..1) speed scaling]
    action = np.zeros((num_drones, 4))
    action[0, :] = [0.0, 0.0, 0.0, 0.99]

    START = time.time()
    t0 = START

    for i in range(int((args.duration + 30.0) * args.ctrl_hz)):  # extra time for hold
        # Step sim
        obs, reward, terminated, truncated, info = env.step(action)

        t = time.time() - t0

        # Read state (best-effort indices)
        o = obs[0]
        x, y, z = float(o[0]), float(o[1]), float(o[2])
        yaw = yaw_from_obs(o)
        # velocity often sits later in obs; if unknown, log NaNs
        vx = float(o[10]) if len(o) > 12 else float("nan")
        vy = float(o[11]) if len(o) > 12 else float("nan")
        vz = float(o[12]) if len(o) > 12 else float("nan")

        # ----- CLIMB: simple vertical velocity until z >= target_z -----
        if phase == "climb":
            dz = target_z - z
            vz_cmd = np.clip(dz / max(dt_ctrl, 1e-6), -args.climb_vz_max, args.climb_vz_max)
            # In this environment, positive z is "up", so climb is +vz
            action[0, :] = [0.0, 0.0, float(vz_cmd), 0.99]

            if abs(dz) < 0.12:
                phase = "run"
                run_t0 = time.time()
        # ----- RUN: BODY-X velocity -> WORLD (using yaw) -----
        elif phase == "run":
            t_run = time.time() - run_t0
            vx_body = float(np.clip(args.vx, -args.limit_v, args.limit_v))

            cy, sy = math.cos(yaw), math.sin(yaw)
            vx_w = float(np.clip(cy * vx_body, -args.limit_v, args.limit_v))
            vy_w = float(np.clip(sy * vx_body, -args.limit_v, args.limit_v))
            vz_w = 0.0

            action[0, :] = [vx_w, vy_w, vz_w, 0.99]

            if t_run >= args.duration:
                phase = "hold"
        # ----- HOLD: zero velocity -----
        else:
            action[0, :] = [0.0, 0.0, 0.0, 0.99]

        # Log
        w.writerow([f"{t:.6f}", phase,
                    action[0,0], action[0,1], action[0,2],
                    x, y, z, yaw, vx, vy, vz])
        f.flush()

        # Render + real-time-ish sync
        env.render()
        if args.gui:
            sync(i, START, env.CTRL_TIMESTEP)

    env.close()
    f.close()
    print(f"Saved log: {args.log_path}")

if __name__ == "__main__":
    main()
