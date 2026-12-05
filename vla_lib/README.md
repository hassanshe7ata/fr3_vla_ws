# `vla` CLI

Runs inside the `fr3_vla` container, or from a host terminal (it `docker exec`s into the running container).
`VLA_HOST=1` runs commands on the host's own ROS 2 Jazzy instead (simulator and tests need no container).

```text
Run the system
  vla sim [trajectory|stream]            GPU-free closed loop: fake FR3 + fake cameras + mock policy
  vla run-blend|rb [SRC] [MODE]          policy + bridge, seam blending  (SRC: crisp|realsense|sim)
  vla run-rtc|rr   [SRC] [MODE]          policy + bridge, LeRobot RTC    (MODE: trajectory|stream)
  vla sup                                supervisor UI http://localhost:8080: VLA ON / STOP / instruction / health
  vla mode on|off  |  vla stop           the same gate from a terminal (the supervisor still checks readiness)
  vla home [--dry-run] [--speed 0.2]     arm to the VLA ready pose through the safety gate, gripper open 0.06 m
  vla instruct "<text>"                  language instruction (latched)
Observe
  vla inputs|in [--once] | in png [DIR]  cameras, joints, instruction, mode, readiness
  vla chunks [--once] [--debug]          action chunks, latency, bridge decisions
Record and convert (lab)
  vla rec [--demo] [--setup real_lab]    start the recorder for a session
  vla rec start "<task>" | stop | fail | discard | status
  vla convert|conv [--dry-run] [--demo]  validate + label raw episodes -> LeRobotDataset v3.0
  vla viz-demo|vd [EP] [--port 9091]     Rerun viewer of a converted dataset
Tools
  vla cam-tune d435|d405 [--roi X,Y,W,H] [--exposure-roi X,Y,W,H] [--write]
                                         find + lock exposure / gain / white balance under the lab light
  vla gripper <open|close|grasp|move M>  Isaac Sim gripper (publishes /isaac_joint_commands directly: sim only)
  vla test-inputs [--offline]            fixed-seed input sensitivity test (GPU)
  vla test                               unit + end-to-end tests (no GPU)
```
Environment: `VLA_MODEL_ID` (FR3 checkpoint), `VLA_POLICY_ARGS` (e.g. `"--num-steps 5 --rate-hz 5"`),
`VLA_CONTAINER` (default `fr3_vla`), `FR3_SETUP` / `FR3_OPERATOR` (stored in each episode's metadata).

Lab workflow: [../documentation/LAB_RECORDING.md](../documentation/LAB_RECORDING.md).
