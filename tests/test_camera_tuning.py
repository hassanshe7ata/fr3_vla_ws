"""Camera tuner: selection rules, YAML locking, and an end-to-end run against the fake cameras' photometric model."""

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from fr3_vla_core.camera_tuning import Metrics, choose_exposure_gain, grey_error, image_metrics, write_yaml_values

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def M(mean, clipped=0.0):
    return Metrics(mean=mean, p995=mean, clipped=clipped, dark=0.0, sharpness=0.0)


def test_shortest_exposure_and_lowest_gain_that_reach_target():
    trials = [(100, 0, M(40)), (100, 16, M(80)), (100, 32, M(120)), (100, 48, M(160)), (200, 0, M(90))]
    c = choose_exposure_gain(trials, target_mean=110)
    assert (c.exposure, c.gain, c.reached_target) == (100, 32, True)


def test_never_picks_a_clipping_setting():
    trials = [(100, 0, M(60)), (100, 16, M(115, clipped=0.05)), (200, 0, M(100))]
    c = choose_exposure_gain(trials, target_mean=110)
    assert (c.exposure, c.gain, c.reached_target) == (200, 0, False) and "add light" in c.note
    c = choose_exposure_gain([(100, 0, M(200, 0.1)), (100, 8, M(230, 0.3))])
    assert c.gain == 0 and "clipping at every setting" in c.note


def test_metrics_and_grey_error():
    img = np.full((20, 20, 3), 100, np.uint8)
    img[0, 0] = 255
    m = image_metrics([img])
    assert m.clipped == pytest.approx(1 / 400) and 99 < m.mean < 101
    tinted = img.copy()
    tinted[..., 2] = 130
    assert grey_error([img], (5, 5, 10, 10))[0] == pytest.approx(0.0)
    assert grey_error([tinted], (5, 5, 10, 10))[0] == pytest.approx(0.3)


def test_yaml_lock_keeps_comments_and_uncomments(tmp_path):
    p = tmp_path / "cam.yaml"
    p.write_text("a.gain: 64   # keep me\n# a.white_balance: 4600.0\nother: 1\n")
    write_yaml_values(str(p), {"a.gain": 32, "a.white_balance": 5200.0, "a.enable_auto_exposure": False})
    t = p.read_text()
    assert "a.gain: 32   # keep me" in t
    assert "\na.white_balance: 5200.0" in t and "# a.white_balance" not in t
    assert "a.enable_auto_exposure: false" in t and "other: 1" in t


def test_tuner_against_fake_cameras(tmp_path):
    pytest.importorskip("rclpy")
    env = dict(os.environ, ROS_DOMAIN_ID=str(random.randint(201, 230)), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
    cams = subprocess.Popen([sys.executable, os.path.join(REPO, "scripts/sim/fake_cameras.py"), "--light", "3", "--kelvin", "4400"],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(2.0)
        yaml_path = tmp_path / "d435.yaml"
        shutil.copy(os.path.join(REPO, "config/realsense/d435_overhead.yaml"), yaml_path)
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts/tools/tune_cameras.py"), "d435", "--node", "/fake_cameras",
                            "--roi", "40,40,120,120", "--target-mean", "40", "--frames", "2", "--settle", "0.2",
                            "--gain-step", "2", "--wb-step", "2", "--write", "--yaml", str(yaml_path), "--out-dir", str(tmp_path)],
                           env=env, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        rep = json.load(open(next(tmp_path.glob("d435_*.json"))))
        v = rep["values"]
        assert rep["reached_target"] and v["rgb_camera.exposure"] == 100 and v["rgb_camera.gain"] == 32
        assert v["rgb_camera.white_balance"] == 4400.0  # the scene's colour temperature
        assert rep["final_metrics"]["clipped"] <= 0.002
        y = yaml_path.read_text()
        assert "rgb_camera.gain: 32" in y and "rgb_camera.white_balance: 4400.0" in y and "# tune once under the lab light" in y
    finally:
        cams.send_signal(signal.SIGINT)
        cams.wait(timeout=10)
