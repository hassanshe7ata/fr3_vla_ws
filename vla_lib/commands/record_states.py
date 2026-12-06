#!/usr/bin/env python3
"""vla rec-states -- stage 1 of the two-stage recording on the digital twin: states only, no cameras.
Wraps scripts/nodes/state_recorder_node.py (see its docstring)."""
import sys

sys.path.insert(0, "/root/fr3_vla_ws/scripts/nodes")
sys.exit(__import__("state_recorder_node").main())
