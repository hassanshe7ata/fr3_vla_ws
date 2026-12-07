"""Live (causal) sub-task tracker for the peg-in-hole task: the same cues as sim/tools/label_rules.py, using only the present values.

    tracker = StepTracker(block_xy, peg0_xyz)            # peg0 = the peg's pose right after the reset
    name = tracker.update(finger_width_m, peg_xyz)        # one of ORDER; also tracker.instruction(task) -> "<task>. Step: <sub-task>"
The sub-task is ONE WORD (approaching, grabbing, lifting, carrying, aligning, inserting, releasing, retracting).
Oracle in simulation (true peg pose from the twin, block position from the layout): it supplies the step the policy was trained to be told.
It is stateless except for the smallest finger width seen since the hand closed (the held width), so it follows a policy that drops the peg
or retries (it goes back to "approach"/"grasp" instead of staying in a later step).
"""
import numpy as np

ORDER = ["approach", "grasp", "lift", "carry", "align", "insert", "release", "retract"]
SUBTASKS = {"approach": "approaching", "grasp": "grabbing", "lift": "lifting", "carry": "carrying", "align": "aligning", "insert": "inserting", "release": "releasing", "retract": "retracting"}
CLOSED_BELOW = 0.050        # finger width (m): below this the hand is closing / closed
OPEN_ABOVE = 0.055          # back open
HOVER_Z = 0.1025            # peg centre height (m): the demonstrator's hover is 104.3 mm +- 1; below it the peg is being inserted
NEAR_HOLE = 0.010           # peg axis within 10 mm of the hole axis
SEATED = 0.004              # within 4 mm of the hole axis and within 3 mm of its resting height = in the hole


class StepTracker:
    def __init__(self, block_xy, peg0_xyz):
        self.block, self.peg0 = np.asarray(block_xy, float), np.asarray(peg0_xyz, float)
        self.held = None

    def update(self, width, peg):
        peg = np.asarray(peg, float)
        d = float(np.linalg.norm(peg[:2] - self.block))
        move = float(np.linalg.norm(peg[:2] - self.peg0[:2]))
        z = float(peg[2])
        low = z < self.peg0[2] + 0.003
        closed = width < CLOSED_BELOW
        if closed:
            self.held = width if self.held is None else min(self.held, width)
        seated = d < SEATED and low
        if seated:
            if width >= OPEN_ABOVE:
                return "retract"
            if self.held is not None and width > self.held + 0.003:
                return "release"
            return "insert"
        if not closed:
            self.held = None
            return "approach"
        if z < self.peg0[2] + 0.005 and move < 0.010:
            return "grasp"
        if d >= NEAR_HOLE:
            return "lift" if move < 0.010 else "carry"
        return "insert" if z < HOVER_Z else "align"

    @staticmethod
    def instruction(task, name):
        return f"{task}. Step: {SUBTASKS[name]}"
