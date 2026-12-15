"""
src/inference/basic_sign_recognizer.py
======================================
Geometric 3D MediaPipe Holistic recognizer covering the basic signs from the
user's ASL reference chart (both 1-hand and 2-hand signs):

1-Hand Signs:
    - I LOVE YOU  (thumb + index + pinky extended; middle + ring curled)
    - WHERE       (only index extended; others curled)
    - NO          (index + middle extended/pinched; ring + pinky curled)
    - EAT         (bunched/curled fingers near mouth)
    - DRINK       (curved C-hand near mouth/chin)
    - HELLO       (open 5-finger hand near forehead/eye/temple)
    - THANK YOU   (open 5-finger hand near chin/mouth)
    - PLEASE      (open 5-finger hand over chest)
    - SORRY       (closed fist over chest)
    - YES         (closed fist held out near shoulder/side)

2-Hand Signs:
    - HELP        (closed fist / thumbs-up resting on open flat palm)
    - STOP        (two open flat hands meeting perpendicular)
    - PAIN        (both index fingers extended, pointing toward each other)
    - WHEN        (both index fingers extended, tips close/touching)
    - MORE        (both hands bunched/curled, fingertips close together)
    - WHAT        (both open hands held apart at chest/waist, palms up)
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.hypot(float(a[0] - b[0]), float(a[1] - b[1])))


def _finger_states(hand: np.ndarray) -> Dict[str, bool]:
    """Determine extension state of thumb, index, middle, ring, pinky from (21, 3) landmarks."""
    wrist = hand[0]

    thumb_extended = _dist2d(hand[4], hand[17]) > _dist2d(hand[3], hand[17]) * 1.15
    index_extended = _dist2d(hand[8], wrist) > _dist2d(hand[6], wrist) * 1.10
    middle_extended = _dist2d(hand[12], wrist) > _dist2d(hand[10], wrist) * 1.10
    ring_extended = _dist2d(hand[16], wrist) > _dist2d(hand[14], wrist) * 1.10
    pinky_extended = _dist2d(hand[20], wrist) > _dist2d(hand[18], wrist) * 1.10

    return {
        "thumb": thumb_extended,
        "index": index_extended,
        "middle": middle_extended,
        "ring": ring_extended,
        "pinky": pinky_extended,
    }


def _is_open_hand(s: Dict[str, bool]) -> bool:
    return s["index"] and s["middle"] and s["ring"] and s["pinky"]


def _is_fist_or_curled(s: Dict[str, bool]) -> bool:
    return (not s["index"]) and (not s["middle"]) and (not s["ring"]) and (not s["pinky"])


def _is_only_index(s: Dict[str, bool]) -> bool:
    return s["index"] and (not s["middle"]) and (not s["ring"]) and (not s["pinky"])


def _is_index_middle(s: Dict[str, bool]) -> bool:
    return s["index"] and s["middle"] and (not s["ring"]) and (not s["pinky"])


def recognize_basic_sign(raw_543: np.ndarray) -> Tuple[str, float]:
    """Recognize basic chart signs from a single (543, 3) MediaPipe Holistic frame."""
    lhand = raw_543[468:489]
    pose = raw_543[489:522]
    rhand = raw_543[522:543]

    l_present = bool(np.any(lhand != 0.0))
    r_present = bool(np.any(rhand != 0.0))

    if not l_present and not r_present:
        return "IDLE", 0.0

    # Pose reference points
    has_pose = bool(np.any(pose != 0.0))
    nose = pose[0] if (has_pose and bool(np.any(pose[0] != 0.0))) else np.array([0.5, 0.35, 0.0])
    mouth_y = (
        0.5 * (pose[9, 1] + pose[10, 1])
        if has_pose and (pose[9, 1] != 0 or pose[10, 1] != 0)
        else (nose[1] + 0.06)
    )
    sh_x = (
        0.5 * (pose[11, 0] + pose[12, 0])
        if has_pose and (pose[11, 0] != 0 or pose[12, 0] != 0)
        else 0.50
    )

    # ============================================================== #
    #  2-HAND SIGNS (HELP, STOP, PAIN, WHEN, MORE, WHAT)             #
    # ============================================================== #
    if l_present and r_present:
        sl = _finger_states(lhand)
        sr = _finger_states(rhand)

        l_open, r_open = _is_open_hand(sl), _is_open_hand(sr)
        l_fist, r_fist = _is_fist_or_curled(sl), _is_fist_or_curled(sr)
        l_idx, r_idx = _is_only_index(sl), _is_only_index(sr)
        l_im, r_im = _is_index_middle(sl), _is_index_middle(sr)

        wrist_dist = _dist2d(lhand[0], rhand[0])
        idx_tip_dist = _dist2d(lhand[8], rhand[8])

        # 1. HELP: one closed fist / thumbs-up + one open flat hand close together
        if (l_fist and r_open) or (r_fist and l_open):
            if wrist_dist < 0.32:
                return "HELP", 0.92

        # 2. PAIN / WHEN: both index fingers extended (others curled)
        if l_idx and r_idx:
            l_horiz = abs(float(lhand[8, 0] - lhand[5, 0])) > abs(float(lhand[8, 1] - lhand[5, 1]))
            r_horiz = abs(float(rhand[8, 0] - rhand[5, 0])) > abs(float(rhand[8, 1] - rhand[5, 1]))
            if idx_tip_dist < 0.12 and not (l_horiz and r_horiz):
                return "WHEN", 0.89
            return "PAIN", 0.90

        # 3. STOP vs WHAT: both hands open (5 fingers)
        if l_open and r_open:
            if wrist_dist < 0.24 or _dist2d(lhand[9], rhand[9]) < 0.18:
                return "STOP", 0.90
            return "WHAT", 0.87

        # 4. WHICH (both fists with thumbs pointing up) vs MORE (both hands bunched/curled)
        if l_fist and r_fist:
            l_thumb_up = sl["thumb"] and float(lhand[4, 1]) < float(lhand[2, 1]) - 0.02
            r_thumb_up = sr["thumb"] and float(rhand[4, 1]) < float(rhand[2, 1]) - 0.02
            if l_thumb_up and r_thumb_up:
                return "WHICH", 0.91
            if idx_tip_dist < 0.20 or wrist_dist < 0.25:
                return "MORE", 0.89

        # 5. NAME: both hands with index + middle extended touching/crossed
        if l_im and r_im:
            if idx_tip_dist < 0.20 or wrist_dist < 0.30:
                return "NAME", 0.90

    # ============================================================== #
    #  1-HAND SIGNS (I LOVE YOU, WHERE, NO, EAT, HELLO, THANK YOU,   #
    #                PLEASE, SORRY, YES)                              #
    # ============================================================== #
    if l_present and r_present:
        hand = lhand if lhand[0, 1] <= rhand[0, 1] else rhand
    elif l_present:
        hand = lhand
    else:
        hand = rhand

    s = _finger_states(hand)
    wrist = hand[0]
    index_tip = hand[8]
    thumb_tip = hand[4]
    t, i, m, r, p = s["thumb"], s["index"], s["middle"], s["ring"], s["pinky"]

    # 1. I LOVE YOU: thumb + index + pinky extended; middle + ring curled
    if t and i and (not m) and (not r) and p:
        return "I LOVE YOU", 0.95

    # 1b. A (chart shaka shape): thumb + pinky extended; index + middle + ring curled
    if t and (not i) and (not m) and (not r) and p:
        return "A", 0.90

    # 2. ONLY INDEX: IS (near mouth) vs SAME (horizontal) vs WHERE (vertical)
    if i and (not m) and (not r) and (not p):
        if abs(float(index_tip[1]) - mouth_y) <= 0.10 and abs(float(index_tip[0]) - float(nose[0])) < 0.14:
            return "IS", 0.91
        is_horiz = abs(float(index_tip[0]) - float(wrist[0])) > abs(float(index_tip[1]) - float(wrist[1])) * 1.15
        if is_horiz:
            return "SAME", 0.90
        return "WHERE", 0.92

    # 3. INDEX + MIDDLE: K (horizontal) vs V (spread vertical) vs NO (pinched/together)
    if i and m and (not r) and (not p):
        is_horiz = abs(float(index_tip[0]) - float(wrist[0])) > abs(float(index_tip[1]) - float(wrist[1])) * 1.15
        if is_horiz:
            return "K", 0.89
        spread = _dist2d(hand[8], hand[12])
        if spread >= 0.045 and _dist2d(thumb_tip, index_tip) >= 0.05:
            return "V", 0.91
        return "NO", 0.88

    # 4. FIST / CURLED: NOT vs EAT vs DRINK vs SORRY vs YES
    if (not i) and (not m) and (not r) and (not p):
        hand_y = float(wrist[1])
        # Thumb extended out from under chin/neck -> NOT
        if t and hand_y <= mouth_y + 0.18 and abs(float(wrist[0]) - float(nose[0])) < 0.22:
            return "NOT", 0.90

        # Near mouth/nose -> EAT (pinched) or DRINK (C-shape)
        if abs(float(index_tip[1]) - mouth_y) <= 0.12 and abs(float(index_tip[0]) - float(nose[0])) < 0.18:
            if _dist2d(thumb_tip, index_tip) < 0.06:
                return "EAT", 0.89
            return "DRINK", 0.86

        # Fist over chest -> SORRY
        if hand_y > mouth_y + 0.08 and abs(float(wrist[0]) - sh_x) < 0.18:
            return "SORRY", 0.88

        # Fist held out/up -> YES
        return "YES", 0.88

    # 5. OPEN 5-FINGER HAND: HELLO vs THANK YOU vs PLEASE vs STOP
    if i and m and r and p:
        hand_y = float(wrist[1])
        tip_y = min(float(index_tip[1]), float(hand[12, 1]))

        # Near forehead / temple / eye / beside head -> HELLO
        # (Wrist can be at cheek/chin/shoulder level as long as fingertips reach nose/eye height)
        if tip_y <= float(nose[1]) + 0.04 and hand_y <= mouth_y + 0.18:
            if abs(float(wrist[0]) - float(nose[0])) >= 0.06 or hand_y <= mouth_y + 0.02:
                return "HELLO", 0.93

        # Near chin / mouth level (centered) -> THANK YOU
        if hand_y > mouth_y + 0.02 and abs(hand_y - mouth_y) <= 0.14 and abs(float(wrist[0]) - float(nose[0])) < 0.18:
            return "THANK YOU", 0.90

        # Centered over chest -> PLEASE
        if hand_y > mouth_y + 0.08 and abs(float(wrist[0]) - sh_x) < 0.24:
            return "PLEASE", 0.90

        # Open palm held out -> STOP
        return "STOP", 0.85

    return "IDLE", 0.25
