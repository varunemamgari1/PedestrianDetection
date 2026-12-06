"""Suspicious-activity rules in detection.py: image_rule_flags, video_rule_flags, risk_level."""
import pytest

import detection as D


def P(x1, y1, x2, y2, label="person", score=0.9):
    return D.Detection(label, score, [x1, y1, x2, y2])


def types(flags):
    return [f["type"] for f in flags]


# ------------------------------------------------------------------ crowd
@pytest.mark.parametrize("n,expected", [(D.CROWD_MIN - 1, None), (D.CROWD_MIN, "low"), (2 * D.CROWD_MIN, "medium")])
def test_crowd_threshold(n, expected):
    people = [P(10 + 30 * i, 100, 30 + 30 * i, 200) for i in range(n)]
    crowd = [f for f in D.image_rule_flags(people, 2000, 1000) if f["type"] == "crowd"]
    assert (crowd[0]["severity"] if crowd else None) == expected


# ------------------------------------------------------------------ unattended bag
def test_bag_with_no_people():
    f = D.image_rule_flags([P(100, 100, 150, 150, "suitcase")], 640, 480)
    assert types(f) == ["unattended_bag"] and "no person in view" in f[0]["detail"]


def test_bag_next_to_owner_not_flagged():
    dets = [P(100, 100, 160, 300), P(165, 240, 200, 290, "backpack")]
    assert "unattended_bag" not in types(D.image_rule_flags(dets, 640, 480))


def test_bag_far_from_everyone_flagged():
    dets = [P(10, 100, 60, 300), P(500, 250, 540, 290, "handbag")]
    f = D.image_rule_flags(dets, 640, 480)
    assert types(f) == ["unattended_bag"] and "one body length" in f[0]["detail"]


# ------------------------------------------------------------------ weapon-like
@pytest.mark.parametrize("label,severity", [("knife", "medium"), ("scissors", "medium"), ("baseball bat", "low")])
def test_weapon_like_objects(label, severity):
    f = D.image_rule_flags([P(100, 100, 150, 140, label)], 640, 480)
    assert types(f) == ["weapon_like_object"] and f[0]["severity"] == severity and label in f[0]["detail"]


def test_ordinary_objects_not_flagged():
    dets = [P(10, 10, 50, 50, "cup"), P(60, 60, 200, 120, "car"), P(300, 100, 340, 200)]
    assert D.image_rule_flags(dets, 640, 480) == []


# ------------------------------------------------------------------ possible fall
def test_wide_person_box_flagged_as_fall():
    f = D.image_rule_flags([P(200, 300, 400, 380)], 1000, 800)
    assert types(f) == ["possible_fall"] and f[0]["severity"] == "medium"


@pytest.mark.parametrize("box,why", [
    ((0, 300, 200, 380), "touches the left edge"),
    ((200, 300, 400, 799), "touches the bottom edge"),
    ((50, 100, 800, 400), "close-up wider than 60% of the frame"),
    ((300, 300, 340, 318), "too small to judge"),
    ((300, 200, 360, 400), "taller than wide (standing)"),
])
def test_fall_rule_exclusions(box, why):
    assert "possible_fall" not in types(D.image_rule_flags([P(*box)], 1000, 800)), why


def test_rules_accept_dict_detections():
    dets = [{"label": "knife", "score": 0.7, "box": [1, 1, 20, 20]}, {"label": "person", "score": 0.9, "box": [200, 300, 400, 380]}]
    assert sorted(types(D.image_rule_flags(dets, 1000, 800))) == ["possible_fall", "weapon_like_object"]


# ------------------------------------------------------------------ video rules
def _report(**kw):
    rep = {"params": {"radius_px": 144.0}, "events": [], "movement_events": [], "peak_people_in_frame": 2}
    rep.update(kw)
    return rep


def test_video_loitering_and_running_flags():
    rep = _report(events=[{"track_id": 4, "start_s": 2.0, "flagged_at_s": 12.0}],
                  movement_events=[{"track_id": 7, "t_s": 3.5, "speed_body_heights_per_s": 3.1}])
    f = D.video_rule_flags(rep)
    assert types(f) == ["running", "loitering"]  # sorted by time
    assert f[1]["severity"] == "medium" and f[1]["track_id"] == 4 and "144.0 px" in f[1]["detail"]
    assert f[0]["severity"] == "low" and "3.1" in f[0]["detail"]


def test_group_running_three_within_three_seconds():
    runs = [{"track_id": i, "t_s": t, "speed_body_heights_per_s": 3} for i, t in enumerate([10.0, 11.0, 12.5])]
    f = D.video_rule_flags(_report(movement_events=runs))
    g = [x for x in f if x["type"] == "group_running"]
    assert len(g) == 1 and g[0]["severity"] == "medium" and g[0]["time_s"] == 10.0


def test_no_group_running_when_spread_out():
    runs = [{"track_id": i, "t_s": t, "speed_body_heights_per_s": 3} for i, t in enumerate([1.0, 6.0, 12.0])]
    assert "group_running" not in types(D.video_rule_flags(_report(movement_events=runs)))


def test_video_crowd_uses_tracking_or_keyframe_peak():
    assert "crowd" in types(D.video_rule_flags(_report(peak_people_in_frame=D.CROWD_MIN)))
    rep = _report(peak_people_in_frame=None, scene={"peak_people_in_keyframe": D.CROWD_MIN * 2, "keyframes": []})
    crowd = [x for x in D.video_rule_flags(rep) if x["type"] == "crowd"]
    assert crowd[0]["severity"] == "medium"


def _scene(*kf):
    return {"peak_people_in_keyframe": 1, "keyframes": [{"t": t, "flags": fl} for t, fl in kf]}


def test_unattended_bag_in_two_keyframes_becomes_medium():
    bag = {"type": "unattended_bag", "severity": "low", "detail": "suitcase with no person in view"}
    f = D.video_rule_flags(_report(scene=_scene((5.0, [bag]), (15.0, [bag]), (25.0, []))))
    b = [x for x in f if x["type"] == "unattended_bag"][0]
    assert b["severity"] == "medium" and b["seen_at_s"] == [5.0, 15.0] and "2 keyframes" in b["detail"]


def test_single_keyframe_flags_keep_severity_and_times():
    fall = {"type": "possible_fall", "severity": "medium", "detail": "box wider than tall"}
    knife = {"type": "weapon_like_object", "severity": "medium", "detail": "knife"}
    f = D.video_rule_flags(_report(scene=_scene((8.0, [fall]), (9.0, [knife]))))
    assert types(f) == ["possible_fall", "weapon_like_object"]
    assert "(seen at 8.0 s)" in f[0]["detail"]


def test_keyframe_crowd_flags_not_duplicated():
    crowd = {"type": "crowd", "severity": "low", "detail": "8 people"}
    f = D.video_rule_flags(_report(peak_people_in_frame=1, scene=_scene((1.0, [crowd]))))
    assert "crowd" not in types(f)


def test_speech_flags_included_in_video_flags():
    speech = {"language": "en", "segments": [{"start": 3.0, "end": 4.0, "text": "Help me, call the police!"}]}
    assert "distress_speech" in types(D.video_rule_flags(_report(speech=speech)))


def test_quiet_video_has_no_flags():
    assert D.video_rule_flags(_report()) == []


@pytest.mark.parametrize("sev,expected", [([], "none"), (["low"], "low"), (["low", "high", "medium"], "high")])
def test_risk_level(sev, expected):
    assert D.risk_level([{"severity": s} for s in sev]) == expected
