"""
Helmet violation — a motorcycle rider without a detected helmet nearby.

Logic:
    For each track with class_name == "motorcycle", look for a "person"
    track whose bbox overlaps or sits on top of the motorcycle bbox.
    If found but no "helmet" class is detected near the person's head
    region, flag a violation.

NOTE: With the base COCO-trained YOLOv5, there is no "helmet" class.
      You would fine-tune or use a second classifier.  This module is
      structured so you can plug that in without changing the interface.
"""


def check_helmet(tracks: list[dict]) -> list[dict]:
    """
    Parameters
    ----------
    tracks : list[dict]
        Current confirmed tracks from DeepSORT.

    Returns
    -------
    list[dict]
        One entry per violation with keys:
        track_id, type, confidence, bbox
    """
    violations: list[dict] = []

    motorcycles = [t for t in tracks if t["class_name"] == "motorcycle"]
    persons = [t for t in tracks if t["class_name"] == "person"]
    helmets = [t for t in tracks if t["class_name"] == "helmet"]

    for mc in motorcycles:
        mx1, my1, mx2, my2 = mc["bbox"]

        # Find persons overlapping the motorcycle bbox
        for person in persons:
            px1, py1, px2, py2 = person["bbox"]
            if not _overlaps(mc["bbox"], person["bbox"]):
                continue

            # Check if any helmet bbox overlaps the upper half of the person
            head_region = [px1, py1, px2, py1 + (py2 - py1) * 0.35]
            has_helmet = any(
                _overlaps(head_region, h["bbox"]) for h in helmets
            )

            if not has_helmet:
                violations.append({
                    "track_id": mc["track_id"],
                    "type": "helmet",
                    "confidence": mc["confidence"],
                    "bbox": mc["bbox"],
                })
                break  # one violation per motorcycle

    return violations


def _overlaps(a: list, b: list) -> bool:
    """Check if two [x1,y1,x2,y2] boxes overlap."""
    return not (
        a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
    )
