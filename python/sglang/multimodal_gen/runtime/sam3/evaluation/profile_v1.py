"""The seven task paths shared by all five inputs in the RLE infra profile."""

from __future__ import annotations

import copy

TASKS = {
    "concept_text": "文本概念分割",
    "concept_box": "示例框概念分割",
    "instance_point": "单点实例分割",
    "instance_box": "单框实例分割",
    "concept_text_box": "文本＋示例框概念分割",
    "instance_box_posneg": "框＋正负点实例分割",
    "instance_multi_box": "双框、双实例分割",
}


def build_cases(samples):
    """Make explicit cases; a single CLI invocation still selects only one."""
    cases = []
    for task, title in TASKS.items():
        for sample in samples:
            primary = sample["objects"][0]
            concept = task.startswith("concept_")
            request = {"mode": "concept" if concept else "instance", "outputs": ["rle"]}
            if concept:
                prompt = {}
                if task in {"concept_text", "concept_text_box"}:
                    prompt["text"] = sample["concept"]
                if task in {"concept_box", "concept_text_box"}:
                    prompt["boxes"] = [{"box": primary["box"], "label": 1}]
                request["prompt"] = prompt
                request["threshold"] = 0.5
            else:
                selected = (
                    sample["objects"] if task == "instance_multi_box" else [primary]
                )
                objects = []
                for target in selected:
                    obj = {"id": target["id"]}
                    if task in {
                        "instance_box",
                        "instance_box_posneg",
                        "instance_multi_box",
                    }:
                        obj["box"] = target["box"]
                    if task in {"instance_point", "instance_box_posneg"}:
                        obj["points"] = [target["positive_point"]]
                        obj["point_labels"] = [1]
                    if task == "instance_box_posneg":
                        obj["points"].append(sample["background_point"])
                        obj["point_labels"].append(0)
                    if sample["media"] == "video":
                        obj["frame"] = 0
                    objects.append(obj)
                request.update(objects=objects, multimask=False)
            if sample["media"] == "video":
                request["scenes"] = [[0, sample["expected_input"]["frames"]]]
            count = len(request.get("objects", []))
            case = {
                "id": f"{sample['media']}_{task}_{sample['id']}",
                "media": sample["media"],
                "task": task,
                "sample": sample["id"],
                "profile": "infra_v1_rle",
                "tier": "performance",
                "description": f"{title} / {sample['id']}",
                "target": (
                    sample["concept"]
                    if concept
                    else "; ".join(obj["name"] for obj in sample["objects"][:count])
                ),
                "asset": sample["asset"],
                "expected_input": sample["expected_input"],
                "request": request,
                "expect_nonempty_initial_masks": True,
                # These anchors audit output semantics, including box-only cases.
                # Only coordinates in `request` are sent to the model.
                "prompt_audit": {
                    "objects": sample["objects"],
                    "background_point": sample["background_point"],
                    "review_note": sample["review_note"],
                },
            }
            if not concept:
                case["expected_object_count"] = count
            cases.append(copy.deepcopy(case))
    return cases


def validate_profile(document):
    """Reject missing task/sample pairs and accidental prompt drift."""
    samples = document["samples"]
    if len(samples) != 5 or len({item["id"] for item in samples}) != 5:
        raise ValueError("The v1 profile requires five distinct samples")
    if sorted(item["media"] for item in samples) != ["image"] * 3 + ["video"] * 2:
        raise ValueError("The v1 profile requires three images and two videos")
    for sample in samples:
        width, height = (sample["expected_input"][key] for key in ("width", "height"))
        if [obj["id"] for obj in sample["objects"]] != [1, 2]:
            raise ValueError("Each sample must define distinct object IDs 1 and 2")
        boxes = []
        for obj in sample["objects"]:
            x0, y0, x1, y1 = obj["box"]
            x, y = obj["positive_point"]
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError(f"Invalid box in {sample['id']}")
            if not (x0 < x < x1 and y0 < y < y1):
                raise ValueError(
                    f"Foreground point must lie inside its box: {sample['id']}"
                )
            boxes.append(obj["box"])
        if boxes[0] == boxes[1]:
            raise ValueError("The two instance boxes must select different targets")
        x, y = sample["background_point"]
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"Background point outside {sample['id']}")
        if any([x, y] == obj["positive_point"] for obj in sample["objects"]):
            raise ValueError("Foreground and background coordinates must differ")
    if document["cases"] != build_cases(samples):
        raise ValueError(
            "Cases differ from the reviewed sample/task matrix; rebuild explicitly"
        )
    if len(document["cases"]) != 35:
        raise ValueError("The v1 profile must contain exactly 35 cases")
