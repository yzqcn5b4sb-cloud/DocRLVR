"""Prompt templates transcribed from the paper's appendix figures."""

from __future__ import annotations

GPR_SYSTEM_PROMPT = """You are provided with a full set of page images extracted from one complete document; all pages are randomly shuffled.
Task:
Examine textual content and layout continuity across all pages to infer the original sequential reading order of the whole document.
Format your final output as an ordered list of image IDs wrapped within <answer>.
Answer format example:
<answer>[2, 1, 3]</answer>"""

GPR_USER_INTRO = """You are given document page visuals in shuffled order, all belonging to the same complete document.
"""
GPR_USER_OUTRO = """Analyze the textual context and layout coherence across all pages within <think>, then output the restored original logical order enclosed within <answer> as specified above."""

VPL_SYSTEM_PROMPT = """You are provided with a set of document page images and one target visual snippet.
Task:
Check all document pages to verify if the exact target snippet appears within any page region.
If the snippet exists: output the matched page ID and normalized bounding box coordinates [x1, y1, x2, y2] (all values range between 0 and 1000).
If no matching snippet is found in all pages, return unanswerable.
Answer format example:
<answer>
{\"answerable\": true, \"page_id\": \"Image 2\", \"bbox\": [120, 350, 460, 520]}
</answer>
<answer>
{\"answerable\": false, \"page_id\": null, \"bbox\": null}
</answer>"""

VPL_USER_INTRO = """You are given multiple document page visuals:
"""
VPL_USER_QUERY_LABEL = "[Query snippet]: <image>\n"
VPL_USER_OUTRO = """Locate the query snippet over all provided pages within <think>, then output the matching results enclosed within <answer> as specified."""


def build_gpr_user_prompt(num_pages: int) -> str:
    if num_pages < 2:
        raise ValueError("GPR requires at least two pages")
    lines = [GPR_USER_INTRO.rstrip()]
    lines.extend(f"[Image {i}]: <image>" for i in range(1, num_pages + 1))
    lines.append(GPR_USER_OUTRO)
    return "\n".join(lines)


def build_vpl_user_prompt(num_pages: int) -> str:
    if num_pages < 1:
        raise ValueError("VPL requires at least one visible page")
    lines = [VPL_USER_INTRO.rstrip()]
    lines.extend(f"[Image {i}]: <image>" for i in range(1, num_pages + 1))
    lines.append(VPL_USER_QUERY_LABEL.rstrip())
    lines.append(VPL_USER_OUTRO)
    return "\n".join(lines)


def make_chat_prompt(task: str, num_pages: int) -> list[dict[str, str]]:
    """Return verl-compatible chat messages; image payloads live in `images`."""
    if task == "gpr":
        system, user = GPR_SYSTEM_PROMPT, build_gpr_user_prompt(num_pages)
    elif task == "vpl":
        system, user = VPL_SYSTEM_PROMPT, build_vpl_user_prompt(num_pages)
    else:
        raise ValueError(f"Unknown task: {task}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
