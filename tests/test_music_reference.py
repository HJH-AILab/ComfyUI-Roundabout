"""ACE-Step 1.5 参考音频（`ace-step-1.5-turbo-ref`）守护测试。

背景：用户给的 1.0 m2m 工作流（参考音频 VAE 编码作初始 latent + denoise 0.3）
是另一套机制；1.5 的官方参考口径是 `ReferenceTimbreAudio` 把参考 latent 挂到
conditioning 上、`generate_audio_codes` 必须关。网关处置：新增 -ref 档（同骨架
+ 参考链），turbo 档声明 `route: reference_audio -> -ref`，音乐入口复用视频档的
参考接线/剪枝（单值 `reference_audio` 归一化成列表）。

覆盖：
    A. 注册：-ref 档加载、能力、槽位、模板不变量（generate_audio_codes=false、
       KSampler 正向走 202、负向直连 94）；
    B. 换档与校验：turbo 带 reference_audio -> -ref；yue2 带参考 -> 400；
       -ref 不传参考 -> 剪枝删 200/201/202、KSampler 正向复位到 94（直连）；
    C. toolinfo：turbo 的 reference_audio 标 applies + routed_to；-ref 生效；
       yue2 不生效且有原因。

    python tests/test_music_reference.py
"""
from __future__ import annotations

import asyncio
import copy
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 同 test_toolinfo.py：绕过 gateway/__init__ 的 PromptServer 挂接
if "rb_gateway" not in sys.modules:
    pkg = types.ModuleType("rb_gateway")
    pkg.__path__ = [str(ROOT / "gateway")]
    sys.modules["rb_gateway"] = pkg

from rb_gateway.config import settings  # noqa: E402
from rb_gateway.registry import registry, build_workflow  # noqa: E402
from rb_gateway.schemas import MusicGenerationRequest  # noqa: E402
from rb_gateway.errors import APIError  # noqa: E402
from rb_gateway import pipeline  # noqa: E402
from rb_gateway import toolinfo  # noqa: E402

registry.load(settings.models_file, settings.workflows_dir, settings.default_model)

passed = failed = 0


def check(label: str, cond: bool, detail: object = "") -> None:
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS  {label}")
    else:
        failed += 1
        print(f"  FAIL  {label}  {detail}")


print("=== [A] 注册与模板不变量 ===")
try:
    ref_spec = registry.resolve("ace-step-1.5-turbo-ref")
    check("-ref 档可解析", True)
except Exception as exc:  # noqa: BLE001
    check("-ref 档可解析", False, exc)
    raise SystemExit(1)

check("-ref mode=music", ref_spec.is_music, ref_spec.mode)
check("-ref 能力含 audio-to-music",
      "audio-to-music" in ref_spec.capabilities and "text-to-music" in ref_spec.capabilities,
      sorted(ref_spec.capabilities))
check("-ref 音频槽 = [200]，无聚合节点",
      (ref_spec.references or {}).get("audios") == ["200"]
      and "aggregator" not in (ref_spec.references or {}), ref_spec.references)
check("-ref slots[0].nodes = [201, 202]",
      ((ref_spec.references or {}).get("slots") or [{}])[0].get("nodes") == ["201", "202"],
      (ref_spec.references or {}).get("slots"))
check("turbo 档 route 声明 reference_audio -> -ref",
      registry.resolve("ace-step-1.5-turbo").route == {"reference_audio": "ace-step-1.5-turbo-ref"},
      registry.resolve("ace-step-1.5-turbo").route)

tpl = json.loads((ROOT / "workflows" / "audio_ace_step_music_ref.json").read_text(encoding="utf-8"))
check("模板 94.generate_audio_codes 固定 false",
      tpl["94"]["inputs"].get("generate_audio_codes") is False,
      tpl["94"]["inputs"].get("generate_audio_codes"))
check("模板 KSampler 正向走 202、负向直连 94",
      tpl["3"]["inputs"]["positive"] == ["202", 0] and tpl["3"]["inputs"]["negative"] == ["47", 0],
      tpl["3"]["inputs"])
check("模板参考链 200 -> 201(vae=106) -> 202(conditioning=94)",
      tpl["201"]["inputs"] == {"audio": ["200", 0], "vae": ["106", 0]}
      and tpl["202"]["inputs"] == {"conditioning": ["94", 0], "latent": ["201", 0]},
      (tpl["201"]["inputs"], tpl["202"]["inputs"]))
# 与 turbo 档同骨架：除 94 的开关与 3 的正向外，节点集只多参考链三节点
turbo_tpl = json.loads((ROOT / "workflows" / "audio_ace_step_music.json").read_text(encoding="utf-8"))
check("节点集 = turbo 档 + {200,201,202}",
      set(tpl) == set(turbo_tpl) | {"200", "201", "202"}, sorted(set(tpl) ^ set(turbo_tpl)))
diffs = [nid for nid in turbo_tpl if tpl.get(nid) != turbo_tpl[nid]]
check("除 94/3 外与 turbo 模板逐节点一致", diffs == ["3", "94"], diffs)


print("\n=== [B] 换档 / 校验 / 剪枝 ===")
turbo = registry.resolve("ace-step-1.5-turbo")
req_ref = types.SimpleNamespace(reference_audio="ref.mp3")
req_none = types.SimpleNamespace(reference_audio=None)
check("turbo 带 reference_audio -> 换档 -ref",
      registry.apply_route(turbo, req_ref).name == "ace-step-1.5-turbo-ref")
check("turbo 不带参考不换档", registry.apply_route(turbo, req_none) is turbo)
check("-ref 自身不声明 route（防递归）", not ref_spec.route, ref_spec.route)

# yue2 带参考 -> generate_music 入口 400（在 _run_once 之前，不碰 ComfyUI）
yue_req = MusicGenerationRequest(model="yue2-3b", prompt="pop", reference_audio="x.mp3")
try:
    asyncio.run(pipeline.generate_music(yue_req, client=None, request_id="t-yue"))
    check("yue2 带 reference_audio -> 400", False, "未抛错")
except APIError as exc:
    check("yue2 带 reference_audio -> 400", exc.param == "reference_audio", (exc.param, exc.message))
except Exception as exc:  # noqa: BLE001 - 其他异常说明校验没挡在前面
    check("yue2 带 reference_audio -> 400", False, repr(exc))

# 无参考时剪枝：删 200/201/202 且 KSampler 正向复位到 94
values = pipeline.build_music_values(
    MusicGenerationRequest(model="ace-step-1.5-turbo-ref", prompt="pop", duration=8, seed=1),
    ref_spec, "pop")
wf = build_workflow(ref_spec, values)
check("注入前含参考链", all(n in wf for n in ("200", "201", "202")))
dropped = pipeline._prune_unused_references(wf, ref_spec, req_none)
check("无参考剪掉 3 个节点", dropped == 3 and not any(n in wf for n in ("200", "201", "202")), dropped)
check("剪枝后 KSampler 正向复位到 94（不悬空）",
      wf["3"]["inputs"]["positive"] == ["94", 0], wf["3"]["inputs"].get("positive"))

# 有参考时不剪：单值 reference_audio 归一化后应被识别为已提供
wf2 = build_workflow(ref_spec, values)
dropped2 = pipeline._prune_unused_references(wf2, ref_spec, req_ref)
check("有参考不剪枝", dropped2 == 0 and all(n in wf2 for n in ("200", "201", "202")), dropped2)


print("\n=== [C] toolinfo 生效性 ===")
def field_applies(name: str, field: str):
    entry = toolinfo._model_entry(registry.resolve(name))
    return [x for x in entry["fields"] if x["name"] == field][0]

f_turbo = field_applies("ace-step-1.5-turbo", "reference_audio")
check("turbo reference_audio 生效且 routed_to=-ref",
      f_turbo.get("applies") is True and f_turbo.get("routed_to") == "ace-step-1.5-turbo-ref", f_turbo)
f_ref = field_applies("ace-step-1.5-turbo-ref", "reference_audio")
check("-ref reference_audio 生效无原因",
      f_ref.get("applies") is True and not f_ref.get("inactive_reason"), f_ref)
f_yue = field_applies("yue2-3b", "reference_audio")
check("yue2 reference_audio 不生效且有原因",
      f_yue.get("applies") is False and bool(f_yue.get("inactive_reason")), f_yue)
# 契约自洽（同 test_toolinfo [3]）：生效无原因、不生效有原因
bad = []
for name in ("ace-step-1.5-turbo", "ace-step-1.5-turbo-ref", "yue2-3b"):
    for f in field_applies(name, "reference_audio"), *[
        x for x in toolinfo._model_entry(registry.resolve(name))["fields"]]:
        if f["applies"] and f.get("inactive_reason"):
            bad.append(f"{name}:{f['name']} 生效却有原因")
        if not f["applies"] and not f.get("inactive_reason"):
            bad.append(f"{name}:{f['name']} 不生效却无原因")
check("三档字段契约自洽", not bad, bad)

print(f"\n===== {passed} passed / {failed} failed =====")
sys.exit(1 if failed else 0)
