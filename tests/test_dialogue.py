from concurrent.futures import Future
import json

import pytest

from blitzmodel import dialogue
from blitzmodel.experience import ExperienceStore
from blitzmodel.tools import Workbench


class Tools:
    def __init__(self):
        self.calls = []

    def submit(self, name, args):
        self.calls.append((name, args))
        out = Future()
        if name == "plan":
            out.set_result({"candidates": [dict(actions=[1, 0, 0], risk=.2), dict(actions=[0]*3, risk=.8)]})
        elif args.get("episode", 0) >= 50:
            out.set_exception(ValueError("invalid episode"))
        else:
            out.set_result(dict(accepted=False, inverse_residual=.5, limit=.1, margin_ok=True, agreement_ok=True,
                                recall=dict(hit=True, nearest=[34, 15], proposed=True,
                                            selected=True, cosine=.9)))
        return out


def test_external_frame_source_is_selected_outside_conversation(tmp_path):
    path = tmp_path / "last.json"
    tools = Tools()
    bot = dialogue.Dialogue(tools, session=path)
    assert "来自当前观测文件" in bot.answer("分析当前画面")
    assert tools.calls == [("visual_plan", {})]
    assert dialogue.load_request(path) == {"tool": "visual_plan", "arguments": {}}
    assert "训练回放" in bot.answer("看第8段第3帧")
    assert "校准回放" in bot.answer("看第43段第3帧")
    real = Workbench(tmp_path, "cpu")
    try:
        with pytest.raises(ValueError):
            real.visual_plan()
    finally:
        real.close()


def test_session_replays_only_valid_input_and_abstention(tmp_path):
    tools = Tools()
    path = tmp_path / "state.json"
    bot = dialogue.Dialogue(tools, session=path)
    assert "拒绝" in bot.answer("看第45段第19帧")
    assert "逆向残差超过" in bot.answer("为什么？")
    assert "真实结果" in bot.answer("如果不接呢")
    assert len(tools.calls) == 1
    saved = path.read_bytes()
    assert json.loads(saved) == dict(tool="visual_plan", arguments=dict(episode=45, start=19))
    with pytest.raises(ValueError):
        bot.answer("第51段第20帧")
    assert path.read_bytes() == saved
    bot = dialogue.Dialogue(tools, session=path)
    assert "第34段第15帧" in bot.answer("继续")
    assert tools.calls[-1] == tools.calls[0]
    bot.answer("/clear")
    assert not path.exists()
    assert "还没有" in bot.answer("继续")


@pytest.mark.parametrize("bad", [
    dict(tool="predict", arguments={}), dict(tool="shell", arguments={}),
    dict(tool="visual_plan", arguments=dict(episode=True, start=5)),
    dict(tool="visual_plan", arguments=dict(episode=44, start=72)),
    dict(tool="plan", arguments=dict(material=-1, height=4, surface=1)),
    dict(tool="visual_plan", arguments=dict(episode=1, start=2, path="bad")),
    dict(tool=[], arguments={}), ["bad"],
])
def test_malformed_session_is_not_dispatched(tmp_path, bad):
    path = tmp_path / "state.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        dialogue.Dialogue(Tools(), session=path)


def test_draft_cannot_start_tools_or_poison_next_turn(monkeypatch):
    tools = Tools()
    bot = dialogue.Dialogue(tools, model="local")
    assert "80.0%" in bot.answer("玻璃杯 5档 瓷砖")
    assert tools.calls == [("plan", dict(material=3, height=5, surface=2))]
    assert "未识别" in bot.answer("玻璃杯6档瓷砖")
    def fail(*args, **kwargs):
        yield "partial"
        raise TimeoutError()
    monkeypatch.setattr(dialogue, "local_chat", fail)
    response = bot.answer("写小结")
    assert "TimeoutError" in response and "partial" not in response and "20.0%" in response
    def ok(prompt, *args, **kwargs):
        assert "20.0%" in prompt and "partial" not in prompt
        yield "看第45段第19帧"
    monkeypatch.setattr(dialogue, "local_chat", ok)
    assert "看第45段" in bot.answer("写小结")
    assert len(tools.calls) == 1
    assert "拒绝" in bot.answer("看第45段第19帧")
    assert not bot.history


def test_invalid_checkpoint_does_not_block_cli(tmp_path, capsys, monkeypatch):
    path = tmp_path / "broken.json"
    path.write_bytes(b"{")
    memory = tmp_path / "broken.sqlite"
    memory.write_bytes(b"this is not a database")
    monkeypatch.setattr(dialogue.torch, "set_num_threads", lambda _: None)
    dialogue.main(["--session", str(path), "--memory", str(memory), "--ask", "继续"])
    output = capsys.readouterr().out
    assert "保留原文件" in output and "还没有" in output
    assert "停用反馈" in output and memory.read_bytes() == b"this is not a database"
    assert path.read_bytes() == b"{"


def test_report_committed_feedback_on_model_failure(tmp_path):
    tools = Tools()
    tools.memory = ExperienceStore(tmp_path / "feedback.sqlite")
    tools.cup_state = Workbench.cup_state
    bot = dialogue.Dialogue(tools)
    bot.answer("玻璃杯5档瓷砖")
    broken = Future()
    broken.set_exception(FileNotFoundError("model"))
    tools.submit = lambda name, args: broken
    assert "反馈已生效" in bot.answer("记录 000 没碎 id1")
    assert bot.evidence is None
    assert tools.memory.adapt("cup-v1", "dialogue-cup", tools.cup_state(3, 5, 2), [0]*3, .9)[0] < .9


def test_one_observation_survives_restart_correction_and_withdrawal(tmp_path, monkeypatch):
    path = tmp_path / "feedback.sqlite"
    session = tmp_path / "last.json"

    def select(folder, state, *, memory, object_id):
        result = []
        for a, risk in (([0]*3, .72), ([1]*3, .33)):
            p, ids = memory.adapt("cup-v1", object_id, state, a, risk, strength=8)
            result.append(dict(actions=a, risk=p, evidence_count=len(ids)))
        return dict(candidates=result)

    monkeypatch.setattr("blitzmodel.tools.select", select)
    tools = Workbench(tmp_path, "cpu", memory=ExperienceStore(path))
    try:
        first = dialogue.Dialogue(tools, session=session)
        assert "72.0%" in first.answer("玻璃杯5档瓷砖")
        assert "64.0%" in first.answer("记录 000 没碎 A01")
        with pytest.raises(ValueError):
            first.answer("记录 000 没碎 A01")
        assert "格式不正确" in first.answer("撤回 000 没碎 A01")
        tools.memory = ExperienceStore(path)
        second = dialogue.Dialogue(tools, session=session)
        assert "64.0%" in second.answer("继续")
        assert "72.0%" in second.answer("塑料杯5档瓷砖")
        with pytest.raises(ValueError):
            second.answer("更正 000 碎了 A01")
        second.answer("玻璃杯5档瓷砖")
        with pytest.raises(ValueError):
            second.answer("撤回 111 A01")
        assert "75.1%" in second.answer("更正 000 碎了 A01")
        assert "72.0%" in second.answer("撤回 000 A01")
        with pytest.raises(ValueError):
            second.answer("撤回 000 A01")
        assert "72.0%" in dialogue.Dialogue(tools, session=session).answer("继续")
    finally:
        tools.close()
