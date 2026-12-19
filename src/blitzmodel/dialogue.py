"""Chinese offline planning dialogue with replayable inputs and an optional local writer."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile

import httpx
import torch

from .experience import ExperienceStore
from .live import Turn, local_chat
from .local_server import llama_server
from .tools import Workbench


MATERIALS = ("塑料", "金属", "陶瓷", "玻璃")
SURFACES = ("地毯", "木地板", "瓷砖")
GUIDE = ("试试「看第45段第19帧」「玻璃杯 5档 瓷砖」「为什么」「继续」「写一段实验摘要」或 /quit。"
         "启用 --memory 后可用「记录 000 没碎 A01」「更正 000 碎了 A01」「撤回 000 A01」。")


def parse(text):
    if text == "分析当前画面":
        return {"tool": "visual_plan", "arguments": {}}
    video = re.fullmatch(r"(?:请)?(?:看|分析|规划)?(?:录像)?第?([0-9]{1,3})段第?([0-9]{1,4})帧", text)
    if video:
        return {"tool": "visual_plan", "arguments": dict(episode=int(video[1]), start=int(video[2]))}
    cup = re.fullmatch(r"(?:模拟)?(塑料|金属|陶瓷|玻璃)杯(?:从)?([1-5])档(?:落在|掉到)?(地毯|木地板|瓷砖)(?:上)?", text)
    if cup:
        return {"tool": "plan", "arguments": dict(material=MATERIALS.index(cup[1]),
                height=int(cup[2]), surface=SURFACES.index(cup[3]))}
    return None


def save_request(path, request):
    """Atomically persist only the typed input, never model output, raw history or controls."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        json.dump(request, f)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_request(path):
    if not path.exists():
        return None
    if path.stat().st_size > 1024:
        raise ValueError("invalid saved request size")
    request = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(request, dict) or set(request) != {"tool", "arguments"}:
        raise ValueError("expected a saved planning request")
    name, args = request["tool"], request["arguments"]
    if name == "visual_plan" and args == {}:
        return request
    schemas = {"visual_plan": {"episode", "start"}, "plan": {"material", "height", "surface"}}
    if (not isinstance(name, str) or name not in schemas or not isinstance(args, dict)
            or set(args) != schemas[name] or any(type(v) is not int for v in args.values())):
        raise ValueError("invalid saved planning arguments")
    if name == "plan":
        Workbench.cup_state(**args)
    elif not 0 <= args["episode"] < 50 or not 3 <= args["start"] < 72:
        raise ValueError("超出默认录像缓存的片段或帧范围。")
    return request


def describe(request, result):
    a = request["arguments"]
    if request["tool"] == "plan":
        best = result["candidates"][0]
        wait = next(x for x in result["candidates"] if not any(x["actions"]))
        steps = "、".join(str(i+1) for i, v in enumerate(best["actions"]) if v)
        choice = f"第{steps}步尝试接住" if steps else "全程不接"
        fact = (f"模拟器中的{MATERIALS[a['material']]}杯从{a['height']}档落向{SURFACES[a['surface']]}。"
                f"模型估计全程不接的破碎概率为{wait['risk']:.1%}，综合成本最低的方案是{choice}，"
                f"估计破碎概率为{best['risk']:.1%}。")
        why = "比较三步内的八种选择，每次尝试计入0.08成本。多头模型还会计入分歧惩罚。这些概率只适用于模拟器。"
        count = sum(item.get("evidence_count", 0) for item in result["candidates"])
        if count:
            why += f"本轮使用了{count}条用户反馈。"
        return fact, why
    r = result["recall"]
    outcome = "保留一条候选轨迹" if result["accepted"] else "拒绝给出动作"
    if a:
        pool = ("训练回放，可能检索到本段示范" if a["episode"] < 40 else
                "校准回放" if a["episode"] < 45 else "留出录像回放")
        source = f"录像第{a['episode']}段第{a['start']}帧（{pool}）"
    else:
        source = "本次指定的观测文件"
    fact = f"{source}，离线规划器{outcome}。没有执行机器人动作。"
    if r["hit"]:
        ep, at = r["nearest"]
        memory = f"最相似的训练记录来自第{ep}段第{at}帧，余弦相似度为{r['cosine']:.3f}。"
        if r["proposed"]:
            memory += "混合候选排名第一。" if r["selected"] else "混合候选未排第一。"
        else:
            memory += "本次没有启用记忆候选。"
    else:
        memory = "没有达到相似度门槛的记忆，沿用原候选。"
    cause = "通过三项门槛。" if result["accepted"] else ""
    if result["inverse_residual"] > result["limit"]:
        cause += "逆向残差超过门槛。"
    if not result["margin_ok"]:
        cause += "候选分差不足。"
    if not result["agreement_ok"]:
        cause += "预测头一致性不足。"
    goal = "录像中的目标帧由评测程序指定。" if a else "目标图来自当前观测文件，跨场景可靠性未知。"
    why = (f"逆向残差为{result['inverse_residual']:.4f}，门槛为{result['limit']:.4f}。"
           f"{cause}{memory}{goal}")
    return fact, why


class Dialogue:
    def __init__(self, tools, *, session=None, model=None, port=11434, timeout=30.):
        self.tools, self.session = tools, session
        self.model, self.port, self.timeout = model, port, timeout
        self.last = load_request(session) if session else None
        self.evidence = None
        self.history = []

    def _observe(self, request, focus=None):
        result = self.tools.submit(request["tool"], request["arguments"]).result()
        evidence = describe(request, result)
        if self.session and self.last != request:
            save_request(self.session, request)
        self.last, self.evidence = request, evidence
        self.history.clear()
        answer = " ".join(evidence)
        if focus is not None:
            row = next(item for item in result["candidates"] if item["actions"] == focus)
            answer += f" 当前指定方案的估计破碎概率为{row['risk']:.1%}。"
        return answer

    def _feedback(self, prompt):
        if self.tools.memory is None:
            return "未启用 --memory，未写入任何反馈。"
        if not self.last or self.last["tool"] != "plan":
            return "请先指定杯子条件，反馈只用于模拟杯。"
        match = re.fullmatch(r"(记录|更正|撤回)\s+([01]{3})\s+(?:(没碎|碎了)\s+)?([\w-]{1,48})", prompt)
        if not match or (match[1] == "撤回") != (match[3] is None):
            return "反馈格式不正确。" + GUIDE
        op, bits, observed, evidence = match.groups()
        actions = list(map(int, bits))
        state = self.tools.cup_state(**self.last["arguments"])
        self.tools.memory.record("cup-v1", "dialogue-cup", state, actions,
                                 int(observed == "碎了") if observed else None, evidence,
                                 trial={"记录": "add", "更正": "correct", "撤回": "withdraw"}[op])
        self.evidence = None
        self.history.clear()
        receipt = f"已{op}实验 {evidence}（方案 {bits}）。"
        try:
            return receipt + self._observe(self.last, actions)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            return receipt + f"反馈已生效，重新估计失败（{exc}）。输入「继续」可重算。"

    def answer(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 600:
            raise ValueError("请输入1到600个字符。")
        text = re.sub(r"\s+", "", prompt).rstrip("。！？?!")
        if text == "/help":
            return GUIDE
        if text == "/clear":
            if self.session and self.last:
                self.session.unlink(missing_ok=True)
            self.last = self.evidence = None
            self.history.clear()
            return "已清除本次对话和保存的规划请求，保留独立的反馈库。"
        if text.startswith(("记录", "更正", "撤回")):
            return self._feedback(prompt.strip())
        request = parse(text)
        if request:
            return self._observe(request)
        if text in ("继续", "重算", "为什么", "如果不接呢", "如果不接"):
            if not self.last:
                return "还没有规划记录。" + GUIDE
            if text.startswith("如果") and self.last["tool"] != "plan":
                return "录像没有不接时的真实结果。请指定模拟杯的材质、高度档和地面。"
            if self.evidence is None or text in ("继续", "重算"):
                return self._observe(self.last)
            return " ".join(self.evidence)
        if re.search(r"[0-9]+段|[0-9]+帧|[0-9]+档", text) and not text.startswith("写"):
            return "未识别完整的规划条件。" + GUIDE
        if self.last and self.evidence is None:
            self._observe(self.last)
        facts = " ".join(self.evidence or ())
        if not self.model:
            return (facts + "\n" if facts else "") + "当前未启用本地语言模型。" + GUIDE
        context = "\n".join(self.history)[-500:]
        query = ("请用简洁的中文回答。你只能写文字，不能执行工具。"
                 "严格区分模拟器估计和录像评测，不编造数值、动作、观测或执行结果。"
                 "如果规划器拒绝，请保留拒绝结论。只输出正文。\n"
                 f"上文：{context}\n本轮可核实的证据：{facts or '无'}\n用户：{prompt}")
        try:
            draft = "".join(local_chat(query, self.model, Turn(), self.port,
                                       timeout=self.timeout, max_tokens=220)).strip()
        except (TimeoutError, ValueError, httpx.HTTPError, OSError) as exc:
            return (facts + "\n" if facts else "") + f"本地生成未完成（{type(exc).__name__}），可以继续提问。"
        self.history = (self.history + [f"用户：{prompt}\n助手：{draft}"])[-2:]
        return (facts + "\n" if facts else "") + "本地模型草稿（未经核实）\n" + draft


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("runs"))
    p.add_argument("--camera", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--observation", type=Path, help="trusted local JSON for 分析当前画面")
    p.add_argument("--session", type=Path, help="dedicated JSON file for the last valid request")
    p.add_argument("--memory", type=Path, help="dedicated SQLite file for explicit cup feedback")
    p.add_argument("--server", type=Path, help="path to a trusted local llama-server executable")
    p.add_argument("--weights", type=Path, help="path to a local GGUF")
    p.add_argument("--model", help="existing loopback chat server model name")
    p.add_argument("--port", type=int, default=11434)
    p.add_argument("--timeout", type=float, default=30.)
    p.add_argument("--ask", action="append", help="repeat for multiple questions, otherwise interactive")
    args = p.parse_args(argv)
    if bool(args.server) != bool(args.weights) or (args.server and args.model):
        p.error("provide --server with --weights, or use --model with an existing service")
    if args.memory and args.session and args.memory.resolve() == args.session.resolve():
        p.error("memory and session need separate files")
    torch.set_num_threads(2)
    with ExitStack() as stack:
        try:
            memory = ExperienceStore(args.memory) if args.memory else None
        except (OSError, sqlite3.Error) as exc:
            print(f"反馈库无法打开（{exc}），本次停用反馈，仍可使用原始模型。")
            memory = None
        tools = Workbench(args.folder, torch.device("cpu"), args.camera, recall=True, memory=memory,
                          observation=args.observation)
        stack.callback(tools.close)
        if args.server:
            try:
                args.port = stack.enter_context(llama_server(args.server, args.weights))
                args.model = "blitz-local"
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"本地语言服务启动失败（{exc}），仍可使用规划工具。")
        try:
            dialog = Dialogue(tools, session=args.session, model=args.model, port=args.port, timeout=args.timeout)
        except (OSError, ValueError) as exc:
            print(f"无法读取上次规划（{exc}），已保留原文件。本次不写入会话文件。")
            dialog = Dialogue(tools, model=args.model, port=args.port, timeout=args.timeout)
        prompts = args.ask if args.ask is not None else iter(lambda: input("\n> "), "/quit")
        if not args.ask:
            print(GUIDE)
            if args.observation:
                print("输入「分析当前画面」可使用本次指定的观测文件。")
            if dialog.last:
                print("可输入「继续」重新计算上次的规划请求。")
        try:
            for prompt in prompts:
                try:
                    print(dialog.answer(prompt), flush=True)
                except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                    if args.ask:
                        raise
                    print(f"本轮未完成（{exc}）。" + GUIDE)
        except (EOFError, KeyboardInterrupt):
            pass


if __name__ == "__main__":
    main()
