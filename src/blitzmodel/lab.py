"""Interactive local training and simulation console. No physical device transports."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time

import torch

from .brain import Brain
from .episodes import load_source, pack
from .local_server import llama_server
from .providers import Registry
from .scene import observe
from .unified import SharedWorld
from .world_train import train


MENU = """
  1  同一场侧推，比较五种决策方式
  2  模拟执行器卡住，检查何时停机
  3  本机看图，输入一张自己的图片
  4  只练一个方向，原权重保留
  5  比较两条动作可能造成的结果
  6  切换到之前保存的权重
  0  退出
"""


def simulate(brain, scenario, seed):
    print("本地二维模拟，不连接机器人。")
    for code, label in (("shared", "共享策略"), ("search", "神经网络推演"), ("model", "闭环规划"),
                        ("open", "开环规划"), ("pd", "传统 PD 控制")):
        if code in ("shared", "search") and "dock" not in brain.world.domains:
            continue
        result = brain.simulate(seed, scenario=scenario, policy=code)
        reason = {"docked": "已停稳", "budget": "达到步数上限", "repeated_mismatch": "连续两步失配，停机",
                  "predicted_limit": "预测越界，停机", "observation_limit": "观测越界，停机"}
        print(label, result["steps"], "步", reason.get(result["reason"], result["reason"]))


def picture(args):
    path = input("输入图片路径，直接回车使用机械臂测试图 > ").strip().strip('"')
    path = Path(path) if path else Path("runs/scene/robot-full.png")
    if not path.is_file():
        raise FileNotFoundError(path)
    if args.server and args.vision and args.mmproj:
        print("正在本机启动图像模型。首次加载可能较慢。", flush=True)
        with llama_server(args.server, args.vision, mmproj=args.mmproj) as port:
            registry = Registry()
            registry.register_openai("vision", tasks=["vision"], model="blitz-local",
                                     base_url=f"http://127.0.0.1:{port}/v1", timeout=90, max_tokens=160)
            prompt = ("用一句简短的中文描述看得见的物体和相对位置。不确定时说明不确定，不猜测身份或材质。"
                      if "qwen" in args.vision.name.lower() else "Describe this scene in one short sentence.")
            frame = observe([path], registry=registry, prompt=prompt)["frames"][0]
    else:
        frame = observe([path])["frames"][0]
    print("尺寸", frame["width"], "×", frame["height"], "平均 RGB", frame["mean_rgb"])
    print("模型猜测，未经核实", frame["description"] or frame["reason"])


def specialize(checkpoint, root, cache):
    source = input("选择 dock 停靠、robot 录像、pen 笔迹，或输入自备 JSONL 路径 > ").strip().strip('"')
    groups = pack(load_source(source, cache))
    if len(groups) != 1:
        raise ValueError("一次请选择一个训练方向。")
    name = next(iter(groups))
    steps = int(input("训练步数，直接回车使用 200 > ").strip() or "200")
    if not 1 <= steps <= 5000:
        raise ValueError("交互入口接受 1 至 5000 步。")
    path = root / (datetime.now().strftime("%Y%m%d-%H%M%S-") + str(time.time_ns()) + "-" + name)
    print("本次只更新", name, "分支。其他分支和共享核心冻结。使用 CPU，保存至", path, flush=True)
    world, metrics = train(groups, steps=steps, batch=64, seed=996, output=path, init=checkpoint,
                           update_existing=True, device="cpu")
    print("已核对冻结参数。该分支在留出数据上的下一状态平均绝对误差为",
          round(metrics["test"][name]["state_mae"], 6))
    print("仅在本次控制台切换至新权重。下次可通过选项 6 载入", path / "world.pt")
    return path / "world.pt", Brain(world)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/v3/expanded/world.pt"))
    p.add_argument("--branches", type=Path, default=Path("runs/v3/branches"))
    p.add_argument("--cache", type=Path, default=Path("data/cups/rgb5.pt"))
    p.add_argument("--server", type=Path)
    p.add_argument("--vision", type=Path)
    p.add_argument("--mmproj", type=Path)
    args = p.parse_args(argv)
    torch.set_num_threads(2)
    checkpoint = args.checkpoint
    brain = Brain(SharedWorld.load(checkpoint)[0])
    print("Blitz  |  本机研究室")
    while True:
        try:
            print("\n当前权重", checkpoint, "  分支", ", ".join(brain.world.domains))
            print(MENU)
            choice = input("选择编号 > ").strip()
            if choice in ("0", "quit", "/quit"):
                break
            if choice in ("1", "2"):
                seed = int(input("起点编号，直接回车使用 10031 > ").strip() or "10031")
                simulate(brain, "gust" if choice == "1" else "jam", seed)
            elif choice == "3":
                picture(args)
            elif choice == "4":
                checkpoint, brain = specialize(checkpoint, args.branches, args.cache)
            elif choice == "5":
                x = [-.45, .1, 0., 0., .35, .1]
                plan = brain.imagine("dock", x, [[[1., 0.]]*3, [[-1., 0.]]*3], [.35,.1,None,None,None,None])
                print("同一起点，目标位置 (0.35, 0.10)。仅预测，不执行。")
                for label, trial in zip(("向右三步", "向左三步"), plan["forecasts"]):
                    print(label, "预计终点", [round(v, 3) for v in trial[-1][:2]])
                print("按终点标准化距离估算，更接近目标的是方案", plan["best"]+1)
            elif choice == "6":
                raw = input("可信 world.pt 的路径，回车恢复启动时权重 > ").strip().strip('"')
                new_path = Path(raw) if raw else args.checkpoint
                brain = Brain(SharedWorld.load(new_path)[0])
                checkpoint = new_path
            else:
                print("请输入菜单中的编号。")
        except (EOFError, KeyboardInterrupt):
            break
        except (ValueError, OSError, RuntimeError, KeyError, TypeError, ArithmeticError) as exc:
            print("本轮未完成，仍可继续选择。", exc)


if __name__ == "__main__":
    main()
