"""Command-line interface for installed and source-tree use."""

import argparse
import os

from agno_video.integration import make_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="用 Agno 按需查看本地视频")
    parser.add_argument("video", help="本地视频路径")
    parser.add_argument("question", nargs="?", default="请总结视频，并标出关键时刻。")
    parser.add_argument("--attach", action="append", default=[], help="追加视频，可重复使用")
    parser.add_argument("--mode", choices=["auto", "video_view", "video_read"], default="auto")
    args = parser.parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("请先设置 OPENAI_API_KEY。")
    try:
        agent = make_agent([args.video, *args.attach], mode=args.mode)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(agent.run(args.question).content)
