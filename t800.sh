#!/bin/bash

# 切换到工作目录
cd ~/workspaces/engineai_robotics_native_sdk

# 定义要运行的指令
CMD1="engineai_robotics_env && ./scripts/run_mujoco.sh t800"
CMD2="engineai_robotics_env && ./run.sh t800"
CMD3="engineai_robotics_env && python3 tools/virtual_gamepad/virtual_gamepad.py"

# 打开终端并执行三个标签页
# --tab 用于创建新标签，-e 用于执行命令
gnome-terminal \
    --tab --title="MuJoCo" -- bash -c "$CMD1; exec bash" \
    --tab --title="Runner" -- bash -c "$CMD2; exec bash" \
    --tab --title="Gamepad" -- bash -c "$CMD3; exec bash"

