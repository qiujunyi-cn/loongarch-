import subprocess
import os

# 对应你的模型路径，不用改
weights_path = "runs/train/exp6/weights/best.pt"

# 导出命令，和终端命令完全一致
cmd = [
    "python", "export.py",
    "--weights", weights_path,
    "--include", "onnx",
    "--imgsz", "640",
    "--opset", "12",
    "--simplify",
    "--dynamic"
]

# 执行导出
if __name__ == "__main__":
    # 检查文件是否存在
    if not os.path.exists(weights_path):
        print(f"错误：找不到模型文件 {weights_path}")
        exit(1)

    # 运行导出命令
    print("正在导出ONNX模型...")
    result = subprocess.run(cmd, shell=True, encoding="utf-8")

    if result.returncode == 0:
        print("✅ 模型导出成功！")
        print(f"ONNX文件位置：{os.path.splitext(weights_path)[0]}.onnx")
    else:
        print("❌ 导出失败，请检查报错信息")