@echo off
chcp 65001 >nul
cd /d "D:\worrkbuddyworkportation\defect_app"
echo ========================================
echo   平牙/好牙 缺陷检测 — 板端推理版
echo ========================================
echo.
echo 板端服务器: 192.168.137.35:9527
echo PC端仅作显示，实际推理在龙芯2K0300板上运行
echo.
C:\Users\q6264\.workbuddy\binaries\python\versions\3.13.12\python.exe app.py
pause
