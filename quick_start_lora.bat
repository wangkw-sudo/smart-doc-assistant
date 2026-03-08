@echo off
REM LoRA微调快速启动脚本 (Windows)

echo ==========================================
echo 🚀 LoRA微调快速启动
echo ==========================================

REM 检查Python环境
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ 错误: 未找到Python，请先安装Python 3.8+
    pause
    exit /b 1
)

REM 检查是否安装了依赖
echo 📦 检查依赖...
python -c "import torch; import transformers; import peft" 2>nul
if errorlevel 1 (
    echo ⚠️  检测到缺少依赖，正在安装...
    pip install -r requirements.txt
)

REM 检查数据文件
if not exist "data\train_example.jsonl" (
    echo ❌ 错误: 未找到训练数据文件 data\train_example.jsonl
    pause
    exit /b 1
)

REM 设置默认参数
set MODEL_NAME=Qwen/Qwen2-1_8B-Chat
set DATA_PATH=data/train_example.jsonl
set OUTPUT_DIR=./lora_output

if not "%1"=="" set MODEL_NAME=%1
if not "%2"=="" set DATA_PATH=%2
if not "%3"=="" set OUTPUT_DIR=%3

echo.
echo 训练配置:
echo   模型: %MODEL_NAME%
echo   数据: %DATA_PATH%
echo   输出: %OUTPUT_DIR%
echo.

REM 询问是否继续
set /p CONTINUE="是否开始训练? (y/n) "
if /i not "%CONTINUE%"=="y" (
    echo 已取消
    pause
    exit /b 1
)

REM 开始训练
python train_lora.py ^
    --model_name "%MODEL_NAME%" ^
    --data_path "%DATA_PATH%" ^
    --output_dir "%OUTPUT_DIR%" ^
    --num_epochs 3 ^
    --batch_size 4 ^
    --learning_rate 2e-4 ^
    --lora_r 8 ^
    --lora_alpha 16

echo.
echo ==========================================
echo ✅ 训练完成！
echo ==========================================
echo 使用以下命令测试模型:
echo python inference_lora.py --base_model %MODEL_NAME% --lora_model %OUTPUT_DIR%
echo ==========================================
pause

