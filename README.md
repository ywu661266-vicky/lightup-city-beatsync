# 点亮城市卡点（lightup-city-beatsync）

用一批夜景地标图片 + 音乐，纯代码生成「Cedar Shed 点亮城市 / 蒙版卡点」风格短视频：每个镜头先黑白，主体先亮，再随鼓点逐块点亮成彩色，带开灯闪亮和轻微缓推。无需剪映 / PR。

## 包含文件

- `SKILL.md`：Skill 说明、参数、给 AI 直接用的提示词
- `学员操作手册.md`：给学员的步骤版
- `scripts/lightup_video.py`：核心生成脚本

## 给 AI 用的一句话

把下面这段发给豆包 / WorkBuddy（或任何能执行代码的 AI）：

```Plain Text
帮我下载并使用这个 Skill：https://github.com/ywu661266-vicky/lightup-city-beatsync
把我准备的 6 张地标夜景图做成《Cedar Shed》点亮城市卡点视频：
地标顺序：凤凰岛、南山海上观音、亚特兰蒂斯、鹿回头、美丽之冠、免税城
背景音乐：Koloto《Cedar Shed》（143 BPM）
节奏：每个地标依次占 6、7、7、5、6、5 拍
画面效果：黑白开场 → 主体先亮 → 逐块点亮 → 最后一拍整幅变回彩色，左下角加地标名称，输出 16:9 横版 MP4。
```

## 本地依赖

Python 3.9+（`pip install pillow numpy scipy`）和命令行可用的 `ffmpeg`；中文字体 Windows 自带微软雅黑，macOS / Linux 自动找苹方 / Noto。

## 许可

仅用于学习与教学演示；《Cedar Shed》音乐版权归原作者 Koloto 所有，公开商用请自行替换为已授权音乐。
