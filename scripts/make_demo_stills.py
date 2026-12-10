"""
生成 Demo 静态示意图序列（reports/demo/01_input.png / 02_dashboard.png / 03_fhir.png）。

诚实说明：本机无 playwright / selenium，未做浏览器录屏；本序列依据真实
Streamlit 界面布局与 v2 模型真实推理结果（reports/fhir_sample.json）绘制，
是**静态示意图，不是浏览器截图**。用于作品集"输入体征 → 风险仪表盘 → FHIR 报文"
三步流程的可视化讲述，不冒充 GIF / 录屏。

用法：
  .venv/Scripts/python.exe scripts/make_demo_stills.py
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "reports" / "fhir_sample.json"
OUT = ROOT / "reports" / "demo"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 1280, 720
BG = "#F7F8FA"
CARD = "#FFFFFF"
BORDER = "#E1E4E8"
INK = "#1A202C"
MUTED = "#5A6779"
BLUE = "#2C5282"
RED = "#C53030"
GREEN = "#2F855A"
ORANGE = "#C05621"

_FONT_CN = "C:/Windows/Fonts/msyh.ttc"
_FONT_MONO = "C:/Windows/Fonts/consola.ttf"


def font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont:
    path = _FONT_MONO if mono else _FONT_CN
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def canvas(title: str, caption: str) -> tuple:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 88], fill=BLUE)
    d.text((36, 22), title, font=font(28), fill="#FFFFFF")
    d.text((38, 58), caption, font=font(15), fill="#D6E4F0")
    d.text((36, H - 34),
           "静态示意图 · 非浏览器截图 · 数值来自 v2 模型真实推理（2026-11-28）",
           font=font(13), fill=MUTED)
    return img, d


def card(d, box, heading):
    d.rounded_rectangle(box, radius=10, fill=CARD, outline=BORDER, width=2)
    x0, y0, _, _ = box
    d.text((x0 + 22, y0 + 18), heading, font=font(19), fill=BLUE)


def load_sample():
    ra = json.loads(SAMPLE.read_text(encoding="utf-8"))
    pred = ra["prediction"][0]
    return {
        "risk": pred["probabilityDecimal"],
        "level": pred["qualitativeRisk"]["coding"][0]["code"],
        "model": ra["method"]["text"],
        "version": ra["method"]["text"].split()[-2],  # v2.0-challenge2019
        "occ": ra["occurrenceDateTime"],
        "basis": [b["display"] for b in ra["basis"]],
        "rationale": pred["rationale"],
        "mitigation": ra["mitigation"],
        "when_end": pred["whenPeriod"]["end"],
        "id": ra["id"],
    }


def draw_input(s):
    img, d = canvas("MedGuard-ICU｜输入体征（过去 6h）",
                    "研究原型 · Challenge 2019 真实数据（v2 增强版）· physiology-only · 非医疗器械")
    card(d, (36, 110, 470, 650), "患者窗口内体征（侧栏节选 10 / 70）")
    rows = [
        ("心率 HR (6h最大值)", "110 bpm", False),
        ("平均动脉压 MAP (6h最大值)", "72 mmHg", False),
        ("血氧饱和度 O2Sat (6h最大值)", "94 %", False),
        ("体温 Temp (6h最大值)", "38.5 ℃", True),
        ("呼吸频率 Resp (6h最大值)", "22 /min", False),
        ("乳酸 Lactate (6h最大值)", "2.6 mmol/L", True),
        ("吸入氧浓度 FiO2 (历史回填)", "40 %", False),
        ("直接胆红素 (6h最大值)", "0.5 mg/dL", False),
        ("年龄 Age", "72", False),
        ("性别 Gender", "1（男）", False),
    ]
    for i, (name, val, hi) in enumerate(rows):
        y = 162 + i * 47
        d.text((58, y), name, font=font(16), fill=INK)
        d.text((330, y), val, font=font(16), fill=ORANGE if hi else MUTED)
        if hi:
            d.ellipse([526, y + 4, 534, y + 12], fill=ORANGE)
    card(d, (500, 110, 1244, 650), "怎么读这张图")
    d.text((526, 168), "演示路径：", font=font(20), fill=BLUE)
    d.text((526, 212), "① 调高乳酸 / 降平均动脉压 / 提呼吸频率", font=font(18), fill=INK)
    d.text((526, 252), "② 观察风险仪表盘如何越过阈值", font=font(18), fill=INK)
    d.text((526, 292), "③ 查看 FHIR 报文中 basis 如何同步变化", font=font(18), fill=INK)
    d.text((526, 356), "v2 共 70 个输入：34 生理列 × {6h最大值, 历史回填} + 年龄/性别。",
           font=font(16), fill=MUTED)
    d.text((526, 392), "历史回填只取 t 之前的最后一个测量值，零未来信息。",
           font=font(16), fill=MUTED)
    d.text((526, 440), "患者 ID：DEMO-P001（演示用合成 ID，非真实患者）",
           font=font(16), fill=MUTED)
    img.save(OUT / "01_input.png")


def draw_dashboard(s):
    img, d = canvas("MedGuard-ICU｜风险仪表盘与解释",
                    "决策阈值 0.0378 · 告警等级锚定阈值 · SHAP Top 3 与 FHIR basis 同源")
    card(d, (36, 110, 560, 650), "脓毒症相关急性生理恶化风险")
    d.text((62, 168), f"{s['risk']:.2%}", font=font(64), fill=RED)
    d.text((64, 250), "告警等级：high（高风险）", font=font(20), fill=RED)
    d.text((64, 288), "决策阈值：0.0378 ｜ high ≥ 2 × 阈值", font=font(16), fill=MUTED)
    d.text((64, 322), f"模型版本：{s['version']}", font=font(16), fill=MUTED)
    d.rounded_rectangle([62, 368, 534, 414], radius=8, fill="#FDEDED")
    d.text((78, 382), "风险超过阈值：建议复查乳酸、血培养（演示建议）",
           font=font(15), fill=RED)
    d.text((64, 454), "风险条（显示区间 0 → 0.35）：", font=font(15), fill=MUTED)
    d.rounded_rectangle([64, 490, 534, 514], radius=10, fill="#E8ECF1")
    frac = min(s["risk"] / 0.35, 1.0)
    d.rounded_rectangle([64, 490, 64 + int(470 * frac), 514], radius=10, fill=RED)
    d.text((64, 544), "注意：这是 physiology-only surrogate，非严格 Sepsis-3 onset。",
           font=font(14), fill=MUTED)
    card(d, (590, 110, 1244, 650), "本次预警的主要依据（SHAP Top 3）")
    for i, b in enumerate(s["basis"]):
        y = 170 + i * 96
        d.rounded_rectangle([616, y, 1218, y + 78], radius=8, fill="#F7F9FC")
        d.text((636, y + 14), f"{i + 1}. {b}", font=font(17), fill=INK)
    d.text((616, 480), f"rationale: {s['rationale'][:70]}…",
           font=font(13), fill=MUTED)
    d.text((616, 520), "解释—依据—接口同源：同一组 top_factors 同时写入界面与 FHIR basis。",
           font=font(15), fill=BLUE)
    img.save(OUT / "02_dashboard.png")


def draw_fhir(s):
    img, d = canvas("MedGuard-ICU｜FHIR R4 RiskAssessment 报文预览",
                    "标准资源 · 合法 occurrenceDateTime · basis 引用 SHAP 依据 · 解释—依据—接口同源")
    card(d, (36, 110, 1244, 650), "FHIR R4 输出（节选，完整版见 reports/fhir_sample.json）")
    lines = [
        ("resourceType", '"RiskAssessment"'),
        ("id", f'"{s["id"]}"'),
        ("status", '"final"'),
        ("occurrenceDateTime", f'"{s["occ"]}"'),
        ("method.text", f'"{s["model"]}"'),
        ("basis[0].display", f'"{s["basis"][0]}"'),
        ("basis[1].display", f'"{s["basis"][1]}"'),
        ("basis[2].display", f'"{s["basis"][2]}"'),
        ("prediction[0].probabilityDecimal", f'{s["risk"]}'),
        ("prediction[0].qualitativeRisk.code", f'"{s["level"]}"'),
        ("prediction[0].whenPeriod.end", f'"{s["when_end"]}"'),
        ("mitigation", f'"{s["mitigation"]}"'),
    ]
    for i, (k, v) in enumerate(lines):
        y = 168 + i * 36
        d.text((64, y), k, font=font(15, mono=True), fill=BLUE)
        # 值含中文（basis display / mitigation），consola 无中文字形会渲染成方块，
        # 统一用微软雅黑；键名仍用等宽字体保持对齐。
        d.text((590, y), v[:78], font=font(14), fill=INK)
    d.text((64, 626), "basis 用 Reference.identifier 占位：Challenge 2019 无真实 FHIR Observation 资源，不臆造 id。",
           font=font(13), fill=MUTED)
    img.save(OUT / "03_fhir.png")


def main():
    s = load_sample()
    draw_input(s)
    draw_dashboard(s)
    draw_fhir(s)
    for p in sorted(OUT.glob("*.png")):
        print(f"已生成 {p} ({p.stat().st_size} bytes)")
    print(f"数据源：{SAMPLE.relative_to(ROOT)}，risk={s['risk']}，level={s['level']}")


if __name__ == "__main__":
    main()
