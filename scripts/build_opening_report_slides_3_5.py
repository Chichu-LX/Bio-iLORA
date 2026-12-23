from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageFilter
from pptx import Presentation


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "ppt_assets" / "external"
OUT = ROOT / "ppt_assets" / "generated"

SRC_PPTX = (Path.home() / "Desktop" / "开题报告.pptx")
DST_PPTX = (Path.home() / "Desktop" / "开题报告_3-5已更新.pptx")

W, H = 1920, 1080
BG = "#f5f5f7"
INK = "#1d1d1f"
MUTED = "#6e6e73"
LIGHT = "#86868b"
BLUE = "#0071e3"
CYAN = "#00b4d8"
GREEN = "#059669"
MINT = "#34d399"
CORAL = "#ff6b6b"
YELLOW = "#f7b731"
CARD = "#ffffff"


def font(size, weight="regular"):
    candidates = {
        "regular": [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ],
        "bold": [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ],
    }[weight]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F = {
    "title": font(52, "bold"),
    "sub": font(24),
    "h1": font(34, "bold"),
    "h2": font(28, "bold"),
    "body": font(23),
    "small": font(18),
    "tiny": font(15),
    "num": font(58, "bold"),
    "tag": font(17, "bold"),
}


def round_rect(draw, xy, r=28, fill=CARD, outline=None, width=2):
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def paste_cover(canvas, path, box, radius=26, crop_focus=(0.5, 0.5)):
    img = Image.open(path).convert("RGB")
    x, y, w, h = box
    scale = max(w / img.width, h / img.height)
    nw, nh = int(img.width * scale), int(img.height * scale)
    img = img.resize((nw, nh), Image.LANCZOS)
    fx, fy = crop_focus
    left = int((nw - w) * fx)
    top = int((nh - h) * fy)
    img = img.crop((left, top, left + w, top + h))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w, h), radius=radius, fill=255)
    canvas.paste(img, (x, y), mask)


def paste_contain(canvas, path, box, radius=26, fill="#ffffff"):
    img = Image.open(path).convert("RGB")
    x, y, w, h = box
    card = Image.new("RGB", (w, h), fill)
    scale = min((w - 28) / img.width, (h - 28) / img.height)
    nw, nh = int(img.width * scale), int(img.height * scale)
    img = img.resize((nw, nh), Image.LANCZOS)
    card.paste(img, ((w - nw) // 2, (h - nh) // 2))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w, h), radius=radius, fill=255)
    canvas.paste(card, (x, y), mask)


def shadow_card(canvas, xy, r=30, fill=CARD):
    x1, y1, x2, y2 = xy
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.rounded_rectangle((x1 + 2, y1 + 6, x2 + 2, y2 + 6), radius=r, fill=(0, 0, 0, 22))
    sh = sh.filter(ImageFilter.GaussianBlur(7))
    canvas.alpha_composite(sh)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle(xy, radius=r, fill=fill)


def text(draw, xy, s, fnt, fill=INK, anchor="la", spacing=6, max_width=None):
    x, y = xy
    if max_width:
        lines = []
        for para in s.split("\n"):
            if not para:
                lines.append("")
                continue
            line = ""
            for ch in para:
                test = line + ch
                if draw.textbbox((0, 0), test, font=fnt)[2] <= max_width:
                    line = test
                else:
                    lines.append(line)
                    line = ch
            if line:
                lines.append(line)
        s = "\n".join(lines)
    draw.multiline_text((x, y), s, font=fnt, fill=fill, anchor=anchor, spacing=spacing)


def tag(draw, x, y, label, color=BLUE):
    bbox = draw.textbbox((0, 0), label, font=F["tag"])
    w = bbox[2] - bbox[0] + 28
    draw.rounded_rectangle((x, y, x + w, y + 34), radius=17, fill="#eef5ff")
    draw.text((x + 14, y + 17), label, font=F["tag"], fill=color, anchor="lm")
    return w


def section_header(d, idx, title, subtitle):
    d.text((76, 62), f"{idx:02d}", font=F["h1"], fill=BLUE, anchor="la")
    d.text((158, 62), title, font=F["title"], fill=INK, anchor="la")
    d.text((160, 127), subtitle, font=F["sub"], fill=MUTED, anchor="la")


def stat_card(canvas, xy, num, label, color=BLUE):
    shadow_card(canvas, xy, r=26)
    d = ImageDraw.Draw(canvas)
    x1, y1, x2, y2 = xy
    d.text((x1 + 32, y1 + 38), num, font=F["num"], fill=color, anchor="la")
    text(d, (x1 + 34, y1 + 112), label, F["small"], fill=MUTED, max_width=x2 - x1 - 68)


def bullet_card(canvas, xy, title, bullets, accent=BLUE):
    shadow_card(canvas, xy, r=26)
    d = ImageDraw.Draw(canvas)
    x1, y1, x2, y2 = xy
    d.rounded_rectangle((x1, y1, x2, y1 + 7), radius=4, fill=accent)
    d.text((x1 + 30, y1 + 30), title, font=F["h2"], fill=INK, anchor="la")
    cy = y1 + 84
    for b in bullets:
        d.ellipse((x1 + 32, cy + 7, x1 + 44, cy + 19), fill=accent)
        text(d, (x1 + 58, cy), b, F["small"], fill=MUTED, max_width=x2 - x1 - 88)
        cy += 56


def caption(d, x, y, s, w):
    text(d, (x, y), s, F["tiny"], fill="#777b80", max_width=w)


def slide3():
    canvas = Image.new("RGBA", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    section_header(d, 3, "选题背景：DTI / DTA 是药物发现的核心计算任务", "从“是否结合”到“结合强度”，决定虚拟筛选、先导优化与药物再定位效率")

    shadow_card(canvas, (72, 190, 895, 765), r=34)
    paste_contain(canvas, ASSETS / "pmc_dti_workflow.jpg", (92, 215, 783, 475), radius=26)
    caption(d, 105, 704, "外部权威图：PMC 综述 Figure 1，展示 DTI/DTA 数据输入、机器学习/深度学习预测流程与研究趋势。", 740)

    stat_card(canvas, (930, 190, 1245, 380), "2.2M+", "多源 drug-target 记录规模\nBindingDB / PDBbind / DAVIS / KIBA", BLUE)
    stat_card(canvas, (1272, 190, 1587, 380), "2", "联合任务\nDTI 分类 + DTA 回归", GREEN)
    stat_card(canvas, (1614, 190, 1848, 380), "4", "标签语义\nsource / type / rule / scale", CORAL)

    shadow_card(canvas, (930, 422, 1322, 765), r=30)
    paste_cover(canvas, ASSETS / "rcsb_2wfj.jpg", (960, 462, 180, 180), radius=24)
    d.text((1168, 470), "真实结合界面", font=F["h2"], fill=INK, anchor="la")
    text(d, (1168, 522), "配体子结构\n×\n蛋白区域\n兼容关系", F["small"], fill=MUTED, max_width=145)
    caption(d, 960, 666, "外部权威图：RCSB PDB 2WFJ。", 320)

    bullet_card(canvas, (1360, 422, 1848, 765), "背景痛点", [
        "亲和力标签物理含义不同：pKd / pKi / pIC50 / KIBA / pAffinity",
        "多数候选 pair 缺少可靠共晶结构或 docking pose",
        "全局拼接难表达 pair-specific 接触与相互作用"
    ], accent=CYAN)

    d.text((76, 1018), "本页要点：DTI/DTA 的核心难点已从“编码单个 drug/target”转向“建模成对相互作用与标签来源”。", font=F["small"], fill=INK, anchor="la")
    return canvas.convert("RGB")


def slide4():
    canvas = Image.new("RGBA", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    section_header(d, 4, "研究现状：表示学习不断增强，但 pair-level 交互仍是瓶颈", "现有方法大致沿着序列/图编码、交互网络、3D 结构建模三条路线演进")

    cards = [
        ((72, 205, 635, 790), ASSETS / "pmc_ml_y_shape.jpg", "Sequence / Graph Encoders", "典型 Y-shape：drug 与 target 分别编码，末端融合；效率高，但交互结构被压缩为单个向量。", BLUE),
        ((680, 205, 1243, 790), ASSETS / "pmc_ml_interactive.jpg", "Interaction Networks", "引入 drug-target / gene / disease 网络，强调多实体关系；但实际 binding interface 往往仍不够细粒度。", GREEN),
        ((1288, 205, 1848, 790), ASSETS / "pmc_ml_3d.jpg", "3D Structure-Aware Models", "显式利用 pocket、pose 或空间图；结构信息强，但依赖共晶结构/高质量 docking，难覆盖大规模候选库。", CORAL),
    ]
    for xy, img, title, desc, accent in cards:
        shadow_card(canvas, xy, r=34)
        x1, y1, x2, y2 = xy
        paste_contain(canvas, img, (x1 + 28, y1 + 30, x2 - x1 - 56, 255), radius=24)
        d.rounded_rectangle((x1 + 28, y1 + 318, x1 + 78, y1 + 368), radius=15, fill=accent)
        d.text((x1 + 96, y1 + 313), title, font=F["h2"], fill=INK, anchor="la")
        text(d, (x1 + 30, y1 + 395), desc, F["body"], fill=MUTED, max_width=x2 - x1 - 60)
        caption(d, x1 + 30, y2 - 54, "外部权威图：PMC DTI machine-learning review，Figures 4-6。", x2 - x1 - 60)

    shadow_card(canvas, (72, 840, 1848, 980), r=28, fill="#111113")
    d.text((112, 872), "现状归纳", font=F["h2"], fill="#ffffff", anchor="la")
    text(d, (300, 868), "主流方法能学习强表示，但常在 “无需 3D 结构的大规模可用性” 与 “显式建模 ligand-protein interface” 之间折中。", F["body"], fill="#e5e5ea", max_width=1180)
    tag(d, 1520, 872, "Research Gap", CYAN)
    return canvas.convert("RGB")


def slide5():
    canvas = Image.new("RGBA", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    section_header(d, 5, "选题切入：动态图条件化适配，让相互作用图进入模型内部", "题目：基于强化学习引导动态接触图的 DTI 与 DTA 联合预测")

    shadow_card(canvas, (72, 190, 1238, 735), r=34)
    paste_contain(canvas, ROOT / "for-submission-AAAI/AAAI-2026-Latex-Unified-main/figures/bio_ilora_architecture.png", (95, 220, 1120, 460), radius=26)
    caption(d, 105, 694, "方法草图：从多源记录到 pair-specific cross-community graph，再进入 graph-biased attention 与 graph-conditioned LoRA。", 1060)

    bullet_card(canvas, (1280, 190, 1848, 415), "拟解决问题", [
        "标签来源与亲和力尺度混杂",
        "pair-specific interface 被全局拼接抹平",
        "静态 LoRA 对所有样本使用同一适配"
    ], accent=CORAL)
    bullet_card(canvas, (1280, 455, 1848, 735), "核心思路", [
        "构建 ligand/protein 多尺度 communities",
        "生成 cross-community compatibility graph",
        "用 graph condition 驱动 dynamic / routed LoRA"
    ], accent=GREEN)

    shadow_card(canvas, (72, 790, 1848, 970), r=30)
    d.text((115, 822), "预期创新表达", font=F["h2"], fill=INK, anchor="la")
    items = [
        ("Graph enters twice", "attention prior + LoRA condition"),
        ("Joint DTI/DTA", "classification + regression"),
        ("Interpretable outputs", "edges, rates, routing entropy"),
    ]
    x = 440
    for i, (a, b) in enumerate(items):
        d.rounded_rectangle((x + i * 430, 825, x + i * 430 + 360, 930), radius=24, fill="#f0f0f2")
        d.text((x + i * 430 + 26, 850), a, font=F["tag"], fill=BLUE if i == 0 else (GREEN if i == 1 else CYAN), anchor="la")
        text(d, (x + i * 430 + 26, 882), b, F["small"], fill=MUTED, max_width=310)
    return canvas.convert("RGB")


def build_images():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for n, img in [(3, slide3()), (4, slide4()), (5, slide5())]:
        p = OUT / f"slide_{n}_background.png"
        img.save(p, quality=95)
        paths.append(p)
    return paths


def update_ppt(paths):
    prs = Presentation(str(SRC_PPTX))
    sw, sh = prs.slide_width, prs.slide_height
    for slide_idx, path in zip([2, 3, 4], paths):
        slide = prs.slides[slide_idx]
        slide.shapes.add_picture(str(path), 0, 0, width=sw, height=sh)
    prs.save(str(DST_PPTX))


if __name__ == "__main__":
    paths = build_images()
    update_ppt(paths)
    print("Generated:")
    for p in paths:
        print(p)
    print(DST_PPTX)
