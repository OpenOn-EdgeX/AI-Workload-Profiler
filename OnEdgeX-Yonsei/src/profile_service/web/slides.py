#!/usr/bin/env python3
"""KETI deck 의 통합 화면 슬라이드를 HTML 조각으로 옮긴다 (도형 위치 · 색 · 글꼴 · 글자 그대로).

    python src/profile_service/web/slides.py "<KETI deck>.pptx" 19 20 22 28 36 37 38 48
    -> src/profile_service/web/slides/p19.html ...

슬라이드 좌표(EMU)를 1040 x 720 px 화면 좌표로 바꿔 도형마다 절대 위치 요소 하나를 만든다.
차트는 data-chart (값 · 축 · 색) 로 남기고 웹이 그린다 (연세대 값으로 바꿔 그리기 위해).
요소마다 data-sid = 도형 id, 웹(index.html)은 이 id 로 연세대 칸의 값을 실측 값으로 바꾼다.
"""
from __future__ import annotations

import base64
import html
import json
import re
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation

NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}
EMU_PX = 9525                      # 96 dpi
PT_PX = 96 / 72
THEME = {"dk1": "000000", "lt1": "FFFFFF", "dk2": "1F497D", "lt2": "EEECE1", "accent1": "4F81BD",
         "accent2": "C0504D", "accent3": "9BBB59", "accent4": "8064A2", "accent5": "4BACC6",
         "accent6": "F79646", "tx1": "000000", "bg1": "FFFFFF", "tx2": "1F497D", "bg2": "EEECE1"}
FONT = "'Malgun Gothic', '맑은 고딕', 'Noto Sans KR', Arial, sans-serif"


def q(el, path):
    return el.find(path, NS) if el is not None else None


def px(v) -> float:
    return round(int(v) / EMU_PX, 2)


def color(parent) -> str | None:
    """solidFill / 색 요소 하나 -> rgba() 또는 #RRGGBB. noFill 이면 None."""
    if parent is None:
        return None
    clr = parent.find("a:srgbClr", NS)
    if clr is None:
        clr = parent.find("a:schemeClr", NS)
    if clr is None:
        return None
    hexv = clr.get("val") if clr.tag.endswith("srgbClr") else THEME.get(clr.get("val"), "000000")
    r, g, b = (int(hexv[i:i + 2], 16) for i in (0, 2, 4))
    mod, off, alpha = clr.find("a:lumMod", NS), clr.find("a:lumOff", NS), clr.find("a:alpha", NS)
    if mod is not None or off is not None:
        m = int(mod.get("val")) / 1e5 if mod is not None else 1
        o = int(off.get("val")) / 1e5 if off is not None else 0
        r, g, b = (min(255, round(v * m + 255 * o)) for v in (r, g, b))
    if alpha is not None:
        return f"rgba({r},{g},{b},{int(alpha.get('val')) / 1e5:.3f})"
    return f"#{r:02X}{g:02X}{b:02X}"


def fill_of(sppr) -> str | None:
    if sppr is None or q(sppr, "a:noFill") is not None:
        return None
    sf = q(sppr, "a:solidFill")
    if sf is not None:
        return color(sf)
    gf = q(sppr, "a:gradFill")
    if gf is not None:
        stops = gf.findall("a:gsLst/a:gs", NS)
        cols = [f"{color(s)} {int(s.get('pos')) / 1000:.0f}%" for s in stops]
        ang = q(gf, "a:lin")
        deg = int(ang.get("ang")) / 60000 + 90 if ang is not None else 180
        return f"linear-gradient({deg:.0f}deg, {', '.join(cols)})"
    return None


def line_of(sppr) -> tuple[str | None, float, str]:
    ln = q(sppr, "a:ln")
    if ln is None or q(ln, "a:noFill") is not None:
        return None, 0, "solid"
    col = color(q(ln, "a:solidFill"))
    w = max(int(ln.get("w", 12700)) / EMU_PX, 0.75)
    dash = q(ln, "a:prstDash")
    style = "dashed" if dash is not None and dash.get("val") not in ("solid", None) else "solid"
    return col, round(w, 2), style


class Ctx:
    """그룹 좌표 변환 (child -> slide)."""

    def __init__(self, ox=0, oy=0, sx=1.0, sy=1.0):
        self.ox, self.oy, self.sx, self.sy = ox, oy, sx, sy

    def box(self, xfrm):
        off, ext = q(xfrm, "a:off"), q(xfrm, "a:ext")
        x = self.ox + (int(off.get("x")) * self.sx)
        y = self.oy + (int(off.get("y")) * self.sy)
        return x, y, int(ext.get("cx")) * self.sx, int(ext.get("cy")) * self.sy

    def child(self, grp_xfrm):
        x, y, w, h = self.box(grp_xfrm)
        cho, che = q(grp_xfrm, "a:chOff"), q(grp_xfrm, "a:chExt")
        cw, ch = int(che.get("cx")) or 1, int(che.get("cy")) or 1
        sx, sy = w / cw, h / ch
        return Ctx(x - int(cho.get("x")) * sx, y - int(cho.get("y")) * sy, sx, sy)


def text_html(txbody, scale=1.0) -> tuple[str, dict]:
    """txBody -> (안쪽 HTML, 컨테이너 스타일)."""
    if txbody is None:
        return "", {}
    bp = q(txbody, "a:bodyPr")
    ins = {k: int(bp.get(k, d)) / EMU_PX for k, d in
           (("lIns", 91440), ("tIns", 45720), ("rIns", 91440), ("bIns", 45720))} if bp is not None else {}
    anchor = {"t": "flex-start", "ctr": "center", "b": "flex-end"}.get(bp.get("anchor", "t") if bp is not None else "t")
    nowrap = bp is not None and bp.get("wrap") == "none"
    paras = []
    for p in txbody.findall("a:p", NS):
        ppr = q(p, "a:pPr")
        algn = {"l": "left", "ctr": "center", "r": "right", "just": "justify"}.get(
            ppr.get("algn", "l") if ppr is not None else "l", "left")
        lh = 1.2
        sp = q(ppr, "a:lnSpc/a:spcPct") if ppr is not None else None
        if sp is not None:
            lh = 1.2 * int(sp.get("val")) / 1e5
        runs, size = [], None
        for node in p:
            tag = etree.QName(node).localname
            if tag == "br":
                runs.append("<br>")
                continue
            if tag not in ("r", "fld"):
                continue
            t = q(node, "a:t")
            if t is None or t.text is None or t.text == "":
                continue
            rpr = q(node, "a:rPr")
            st = []
            if rpr is not None:
                if rpr.get("sz"):
                    size = int(rpr.get("sz")) / 100 * PT_PX * scale
                    st.append(f"font-size:{size:.2f}px")
                if rpr.get("b") == "1":
                    st.append("font-weight:700")
                if rpr.get("i") == "1":
                    st.append("font-style:italic")
                if rpr.get("u") not in (None, "none"):
                    st.append("text-decoration:underline")
                c = color(q(rpr, "a:solidFill"))
                if c:
                    st.append(f"color:{c}")
            runs.append(f'<span style="{";".join(st)}">{html.escape(t.text).replace("  ", " &nbsp;")}</span>')
        if size is None:
            end = q(p, "a:endParaRPr")
            size = int(end.get("sz", 1800)) / 100 * PT_PX * scale if end is not None else 18 * PT_PX
        body = "".join(runs) or "&#8203;"
        if not runs:
            body = f'<span style="font-size:{size:.2f}px">&#8203;</span>'
        paras.append(f'<p style="text-align:{algn};line-height:{lh:.3f}">{body}</p>')
    style = {"justify-content": anchor,
             "padding": f"{ins.get('tIns', 3.6):.2f}px {ins.get('rIns', 7.2):.2f}px "
                        f"{ins.get('bIns', 3.6):.2f}px {ins.get('lIns', 7.2):.2f}px"}
    if nowrap:
        style["white-space"] = "nowrap"
    return "".join(paras), style


def css(d: dict) -> str:
    return ";".join(f"{k}:{v}" for k, v in d.items() if v is not None)


def geom_svg(prst, w, h, fill, lc, lw, sppr, flip):
    """사각형이 아닌 도형을 SVG 로."""
    f = fill or "none"
    stroke = f'stroke="{lc}" stroke-width="{lw}"' if lc else 'stroke="none"'
    if prst in ("straightConnector1", "line"):
        x1, y1, x2, y2 = 0, 0, w, h
        if flip[0]:
            x1, x2 = x2, x1
        if flip[1]:
            y1, y2 = y2, y1
        ln = q(sppr, "a:ln")
        head = ""
        tail = q(ln, "a:tailEnd") if ln is not None else None
        if tail is not None and tail.get("type") not in (None, "none"):
            head = ' marker-end="url(#arr)"'
        return (f'<svg width="{max(w, 1)}" height="{max(h, 1)}" style="overflow:visible">'
                f'<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" '
                f'orient="auto"><path d="M0,0L10,5L0,10z" fill="{lc or "#000"}"/></marker></defs>'
                f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" {stroke}{head}/></svg>')
    if prst == "chevron":
        a = min(w, h) * 0.5
        pts = f"0,0 {w - a},0 {w},{h / 2} {w - a},{h} 0,{h} {a},{h / 2}"
    elif prst == "homePlate":
        a = min(w, h) * 0.5
        pts = f"0,0 {w - a},0 {w},{h / 2} {w - a},{h} 0,{h}"
    elif prst in ("triangle", "rtTriangle"):
        pts = f"{w / 2},0 {w},{h} 0,{h}"
    else:
        return None
    return f'<svg width="{w}" height="{h}" style="position:absolute;left:0;top:0"><polygon points="{pts}" fill="{f}" {stroke}/></svg>'


class Converter:
    def __init__(self, slide):
        self.slide = slide
        self.out: list[str] = []

    def image(self, rid) -> str:
        part = self.slide.part.related_part(rid)
        mime = part.content_type
        return f"data:{mime};base64,{base64.b64encode(part.blob).decode()}"

    def walk(self, tree, ctx: Ctx):
        for el in tree:
            tag = etree.QName(el).localname
            if tag == "sp" or tag == "cxnSp":
                self.shape(el, ctx)
            elif tag == "grpSp":
                gx = q(el, "p:grpSpPr/a:xfrm")
                self.walk(el, ctx.child(gx) if gx is not None else ctx)
            elif tag == "pic":
                self.picture(el, ctx)
            elif tag == "graphicFrame":
                self.frame(el, ctx)

    def shape(self, el, ctx):
        sppr = q(el, "p:spPr")
        xfrm = q(sppr, "a:xfrm")
        if xfrm is None:
            return
        x, y, w, h = (v / EMU_PX for v in ctx.box(xfrm))
        nv = q(el, "p:nvSpPr/p:cNvPr")
        sid = (nv if nv is not None else q(el, "p:nvCxnSpPr/p:cNvPr")).get("id")
        geom = q(sppr, "a:prstGeom")
        prst = geom.get("prst") if geom is not None else "rect"
        fill = fill_of(sppr)
        lc, lw, ls = line_of(sppr)
        flip = (xfrm.get("flipH") == "1", xfrm.get("flipV") == "1")
        rot = int(xfrm.get("rot", 0)) / 60000
        box = {"left": f"{x:.2f}px", "top": f"{y:.2f}px", "width": f"{w:.2f}px", "height": f"{h:.2f}px"}
        if rot:
            box["transform"] = f"rotate({rot}deg)"
        svg = geom_svg(prst, round(w, 2), round(h, 2), fill, lc, lw, sppr, flip)
        inner, tstyle = text_html(q(el, "p:txBody"))
        if not re.search(r'<span style="[^"]*">(?!&#8203;)', inner):
            inner, tstyle = "", {}          # 글자 없는 도형: 안쪽 여백 때문에 얇은 막대가 넓어지지 않게
        if svg is not None:
            self.out.append(f'<div class="s" data-sid="{sid}" style="{css(box)}">{svg}'
                            + (f'<div class="t" style="{css(tstyle)}">{inner}</div>' if inner else "")
                            + "</div>")
            return
        st = dict(box)
        if fill:
            st["background"] = fill
        if lc:
            st["box-shadow"] = f"inset 0 0 0 {lw}px {lc}" if ls == "solid" else None
            if ls != "solid":
                st["border"] = f"{lw}px {ls} {lc}"
        if prst == "roundRect":
            gd = q(geom, "a:avLst/a:gd")
            adj = int(gd.get("fmla").split()[1]) / 1e5 if gd is not None else 0.16667
            st["border-radius"] = f"{min(w, h) * adj:.2f}px"
        elif prst in ("ellipse", "flowChartConnector"):
            st["border-radius"] = "50%"
        self.out.append(f'<div class="s t" data-sid="{sid}" style="{css(st)};{css(tstyle)}">{inner}</div>')

    def picture(self, el, ctx):
        xfrm = q(el, "p:spPr/a:xfrm")
        x, y, w, h = (v / EMU_PX for v in ctx.box(xfrm))
        blip = q(el, "p:blipFill/a:blip")
        sid = q(el, "p:nvPicPr/p:cNvPr").get("id")
        src = self.image(blip.get(f"{{{NS['r']}}}embed"))
        self.out.append(f'<img class="s" data-sid="{sid}" src="{src}" '
                        f'style="left:{x:.2f}px;top:{y:.2f}px;width:{w:.2f}px;height:{h:.2f}px">')

    def frame(self, el, ctx):
        xfrm = q(el, "p:xfrm")
        x, y, w, h = (v / EMU_PX for v in ctx.box(xfrm))
        sid = q(el, "p:nvGraphicFramePr/p:cNvPr").get("id")
        gd = q(el, "a:graphic/a:graphicData")
        tbl = q(gd, "a:tbl")
        box = f"left:{x:.2f}px;top:{y:.2f}px;width:{w:.2f}px;height:{h:.2f}px"
        if tbl is not None:
            self.out.append(f'<div class="s" data-sid="{sid}" style="{box}">{self.table(tbl)}</div>')
            return
        chart = q(gd, "c:chart")
        if chart is not None:
            part = self.slide.part.related_part(chart.get(f"{{{NS['r']}}}id"))
            data = html.escape(json.dumps(chart_data(part.blob), ensure_ascii=False))
            self.out.append(f'<div class="s chart" data-sid="{sid}" data-chart="{data}" style="{box}"></div>')

    def table(self, tbl) -> str:
        cols = [int(g.get("w")) / EMU_PX for g in tbl.findall("a:tblGrid/a:gridCol", NS)]
        rows = []
        for tr in tbl.findall("a:tr", NS):
            cells = []
            for tc in tr.findall("a:tc", NS):
                if tc.get("hMerge") == "1" or tc.get("vMerge") == "1":
                    continue
                tcpr = q(tc, "a:tcPr")
                st = {}
                f = fill_of(tcpr)
                if f:
                    st["background"] = f
                for side, key in (("L", "left"), ("R", "right"), ("T", "top"), ("B", "bottom")):
                    ln = q(tcpr, f"a:ln{side}")
                    if ln is not None and q(ln, "a:noFill") is None and q(ln, "a:solidFill") is not None:
                        st[f"border-{key}"] = f"{max(int(ln.get('w', 12700)) / EMU_PX, .75):.2f}px solid {color(q(ln, 'a:solidFill'))}"
                if tcpr is not None:
                    st["padding"] = (f"{int(tcpr.get('marT', 45720)) / EMU_PX:.2f}px {int(tcpr.get('marR', 91440)) / EMU_PX:.2f}px "
                                     f"{int(tcpr.get('marB', 45720)) / EMU_PX:.2f}px {int(tcpr.get('marL', 91440)) / EMU_PX:.2f}px")
                    st["vertical-align"] = {"ctr": "middle", "b": "bottom"}.get(tcpr.get("anchor"), "top")
                inner, _ = text_html(q(tc, "a:txBody"))
                span = "".join(f' {a}="{tc.get(b)}"' for a, b in (("colspan", "gridSpan"), ("rowspan", "rowSpan")) if tc.get(b))
                cells.append(f'<td{span} style="{css(st)}">{inner}</td>')
            rows.append(f'<tr style="height:{int(tr.get("h")) / EMU_PX:.2f}px">{"".join(cells)}</tr>')
        colgroup = "".join(f'<col style="width:{c:.2f}px">' for c in cols)
        return f'<table class="tb"><colgroup>{colgroup}</colgroup>{"".join(rows)}</table>'


def chart_data(blob: bytes) -> dict:
    """차트 하나 -> 웹(index.html drawChart)이 그리는 값: 종류 · 축 범위 · 계열 색 · 값 (차트 캐시 그대로)."""
    root = etree.fromstring(blob)
    plot = root.find(".//c:plotArea", NS)
    kind = next(etree.QName(e).localname for e in plot if etree.QName(e).localname.endswith("Chart"))
    ser = plot.find(f"c:{kind}/c:ser", NS)
    ln = ser.find("c:spPr/a:ln", NS)
    fill = ser.find("c:spPr/a:solidFill", NS)
    val_ax = plot.find("c:valAx", NS)
    lab = root.find(".//c:valAx/c:txPr//a:defRPr", NS)
    lim = {k: float(e.get("val")) for k in ("min", "max")
           if val_ax is not None and (e := val_ax.find(f"c:scaling/c:{k}", NS)) is not None}
    dash = ln.find("a:prstDash", NS) if ln is not None else None
    return {
        "type": kind.replace("Chart", ""),
        "cats": [v.text for v in ser.findall("c:cat//c:pt/c:v", NS)],
        "vals": [float(v.text) for v in ser.findall("c:val//c:pt/c:v", NS)],
        "color": color(ln.find("a:solidFill", NS)) if ln is not None else color(fill),
        "width": round(int(ln.get("w", 19050)) / EMU_PX, 2) if ln is not None else 0,
        "dash": dash is not None and dash.get("val") != "solid",
        "grid": color(val_ax.find("c:majorGridlines//a:solidFill", NS)) if val_ax is not None else None,
        "label_px": round(int(lab.get("sz", 1000)) / 100 * PT_PX, 2) if lab is not None else 12,
        "label_color": color(lab.find("a:solidFill", NS)) if lab is not None else "#595959",
        **lim,
    }


def convert(pptx: str, numbers: list[int], out_dir: Path) -> None:
    prs = Presentation(pptx)
    out_dir.mkdir(parents=True, exist_ok=True)
    for n in numbers:
        slide = prs.slides[n - 1]
        conv = Converter(slide)
        conv.walk(slide.shapes._spTree, Ctx())
        (out_dir / f"p{n}.html").write_text("\n".join(conv.out), encoding="utf-8")
        print(f"p{n}: {len(conv.out)} 요소")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    convert(sys.argv[1], [int(n) for n in sys.argv[2:]], Path(__file__).resolve().parent / "slides")
