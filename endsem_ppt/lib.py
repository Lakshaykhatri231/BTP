"""Small helpers on top of python-pptx for the SN-LPA end-sem deck."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml
from lxml import etree

A_NS = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'

# ---------------------------------------------------------------- palette
INK = "1B2432"      # dark slides, titles
TEXT = "2B2F36"
MUTED = "6B7280"
FAINT = "9AA3AF"
LINE = "D9DCE1"
WHITE = "FFFFFF"
ACC = "E2572B"      # stage-2 orange-red: the problem and the fix
BLUE = "2A78D6"     # stage 1 / baseline
GREEN = "1E9E6A"    # stage 3 / good outcome
YEL = "C98E00"      # node importance
PINK = "C2378F"     # repair steps
PURP = "6A4FD0"     # output
ORT = "FCEDE6"      # tints
BLT = "E7F0FB"
GRT = "E3F3EC"
YLT = "FBF3DF"
PKT = "F8E7F1"
GRY = "F2F3F5"
# chart colours (same as the report charts)
C_TPOC = "257DE0"
C_SN = "F47230"
C_INFO = "00B894"
C_OTHER = "A9AEB6"
C_SLPA = "F2A600"
C_PUB = "EE7FAC"

HEAD = "Georgia"
BODY = "Arial"

W, H = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


def new_deck():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    return prs


def blank(prs, bg=WHITE):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    f = s.background.fill
    f.solid()
    f.fore_color.rgb = rgb(bg)
    return s


def _run_fmt(r, size, color, font, bold, italic, spc=None):
    f = r.font
    f.size = Pt(size)
    f.color.rgb = rgb(color)
    f.name = font
    f.bold = bold
    f.italic = italic
    if spc is not None:
        r.font._element.set("spc", str(int(spc)))


def _bullet(p, char="•", color=None, indent=0.22):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(int(-Inches(indent))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buClr"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    if color:
        pPr.append(parse_xml(f'<a:buClr {A_NS}><a:srgbClr val="{color}"/></a:buClr>'))
    pPr.append(parse_xml(f'<a:buChar {A_NS} char="{char}"/>'))


def fill_tf(tf, paras, size=14, color=TEXT, font=BODY, bold=False, italic=False,
            align=PP_ALIGN.LEFT, spc=None, after=0, line=None):
    """paras: str | list of paragraphs. A paragraph is str | list of runs | dict.
    A run is str | (str, dict(b,i,c,sz,f,spc)). A dict paragraph has 'r' (runs) and
    optional 'align','after','before','bullet','sz','c','b','i','line'."""
    if isinstance(paras, str):
        paras = [paras]
    first = True
    for para in paras:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        opts = {}
        if isinstance(para, dict):
            opts = para
            runs = para["r"]
        else:
            runs = para
        if isinstance(runs, (str, tuple)):
            runs = [runs]
        p.alignment = opts.get("align", align)
        p.space_after = Pt(opts.get("after", after))
        if "before" in opts:
            p.space_before = Pt(opts["before"])
        ln = opts.get("line", line)
        if ln:
            p.line_spacing = ln
        if opts.get("bullet"):
            _bullet(p, color=opts.get("bc"), indent=opts.get("indent", 0.22))
        psz = opts.get("sz", size)
        pc = opts.get("c", color)
        pb = opts.get("b", bold)
        pi = opts.get("i", italic)
        for run in runs:
            if isinstance(run, tuple):
                t, ro = run
            else:
                t, ro = run, {}
            r = p.add_run()
            r.text = t
            _run_fmt(r, ro.get("sz", psz), ro.get("c", pc), ro.get("f", font),
                     ro.get("b", pb), ro.get("i", pi), ro.get("spc", spc))
    return tf


def text(s, x, y, w, h, paras, size=14, color=TEXT, font=BODY, bold=False, italic=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spc=None, after=0, line=None, name=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    tf.vertical_anchor = anchor
    fill_tf(tf, paras, size, color, font, bold, italic, align, spc, after, line)
    if name:
        tb.name = name
    return tb


def box(s, x, y, w, h, fill=GRY, line=None, lw=0.75, r=0.06, shape="rr", name=None):
    kind = {"rr": MSO_SHAPE.ROUNDED_RECTANGLE, "rect": MSO_SHAPE.RECTANGLE,
            "oval": MSO_SHAPE.OVAL, "diamond": MSO_SHAPE.DIAMOND,
            "chev": MSO_SHAPE.CHEVRON, "pent": MSO_SHAPE.PENTAGON}[shape]
    sh = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == "rr":
        # radius as a fraction of the shorter side -> keep corners ~r inches
        sh.adjustments[0] = min(0.5, r / min(w, h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    tf = sh.text_frame
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    if name:
        sh.name = name
    return sh


def shape_text(sh, paras, size=14, color=TEXT, font=BODY, bold=False, italic=False,
               align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0.08, spc=None):
    tf = sh.text_frame
    tf.word_wrap = True
    for m in ("margin_left", "margin_right"):
        setattr(tf, m, Inches(margin))
    tf.vertical_anchor = anchor
    fill_tf(tf, paras, size, color, font, bold, italic, align, spc)
    return sh


def arrow(s, x1, y1, x2, y2, color=MUTED, width=1.5, head=True, dash=False, name=None):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    if dash:
        ln.append(parse_xml(f'<a:prstDash {A_NS} val="dash"/>'))
    if head:
        ln.append(parse_xml(f'<a:tailEnd {A_NS} type="triangle" w="med" len="med"/>'))
    if name:
        c.name = name
    return c


def elbow(s, pts, color=MUTED, width=1.5, head=True):
    """Polyline through points (inches) built from straight connectors; head on last."""
    out = []
    for k in range(len(pts) - 1):
        (x1, y1), (x2, y2) = pts[k], pts[k + 1]
        out.append(arrow(s, x1, y1, x2, y2, color, width, head and k == len(pts) - 2))
    return out


def node(s, cx, cy, r, fill, label=None, tcolor=WHITE, size=10, line=None, lw=1.0):
    sh = box(s, cx - r, cy - r, 2 * r, 2 * r, fill=fill, line=line, lw=lw, shape="oval")
    if label is not None:
        shape_text(sh, label, size=size, color=tcolor, bold=True, margin=0)
    return sh


def picture(s, path, x, y, w=None, h=None, name=None, descr=None):
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    p = s.shapes.add_picture(path, Inches(x), Inches(y), **kw)
    if name:
        p.name = name
    if descr:
        p._element.nvPicPr.cNvPr.set("descr", descr)
    return p


NOTES = []


def notes(s, t):
    # Keynote Creator Studio refuses pptx files with notes slides, so notes go to a separate file
    NOTES.append(t)


# ---------------------------------------------------------------- slide furniture
def header(s, kicker, title, dark=False):
    text(s, 0.6, 0.42, 12.1, 0.3, kicker.upper(), size=10.5, bold=True,
         color=("F4A27F" if dark else ACC), spc=120, name="Kicker")
    text(s, 0.6, 0.68, 12.1, 0.7, title, size=30, bold=True, font=HEAD,
         color=(WHITE if dark else INK), name="Title")


def footer(s, n, dark=False):
    c = FAINT if not dark else "7C8696"
    text(s, 0.6, 7.06, 6, 0.25, "SN-LPA  ·  End-semester review  ·  Group 141", size=9, color=c, name="Footer")
    text(s, 11.73, 7.06, 1.0, 0.25, str(n), size=9, color=c, align=PP_ALIGN.RIGHT, name="Slide number")


def label(s, x, y, w, t, color=MUTED, size=9.5, align=PP_ALIGN.LEFT):
    return text(s, x, y, w, 0.25, t.upper(), size=size, bold=True, color=color, spc=100, align=align)


# ---------------------------------------------------------------- tables
NOSTYLE = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"


def _cell_props(cell, fill, bottom=None, bw=0.75, top=None):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    for e in list(tcPr):
        tcPr.remove(e)

    def ln(tag, col, w):
        if col is None:
            return f'<a:{tag} {A_NS} w="0"><a:noFill/></a:{tag}>'
        return (f'<a:{tag} {A_NS} w="{int(Pt(w))}"><a:solidFill><a:srgbClr val="{col}"/>'
                f'</a:solidFill></a:{tag}>')
    tcPr.append(parse_xml(ln("lnL", None, 0)))
    tcPr.append(parse_xml(ln("lnR", None, 0)))
    tcPr.append(parse_xml(ln("lnT", top, bw)))
    tcPr.append(parse_xml(ln("lnB", bottom, bw)))
    if fill:
        tcPr.append(parse_xml(f'<a:solidFill {A_NS}><a:srgbClr val="{fill}"/></a:solidFill>'))
    else:
        tcPr.append(parse_xml(f'<a:noFill {A_NS}/>'))


def table(s, x, y, colw, rows, size=12, rowh=0.32, header_fill=INK, header_color=WHITE,
          aligns=None, fills=None, bold_cells=(), color_cells=None, head_size=None, name=None,
          zebra=None):
    nr, nc = len(rows), len(colw)
    gf = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(colw)), Inches(rowh * nr))
    if name:
        gf.name = name
    tbl = gf.table
    tblPr = gf._element.graphic.graphicData.tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = NOSTYLE
    for j, w in enumerate(colw):
        tbl.columns[j].width = Inches(w)
    for i in range(nr):
        tbl.rows[i].height = Inches(rowh)
        for j in range(nc):
            cell = tbl.cell(i, j)
            v = rows[i][j]
            opts = {}
            if isinstance(v, tuple):
                v, opts = v
            hdr = i == 0
            fill = header_fill if hdr else (fills.get((i, j)) if fills else None)
            if fill is None and zebra and not hdr and i % 2 == 0:
                fill = zebra
            if fill is None and fills and ("row", i) in fills:
                fill = fills[("row", i)]
            _cell_props(cell, fill, bottom=(None if hdr else LINE), bw=0.75)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            al = (aligns[j] if aligns else PP_ALIGN.LEFT)
            col = header_color if hdr else (color_cells.get((i, j), TEXT) if color_cells else TEXT)
            b = hdr or (i, j) in bold_cells or opts.get("b", False)
            col = opts.get("c", col)
            fill_tf(tf, [v], size=(head_size or size) if hdr else opts.get("sz", size),
                    color=col, bold=b, align=al, italic=opts.get("i", False))
    return gf
