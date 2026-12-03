"""
Schematic for Fig. 2A: each GPT-2 word embedding = syntactic part (X-bar, average over
syntactic rewrites) + semantic part (remainder), at layer 0 (lexical) and layer 36
(compositional). Illustrative values only. Writes an Illustrator-editable SVG.

Usage:
    python3 make_fig2A_decomposition.py && rsvg-convert -z 2 fig2A_decomposition.svg -o fig2A_decomposition.png \
        && rsvg-convert -f pdf fig2A_decomposition.svg -o fig2A_decomposition.pdf
"""
import random

W, H = 1180, 560
FONT = "Helvetica, 'Nimbus Sans', Arial, sans-serif"
INK, MUTED, RULE = "#1F2937", "#6B7280", "#CBD5E1"
SEM, SYN = "#668CD8", "#CC3300"            # semantic blue, syntactic red (as in Fig. 2B)
SEM_T = ["#DCE6F8", "#B3C6EE", "#8AA6E2", "#668CD8", "#4468B5"]
SYN_T = ["#F8D9CC", "#EFAE93", "#E2805A", "#CC3300", "#9E2800"]
GRAY_T = ["#EEF0F3", "#D9DDE3", "#BCC3CC", "#9AA3AF", "#6B7280"]
NC, CW, CH, CG = 8, 22, 22, 3               # cells per vector, cell size, gap
VW = NC * CW + (NC - 1) * CG

out = []
def add(s): out.append(s)
def text(x, y, s, size=15, fill=INK, weight="normal", anchor="middle", style="normal"):
    add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
        f'font-weight="{weight}" font-style="{style}" text-anchor="{anchor}">{s}</text>')
EM = {"X": .667, "−": .584, " ": .278, "⁰": .36, "³": .36, "⁶": .36}
def sym(cx, y, parts, size=16, fill=INK):
    """Math label centered at cx; parts = [(text, overline), ...]. Overline drawn as a real line
    (combining macrons / text-decoration don't render reliably)."""
    widths = [sum(EM.get(ch, .55) for ch in t) * size for t, _ in parts]
    x = cx - sum(widths) / 2
    for (t, ol), w in zip(parts, widths):
        add(f'<text x="{x:.1f}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" font-style="italic">{t}</text>')
        if ol:
            xw = EM["X"] * size
            add(f'<line x1="{x+1:.1f}" y1="{y-size*0.82:.1f}" x2="{x+xw-1:.1f}" y2="{y-size*0.82:.1f}" stroke="{fill}" stroke-width="1.4"/>')
        x += w


def vec(x, y, idx, pal, outline=None):
    if outline:
        add(f'<rect x="{x-4}" y="{y-4}" width="{VW+8}" height="{CH+8}" rx="5" fill="none" stroke="{outline}" stroke-width="1.5"/>')
    for k, i in enumerate(idx):
        add(f'<rect x="{x + k*(CW+CG)}" y="{y}" width="{CW}" height="{CH}" rx="3" fill="{pal[i]}"/>')

rng = random.Random(3)
def pattern(): return [rng.randrange(5) for _ in range(NC)]

add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
add(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')

X0, XEQ, XSYN, XPLUS, XSEM = 150, 360, 395, 610, 645
def row(y, layer, xlab, synlab, semlab, sub, L):
    text(40, y + 6, f"Layer {layer}", 20, INK, "bold", anchor="start")
    text(40, y + 28, sub, 13, MUTED, anchor="start")
    vec(X0, y - 8, pattern(), GRAY_T)
    text(X0 + VW / 2, y + 40, xlab, 14, MUTED)
    sym(X0 + VW / 2, y + 62, [("X" + L, False)])
    text(XEQ + 17, y + 10, "=", 28, INK)
    vec(XSYN, y - 8, pattern(), SYN_T, outline=SYN)
    text(XSYN + VW / 2, y + 40, synlab, 14, SYN, "bold")
    sym(XSYN + VW / 2, y + 62, [("X", True), (L, False)], fill=SYN)
    text(XPLUS + 17, y + 10, "+", 28, INK)
    vec(XSEM, y - 8, pattern(), SEM_T, outline=SEM)
    text(XSEM + VW / 2, y + 40, semlab, 14, SEM, "bold")
    sym(XSEM + VW / 2, y + 62, [("X" + L + " − ", False), ("X", True), (L, False)], fill=SEM)

text(X0 + VW / 2, 52, "GPT-2 embedding of “happy”", 14, MUTED)
text(XSYN + VW / 2, 52, "syntax", 16, SYN, "bold")
text(XSEM + VW / 2, 52, "semantics", 16, SEM, "bold")
text(XSYN + VW / 2, 72, "average over rewrites", 12, MUTED)
text(XSEM + VW / 2, 72, "what remains", 12, MUTED)

row(140, 36, "word in context", "compositional syntax", "compositional semantics", "words in context", "³⁶")

# transformer stack between rows
sx, sw = X0 - 10, XSEM + VW - X0 + 20
for off, fill in ((10, "#F1F4F8"), (5, "#F6F8FB")):
    add(f'<rect x="{sx+off}" y="{258-off}" width="{sw}" height="40" rx="8" fill="{fill}" stroke="{RULE}"/>')
add(f'<rect x="{sx}" y="258" width="{sw}" height="40" rx="8" fill="#FFFFFF" stroke="#9CA3AF"/>')
text(sx + sw / 2, 284, "× 36 transformer blocks: each word is combined with the words before it", 13, MUTED)

row(360, 0, "word alone", "lexical syntax", "lexical semantics", "word alone", "⁰")

# inset: where X-bar comes from
ix, iy = 900, 110
add(f'<rect x="{ix-20}" y="{iy-40}" width="270" height="400" rx="12" fill="#FBFBFC" stroke="#E5E7EB"/>')
text(ix + 115, iy - 12, "How the syntax part is made", 15, INK, "bold")
text(ix + 115, iy + 8, "same syntax, different words", 12, MUTED)
for k, (w, tw) in enumerate((("not very happy", ""), ("dimly so true", ""), ("wildly right good", ""), ("even so hysterical", ""))):
    y = iy + 40 + k * 52
    text(ix, y + 4, f"“{w}”", 12, INK if k == 0 else MUTED, "bold" if k == 0 else "normal", anchor="start")
    vec(ix + 10, y + 12, pattern(), GRAY_T if k else GRAY_T)
text(ix + 115, iy + 252, "average the rewrites (up to 10)", 12, MUTED)
add(f'<path d="M{ix+115},{iy+262} L{ix+115},{iy+284}" stroke="{MUTED}" stroke-width="1.5"/>')
add(f'<path d="M{ix+110},{iy+280} L{ix+115},{iy+288} L{ix+120},{iy+280} Z" fill="{MUTED}"/>')
vec(ix + 10, iy + 296, pattern(), SYN_T, outline=SYN)
text(ix + 115, iy + 342, "syntax: meanings cancel,", 12, SYN, "bold")
text(ix + 115, iy + 358, "shared structure remains", 12, SYN, "bold")

add('</svg>')
open("fig2A_decomposition.svg", "w").write("\n".join(out))
print("wrote fig2A_decomposition.svg")
