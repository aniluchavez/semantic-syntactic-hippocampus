"""
Design schematic: layer 0 (lexical, word-alone) vs layer 36 (compositional,
in-context) embeddings, using the podcast sentence that contains "laughing"
twice. Writes an Illustrator-editable SVG (live text, flat shapes) + PNG.

Usage:
    python3 make_layer_schematic.py && rsvg-convert -z 2 layer0_vs_layer36_schematic.svg -o layer0_vs_layer36_schematic.png
"""
import random

W, H = 1440, 660
FONT = "Helvetica, 'Nimbus Sans', Arial, sans-serif"
INK, MUTED, FAINT, RULE = "#1F2937", "#6B7280", "#9CA3AF", "#CBD5E1"
GRAYS = ["#EEF0F3", "#D9DDE3", "#BCC3CC", "#9AA3AF", "#6B7280"]
BLUES = ["#E3EAF9", "#BCCDF0", "#93ADE4", "#668CD8", "#4468B5", "#2C4A8C"]
ACCENT, ACCENT_DARK = "#668CD8", "#2C4A8C"

words = ["And", "people", "were", "either", "laughing", "or", "crying,", "mostly", "laughing."]
L1, L2 = 4, 8
X0, DX = 250, 105
xs = [X0 + i * DX for i in range(len(words))]

NC, CW, CH, CG = 6, 20, 12, 2           # vector glyph: cells, cell w/h, gap
GH = NC * CH + (NC - 1) * CG
Y36, YSTACK, Y0, YIN = 196, 330, 452, 600

out = []
def add(s): out.append(s)

def text(x, y, s, size=15, fill=INK, weight="normal", anchor="middle", extra=""):
    add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
        f'font-weight="{weight}" text-anchor="{anchor}" {extra}>{s}</text>')

def glyph(cx, y, seed, palette, outline=None):
    rng = random.Random(seed)
    x = cx - CW / 2
    if outline:
        add(f'<rect x="{x-4}" y="{y-4}" width="{CW+8}" height="{GH+8}" rx="5" fill="none" '
            f'stroke="{outline}" stroke-width="1.5"/>')
    for k in range(NC):
        c = rng.choice(palette)
        add(f'<rect x="{x}" y="{y + k*(CH+CG)}" width="{CW}" height="{CH}" rx="2" fill="{c}"/>')

def arrow(x, y1, y2):
    add(f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2+6}" stroke="{RULE}" stroke-width="1.5"/>')
    add(f'<path d="M{x-4},{y2+7} L{x},{y2} L{x+4},{y2+7} Z" fill="{RULE}"/>')

add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
add(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')

# faint column bands behind the two "laughing" tokens
for i in (L1, L2):
    add(f'<rect x="{xs[i]-44}" y="{Y36-14}" width="88" height="{YIN-Y36+30}" rx="10" '
        f'fill="{ACCENT}" fill-opacity="0.07"/>')

# ---- attention arcs (layer 36) ----
def arc(i, j, w, color):
    a, b = xs[i], xs[j]
    h = 22 + 0.16 * abs(a - b)
    y = Y36 - 8
    add(f'<path d="M{a},{y} C{a},{y-h} {b},{y-h} {b},{y}" fill="none" stroke="{color}" '
        f'stroke-opacity="{0.25 + 0.75*w:.2f}" stroke-width="{0.8 + 2.6*w:.2f}" stroke-linecap="round"/>')

for j, w in [(0, .1), (1, .45), (2, .2), (3, .5)]:
    arc(L1, j, w, BLUES[2])
for j, w in [(1, .25), (3, .35), (L1, .55), (5, .3), (6, .7), (7, .95)]:
    arc(L2, j, w, ACCENT_DARK)

# ---- layer 36 row ----
for i, w in enumerate(words):
    if i == L1:
        glyph(xs[i], Y36, "ctx-laughing-1", BLUES, outline=ACCENT)
    elif i == L2:
        glyph(xs[i], Y36, "ctx-laughing-2b", BLUES, outline=ACCENT_DARK)
    else:
        glyph(xs[i], Y36, "ctx-" + w, GRAYS)
for i, lab in ((L1, "1"), (L2, "2")):
    add(f'<text x="{xs[i]}" y="{Y36+GH+22}" font-family="{FONT}" font-size="13" fill="{ACCENT_DARK}" '
        f'text-anchor="middle">laughing<tspan font-size="9" dy="3">{lab}</tspan></text>')

# ---- transformer stack ----
sx, sw, sh = X0 - 60, xs[-1] - X0 + 120, 62
for off, fill in ((14, "#F1F4F8"), (7, "#F6F8FB")):
    add(f'<rect x="{sx+off}" y="{YSTACK-off}" width="{sw}" height="{sh}" rx="10" fill="{fill}" stroke="{RULE}"/>')
add(f'<rect x="{sx}" y="{YSTACK}" width="{sw}" height="{sh}" rx="10" fill="#FFFFFF" stroke="{FAINT}"/>')
text(sx + sw/2, YSTACK + 27, "× 36 transformer blocks", 17, INK, "bold")
text(sx + sw/2, YSTACK + 48, "self-attention repeatedly mixes each word with the words around it", 13, MUTED)

for x in xs:
    arrow(x, Y0 - 6, YSTACK + sh + 2)            # layer 0 -> stack
    arrow(x, YSTACK - 16, Y36 + GH + (30 if x in (xs[L1], xs[L2]) else 6))  # stack -> layer 36

# ---- layer 0 row ----
for i, w in enumerate(words):
    if i in (L1, L2):
        glyph(xs[i], Y0, "lex-laughing", BLUES, outline=ACCENT)
    else:
        glyph(xs[i], Y0, "lex-" + w, GRAYS)

# ---- input words ----
for i, w in enumerate(words):
    col = ACCENT_DARK if i in (L1, L2) else INK
    wt = "bold" if i in (L1, L2) else "normal"
    text(xs[i], YIN, w, 16, col, wt)
    arrow(xs[i], YIN - 20, Y0 + GH + 6)

# ---- left row labels ----
LX = 40
text(LX, Y36 + 30, "Layer 36", 20, INK, "bold", "start")
text(LX, Y36 + 52, "compositional", 14, MUTED, anchor="start")
text(LX, Y36 + 70, "word in context", 14, MUTED, anchor="start")
text(LX, Y0 + 30, "Layer 0", 20, INK, "bold", "start")
text(LX, Y0 + 52, "lexical", 14, MUTED, anchor="start")
text(LX, Y0 + 70, "word alone", 14, MUTED, anchor="start")
text(LX, YIN, "Input", 14, MUTED, anchor="start")

# ---- right callouts ----
CX = 1190
def callout(y, seeds, outlines, sym, title, sub):
    glyph(CX, y, seeds[0], BLUES, outline=outlines[0])
    glyph(CX + 70, y, seeds[1], BLUES, outline=outlines[1])
    text(CX + 35, y + GH/2 + 9, sym, 26, INK)
    text(CX - 14, y + GH + 34, title, 15, INK, "bold", "start")
    text(CX - 14, y + GH + 53, sub, 13, MUTED, anchor="start")

callout(Y36 - 40, ("ctx-laughing-1", "ctx-laughing-2b"), (ACCENT, ACCENT_DARK), "≠",
        "Different vectors", "same word, different context")
callout(Y0 - 40, ("lex-laughing", "lex-laughing"), (ACCENT, ACCENT), "=",
        "Identical vectors", "context is ignored")
add(f'<line x1="{CX-40}" y1="70" x2="{CX-40}" y2="{YIN}" stroke="#E5E7EB" stroke-width="1"/>')

add('</svg>')
open("layer0_vs_layer36_schematic.svg", "w").write("\n".join(out))
print("wrote layer0_vs_layer36_schematic.svg")
