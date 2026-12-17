"""Render the teaching notes' TeX expressions to self-contained SVG images."""

from io import BytesIO
import json
from pathlib import Path
import re
import sys

from matplotlib import rc_context
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser, math_to_image

TOKEN = re.compile(
    r"(^```[^\n]*\n[\s\S]*?^```[^\n]*|`+[^\n`]+`+)"
    r"|\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]"
    r"|\\\(([^\n]+?)\\\)|(?<![\\$])\$([^\n$]+?)\$(?!\$)", re.M
)
SIZE = 12


def expression(tex):
    packed = " ".join(tex.split())
    packed = re.sub(r"\\(?:dfrac|tfrac)\b", r"\\frac", packed)
    packed = re.sub(r"\\(?:dfrac|tfrac|frac)\s*([0-9])\s*([0-9])",
                    lambda m: rf"\frac{{{m[1]}}}{{{m[2]}}}", packed)
    packed = re.sub(r"\\(?:dfrac|tfrac|frac)\s*([0-9])\s*([A-Za-z])",
                    lambda m: rf"\frac{{{m[1]}}}{{{m[2]}}}", packed)
    packed = re.sub(r"\\(?:dfrac|tfrac|frac)\s*(\\[A-Za-z]+)\s*([0-9])",
                    lambda m: rf"\frac{{{m[1]}}}{{{m[2]}}}", packed)
    packed = re.sub(r"\\(bar|hat|mathbb|mathbf|mathrm|mathcal)\s+([A-Za-z])",
                    lambda m: rf"\{m[1]}{{{m[2]}}}", packed)
    packed = re.sub(r"\\(le|ge)(?![A-Za-z])", lambda m: "\\"+m[1]+"q", packed)
    packed = re.sub(r"\\(?:left|right)\s*(\\\|)", r"\1", packed)
    return "$" + packed + "$"


def build(source, output):
    content = source.read_text(encoding="utf-8")
    parser = MathTextParser("path")
    font = FontProperties(size=SIZE)
    formulas = []

    def replace(match):
        if match[1] is not None:
            return match[0]
        block = match[2] is not None or match[3] is not None
        tex = next(v for v in match.groups()[1:] if v is not None)
        formula = expression(tex)
        index = len(formulas)
        try:
            info = parser.parse(formula, dpi=72, prop=font)
            image = BytesIO()
            math_to_image(formula, image, prop=font, dpi=72, format="svg", color="#1d2629")
        except ValueError as error:
            raise SystemExit(f"{source.name}: {tex}\n{error}") from error
        formulas.append({"w":info.width/SIZE,"h":info.height/SIZE,
                         "depth":info.depth/SIZE,"svg":image.getvalue().decode("utf-8"),
                         "tex":tex.strip(),"block":block})
        token = f"PCNMATH{index}TOKEN"
        return "\n\n"+token+"\n\n" if block else token

    with rc_context({"mathtext.fontset":"stix","svg.fonttype":"path","svg.hashsalt":"pcn-notes"}):
        updated = TOKEN.sub(replace, content)
    output.write_text(json.dumps({"markdown":updated,"formulas":formulas},ensure_ascii=False),
                      encoding="utf-8")


if __name__=="__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
