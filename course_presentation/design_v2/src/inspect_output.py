"""Inspect the actual saved package and compose contact sheets from Office renders."""

import argparse
from io import BytesIO
from pathlib import Path
import posixpath
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image, ImageDraw, ImageFont
import pymupdf

OUT = Path(__file__).resolve().parents[1]
WORK = OUT / ".work"
COUNT = 24
NS = {"p":"http://schemas.openxmlformats.org/presentationml/2006/main",
      "a":"http://schemas.openxmlformats.org/drawingml/2006/main",
      "r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def pdf_fonts(filename):
    with pymupdf.open(filename) as doc:
        for i,page in enumerate(doc):
            print(f"{i+1:02d}",sorted({font[3] for font in page.get_fonts()}))


def montage(source,filename,columns,width,label=True):
    height=round(width*9/16)
    padding,gap,cap=20,16,28 if label else 0
    rows=(len(source)+columns-1)//columns
    size=(2*padding+columns*width+(columns-1)*gap,
          2*padding+rows*(height+cap)+(rows-1)*gap)
    contact=Image.new("RGB",size,"#e5eceb")
    draw=ImageDraw.Draw(contact)
    font_name=Path("C:/Windows/Fonts/Inter-Regular.ttf")
    font=ImageFont.truetype(str(font_name),17) if font_name.is_file() else ImageFont.load_default()
    for i,file in enumerate(source):
        x=padding+(i%columns)*(width+gap)
        y=padding+(i//columns)*(height+cap+gap)
        with Image.open(file) as image:
            assert image.size==(2560,1440),file
            contact.paste(image.convert("RGB").resize((width,height),Image.Resampling.LANCZOS),(x,y))
        if label:
            draw.text((x+2,y+height+3),file.stem.split("_")[-1],font=font,fill="#192626")
    contact.save(filename)


def pilot():
    p=WORK/"pilot_pages"
    files=sorted(p.glob("Slide_*.png"))
    assert len(files)==12
    for i in range(6):
        montage([files[i],files[i+6]],WORK/f"pilot_pair_{i+1}.png",2,850)
    pdf_fonts(p/"pilot.pdf")


def validate_deck():
    deck=OUT/"PCN_Course_Presentation.pptx"
    with ZipFile(deck) as z:
        assert z.testzip() is None
        doc=ET.fromstring(z.read("ppt/presentation.xml"))
        size=doc.find("p:sldSz",NS)
        assert int(size.get("cx"))*9==int(size.get("cy"))*16
        assert len(doc.findall("p:sldIdLst/p:sldId",NS))==COUNT
        assets={name for name in z.namelist() if name.startswith("ppt/media/")}
        assert len(assets)>100 and all(q.endswith(".png") for q in assets)
        for asset in assets:
            with Image.open(BytesIO(z.read(asset))) as png:
                assert png.format=="PNG"
                png.load()
        for i in range(1,COUNT+1):
            slide=ET.fromstring(z.read(f"ppt/slides/slide{i}.xml"))
            note=ET.fromstring(z.read(f"ppt/notesSlides/notesSlide{i}.xml"))
            visible=" ".join(v.text or "" for v in slide.findall(".//a:t",NS))
            spoken=" ".join(v.text or "" for v in note.findall(".//a:t",NS))
            assert visible and spoken,i
            assert re.search(r"\\(?:cdot|frac|times|lambda|sum)\b",visible) is None,i
            pictures=slide.findall(".//a:blip",NS)
            rels=ET.fromstring(z.read(f"ppt/slides/_rels/slide{i}.xml.rels"))
            images={}
            for rel in rels:
                if rel.get("Type","").endswith("/image"):
                    assert rel.get("TargetMode","Internal")=="Internal"
                    target=rel.get("Target")
                    absolute=target.lstrip("/") if target.startswith("/") else posixpath.normpath(
                        posixpath.join("ppt/slides",target))
                    assert absolute in assets,(i,absolute)
                    images[rel.get("Id")]=absolute
            for picture in pictures:
                assert picture.get(f"{{{NS['r']}}}embed") in images,i
                assert picture.get(f"{{{NS['r']}}}link") is None,i
        print(f"{COUNT} slides, 16:9, notes present on every slide, and {len(assets)} embedded PNGs decoded.")


def final():
    validate_deck()
    files=sorted((OUT/"preview").glob("Slide_*.png"))
    assert len(files)==COUNT
    montage(files,OUT/"PREVIEW.png",4,467)
    for i in range(0,COUNT,4):
        montage(files[i:i+4],WORK/f"detail_{i+1:02d}_{i+4:02d}.png",2,850)
        montage(files[i:i+4],WORK/f"distance_{i+1:02d}_{i+4:02d}.png",2,640)
    filename=OUT/"PCN_Course_Presentation.pdf"
    with pymupdf.open(filename) as pdf:
        assert len(pdf)==COUNT and all(abs(p.rect.width/p.rect.height-16/9)<.001 for p in pdf)
    with ZipFile(OUT/"HD_previews.zip","w",ZIP_DEFLATED) as z:
        for file in files:
            z.write(file,file.name)
    sources=[OUT/"README.md",*sorted((OUT/"src").glob("*.*"))]
    sources.append(OUT.parent/"src/prepare_assets.py")
    with ZipFile(OUT/"Generation_Source.zip","w",ZIP_DEFLATED) as z:
        for file in sources:
            z.write(file,file.relative_to(OUT.parent))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    pilot() if args.pilot else final()
