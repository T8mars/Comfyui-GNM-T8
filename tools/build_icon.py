"""Compile the existing GNM viewport mark into a multi-size Windows application icon."""
from pathlib import Path
from PIL import Image, ImageDraw

def build():
    root = Path(__file__).resolve().parents[1]
    icon = Image.new("RGBA", (1024, 1024))
    draw = ImageDraw.Draw(icon)
    draw.rounded_rectangle((8, 8, 1015, 1015), radius=200, fill="#fff5f9", outline="#fb7299", width=18)
    def stroke(points, width, color):
        xy = [(80 + x*36, 80 + y*36) for x,y in points]
        draw.line(xy, color, width=width, joint="curve")
        r = width / 2
        for x,y in xy:
            draw.ellipse((x-r,y-r,x+r,y+r), fill=color)
    stroke([(2,6),(12,12),(22,6)], 49, "#c52f68")
    stroke([(3,16),(12,1),(21,16),(12,12),(3,16)], 41, "#fb7299")
    stroke([(12,12),(12,23)], 43, "#c52f68")
    stroke([(12,1),(22,6),(21,16),(12,23),(3,16),(2,6),(12,1)], 53, "#be185d")
    (root/"docs").mkdir(exist_ok=True)
    icon.resize((256, 256), Image.Resampling.LANCZOS).save(root/"docs/gnm.png")
    icon.save(root/"desktop/gnm.ico",sizes=[(n,n) for n in (16,20,24,32,40,48,64,96,128,256)])


if __name__=="__main__":
    build()
