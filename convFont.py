import freetype
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
import matplotlib.patches as patches

class Format:
    SCALE = 1
    XOFF = 0
    YOFF = 0
    def move_to(a, ctx):
        ctx.append("\n{},{}".format(
            round((a.x+Format.XOFF)*Format.SCALE, 4), 
            round((a.y+Format.YOFF)*Format.SCALE, 4)))

    def line_to(a, ctx):
        ctx.append("={},{}".format(
            round((a.x+Format.XOFF)*Format.SCALE, 4), 
            round((a.y+Format.YOFF)*Format.SCALE, 4)))

    def conic_to(a, b, ctx):
        ctx.append("=B{},{}={},{}".format(
            round((a.x+Format.XOFF)*Format.SCALE, 4), 
            round((a.y+Format.YOFF)*Format.SCALE, 4), 
            round((b.x+Format.XOFF)*Format.SCALE, 4), 
            round((b.y+Format.YOFF)*Format.SCALE, 4)))

    def cubic_to(a, b, c, ctx):
        ctx.append("=B{},{}=B{},{}={},{}".format(
            round((a.x+Format.XOFF)*Format.SCALE, 4), 
            round((a.y+Format.YOFF)*Format.SCALE, 4), 
            round((b.x+Format.XOFF)*Format.SCALE, 4), 
            round((b.y+Format.YOFF)*Format.SCALE, 4), 
            round((c.x+Format.XOFF)*Format.SCALE, 4), 
            round((c.y+Format.YOFF)*Format.SCALE, 4)))

class FontReader:

    def getFontScale(face, chars):
        mx = 0
        my = 0
        minx = float('inf')
        miny = float('inf')
        
        for c in chars:
            face.load_char(c, freetype.FT_LOAD_DEFAULT)
            slot = face.glyph
            outline = slot.outline
            points = np.array(outline.points, dtype=[('x',float), ('y',float)])
            x, y = points['x'], points['y']
            if min(x) < minx: 
                minx = min(x)
            if min(y) < miny: 
                miny = min(y)
            if max(x)-min(x) > mx:
                mx = max(x)-min(x)
            if max(y)-min(y) > my:
                my = max(y)-min(y)
        return max(mx, my), minx, miny

    def formatFont(face, char):
        face.load_char(char, freetype.FT_LOAD_DEFAULT)
        ctx = []
        face.glyph.outline.decompose(ctx, move_to=Format.move_to, line_to=Format.line_to, conic_to=Format.conic_to, cubic_to=Format.cubic_to)
        return ''.join(ctx)

    def getBound(face, char):
        face.load_char(char, freetype.FT_LOAD_DEFAULT)
        slot = face.glyph
        outline = slot.outline
        points = np.array(outline.points, dtype=[('x',float), ('y',float)])
        x, y = points['x'], points['y']
        return min(x),min(y),max(x),max(y)

def main():
    face = freetype.Face(sys.argv[1])
    face.set_char_size( 18*64 )
    
    chars = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890'
    scale, minx, miny = FontReader.getFontScale(face, chars)
    Format.SCALE = 1/scale
    Format.XOFF = -minx
    Format.YOFF = -miny

    i = 0
    for char in chars:
        nx,ny,px,py = FontReader.getBound(face, char)
        txt = f'{round((nx+Format.XOFF)*Format.SCALE,4)},{round((ny+Format.YOFF)*Format.SCALE,4)},{round(px*Format.SCALE,4)},{round(py*Format.SCALE,4)}'
        txt += FontReader.formatFont(face, char)
        with open(f'res/{ord(char)}.txt', 'w') as file:
            file.write(txt)
        i+=1

if __name__ == '__main__':
    main();