import freetype
import numpy as np
from scipy.special import comb
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.path import Path
import matplotlib.patches as patches
import re
import sys
from svgpathtools import svg2paths
import svgpathtools
import math
import random

TAU = math.pi * 2

def normalize(v):
    norm = np.linalg.norm(v)
    if norm == 0: 
       return v
    return v / norm

def angleBetween(v1, v2):
    """ Returns the angle in radians between vectors 'v1' and 'v2'::

            >>> angle_between((1, 0, 0), (0, 1, 0))
            1.5707963267948966
            >>> angle_between((1, 0, 0), (1, 0, 0))
            0.0
            >>> angle_between((1, 0, 0), (-1, 0, 0))
            3.141592653589793
    """
    v1_u = normalize(v1)
    v2_u = normalize(v2)
    return np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))

def bezier(points, t):
    if len(points) == 2:
        return lerp(points[0], points[1], t)
    a = bezier(points[:-1],t)
    b = bezier(points[1:],t)
    return t*(b-a)+a

def quadraticBezier(p1, p2, p3, t):
    a = lerp(p1, p2, t)
    b = lerp(p2, p3, t)
    return t*(b-a)+a
    
def lerp(p1, p2, t):
    return t*(p2-p1)+p1

def bernstein_poly(i, n, t):
    """
     The Bernstein polynomial of n, i as a function of t
    """
    return comb(n, i) * ( t**(n-i) ) * (1 - t)**i

def bezier_curve(points, nTimes=50):
    """
       Given a set of control points, return the
       bezier curve defined by the control points.

       points should be a list of lists, or list of tuples
       such as [ [1,1], 
                 [2,3], 
                 [4,5], ..[Xn, Yn] ]
        nTimes is the number of time steps, defaults to 1000

        See http://processingjs.nihongoresources.com/bezierinfo/
    """

    nPoints = len(points)
    xPoints = np.array([p[0] for p in points])
    yPoints = np.array([p[1] for p in points])

    t = np.linspace(0.0, 1.0, nTimes)

    polynomial_array = np.array([ bernstein_poly(i, nPoints-1, t) for i in range(0, nPoints)   ])

    xvals = np.dot(xPoints, polynomial_array)
    yvals = np.dot(yPoints, polynomial_array)

    return xvals, yvals

def arcToBezier(px, py, cx, cy, rx, ry, rot=0, lflag=0, sflag=0):
    curves = []
    if rx == 0 or ry == 0: return []

    sinphi = math.sin(rot * TAU / 360)
    cosphi = math.cos(rot * TAU / 360)

    pxp = cosphi * (px - cx)/2 + sinphi * (py - cy)/2
    pyp = -sinphi * (px - cx)/2 + cosphi * (py - cy)/2

    if pxp == 0 and pyp ==0: return []

    rx = abs(rx)
    ry = abs(ry)

    lambda_ = (pxp**2)/(rx**2) + (pyp**2)/(ry**2)

    if lambda_ > 1:
        rx *= math.sqrt(lambda_)
        ry *= math.sqrt(lambda_)
    
    centerx, centery, ang1, ang2 = getArcCenter(px, py, cx, cy, rx, ry, lflag, sflag, sinphi, cosphi, pxp, pyp)

    ratio = abs(ang2) / (TAU/4)
    if abs(1-ratio) < 0.0000001:
        ratio = 1
    
    segments = max(math.ceil(ratio), 1)
    ang2 /= segments

    for i in range(math.ceil(segments)):
        curves.append(approxUnitArc(ang1, ang2))
        ang1 += ang2
    
    curveToBezier = lambda curve:(
        *mapToEllipse(curve[0], rx, ry, cosphi, sinphi, centerx, centery),
        *mapToEllipse(curve[1], rx, ry, cosphi, sinphi, centerx, centery),
        *mapToEllipse(curve[2], rx, ry, cosphi, sinphi, centerx, centery))

    return [curveToBezier(c) for c in curves]

def getArcCenter(px, py, cx, cy, rx, ry, lflag, sflag, sinphi, cosphi, pxp, pyp):
    rxsq = rx**2
    rysq = ry**2
    pxpsq = pxp**2
    pypsq = pyp**2

    radicant = (rxsq*rysq)-(rxsq*pypsq)-(rysq*pxpsq)

    if radicant < 0: radicant = 0

    radicant /= (rxsq*pypsq)+(rysq*pxpsq)
    radicant = math.sqrt(radicant) * (-1 if lflag == sflag else 1)

    centerxp = radicant*rx/ry*pyp
    centeryp = radicant*-ry/rx*pxp

    centerx = cosphi*centerxp-sinphi*centeryp+(px+cx)/2
    centery = sinphi*centerxp+cosphi*centeryp+(py+cy)/2

    vx1 = (pxp - centerxp)/rx
    vy1 = (pyp - centeryp)/ry
    vx2 = (-pxp - centerxp)/rx
    vy2 = (-pyp - centeryp)/ry

    ang1 = vectorAngle(1  , 0  , vx1, vy1)
    ang2 = vectorAngle(vx1, vy1, vx2, vy2)

    if(sflag == 0 and ang2 > 0):
        ang2 -= TAU
    if(sflag == 2 and ang2 < 0):
        ang2 += TAU
    
    return centerx, centery, ang1, ang2

def vectorAngle(ux, uy, vx, vy):
    sign = -1 if (ux*vy - uy*vx)<0 else 1
    dot = ux*vx+uy*vy
    if dot > 1: dot = 1
    if dot < -1: dot = -1
    return sign*math.acos(dot)

def approxUnitArc(ang1, ang2):
    a = 0.551915024494 if ang2 == 1.5707963267948966 else (
        -0.551915024494 if ang2 == -1.5707963267948966 else 4/3 * math.tan(ang2/4)
    )

    x1 = math.cos(ang1)
    y1 = math.sin(ang1)
    x2 = math.cos(ang1+ang2)
    y2 = math.sin(ang1+ang2)

    return ((x1-y1*a, y1+x1*a),(x2+y2*a, y2-x2*a), (x2, y2))

def mapToEllipse(pos, rx, ry, cosphi, sinphi, centerx, centery):
    x = pos[0]
    y = pos[1]

    x*=rx
    y*=ry

    xp = cosphi*x-sinphi*y
    yp = sinphi*x+cosphi*y

    return (xp+centerx, yp+centery)

def pathtoTxt(path):
    out = []
    prevPos = (1000000,1000000)
    for seg in path:
        if prevPos != (seg.start.real, seg.start.imag):
            out.append([('',seg.start.real,seg.start.imag)])
        if isinstance(seg, svgpathtools.path.CubicBezier):
            out[-1].append(('=B',seg.control1.real,seg.control1.imag))
            out[-1].append(('=B',seg.control2.real,seg.control2.imag))
            out[-1].append(('=',seg.end.real,seg.end.imag))
            prevPos = (seg.end.real,seg.end.imag)
            continue
        elif isinstance(seg, svgpathtools.path.Line):
            out[-1].append(('=',seg.end.real,seg.end.imag))
            prevPos = (seg.end.real,seg.end.imag)
            continue
        elif isinstance(seg, svgpathtools.path.Arc):
            curves = arcToBezier(
                seg.start.real, seg.start.imag,
                seg.end.real, seg.end.imag,
                seg.radius.real, seg.radius.imag,
                seg.rotation, 
                1 if seg.large_arc else 0,
                1 if seg.sweep else 0)
            for curve in curves:
                out[-1].append(('=B',curve[0],curve[1]))
                out[-1].append(('=B',curve[2],curve[3]))
                out[-1].append(('=',curve[4],curve[5]))
            prevPos = (seg.end.real,seg.end.imag)
            continue
        print(seg)
        print(type(seg))
        break
    return out

def smoothPath(path):
    segs = parsePathBySeg(path)
    newPath = []
    for seg in segs:
        newPath.append([seg[0], seg[-1]])
    path = bezierSmoothing(newPath)
    path[0] = ('', path[0][1], path[0][2])
    return path

def bezierSmoothing(path, errorThresh=0.0001):
    points = [np.array(path[0][0][1:3])]
    for seg in path:
        points.append(np.array(seg[-1][1:3]))
    
    print(f'Path length: {len(points)}')

    #find best starting position
    bestDist = 0
    bestRot = 0
    bestIdx = 0
    # for j,_ in enumerate(points):
        # print(f'Testing rotation: {j}')
        # endIdx = 4
        # while(True):
        #     sample = points[0:0+endIdx]
        #     act = []
        #     for i,e in enumerate(sample[:-1]):
        #         act.append(e)
        #         act.append(lerp(e, sample[i+1], 0.5))
        #     act.append(sample[-1])

        #     x,y = list(zip(*sample))
        #     params = getBezierParameters(x, y, degree=3)
        #     params = [np.array(p) for p in params]
        #     error, maxE = getBezierError(act, params)
        #     if error > errorThresh or maxE > errorThresh*10:
        #         endIdx -= 1
        #         break
        #     else:
        #         endIdx += 1
        # dist = np.linalg.norm(points[0]-points[endIdx])
        # if dist > bestDist:
        #     bestDist = dist
        #     bestRot = j
        #     bestIdx = endIdx
        # points = rotateRightList(points, 1)

    #rotate back to best rotation
    for i in range(bestRot):
        points = rotateRightList(points, 1)
    
    #find bezier splits
    currIdx = 0
    nextIdx = currIdx + 4
    splits = [0]
    curves = []
    while nextIdx < len(points):
        sample = points[currIdx:nextIdx]
        # print(currIdx,nextIdx)
        act = []
        for i,e in enumerate(sample[:-1]):
            act.append(e)
            act.append(lerp(e, sample[i+1], 0.5))
        act.append(sample[-1])

        #get dir
        aDir = normalize(np.array(points[currIdx])-np.array(points[currIdx-1]))
        bDir = normalize(np.array(points[nextIdx])-np.array(points[nextIdx-1]))

        x,y = list(zip(*sample))
        params = getBezierParameters(x, y, aDir=aDir*0.001, bDir=bDir*0.001, degree=3)
        params = [np.array(p) for p in params]
        error, maxE = getBezierError(act, params)
        isOverThresh = error > errorThresh or maxE > errorThresh*10
        if isOverThresh and (nextIdx-currIdx) > 4:
            # print('Found next split')
            curves.append(params)
            nextIdx -= 1
            splits.append(nextIdx)
            currIdx = nextIdx
            nextIdx = currIdx + 4
            continue
        if isOverThresh and (nextIdx-currIdx) <= 4:
            # print('Found next split')
            currIdx += 1
            nextIdx = currIdx + 4
            splits.append(currIdx)
            continue
        nextIdx += 1

    #get split bezier params
    nextCurve = 0
    beziers = []
    for i,e in enumerate(splits[:-1]):
        sample = points[e:splits[i+1]+1]
        if len(sample) >= 4:
            beziers.append(curves[nextCurve])
            nextCurve += 1
            continue
        for i,e in enumerate(sample[:-1]):
            beziers.append([(e[0], e[1]),(sample[i+1][0], sample[i+1][1])])

    #format data
    path = []
    if len(beziers) > 0:
        path.append(('',beziers[0][0][0],beziers[0][0][1]))
    for bezier in beziers:
        for e in bezier[1:-1]:
            path.append(('=B', e[0], e[1]))
        path.append(('=', bezier[-1][0], bezier[-1][1]))
    for p in points[splits[-1]:]:
        path.append(('=', p[0], p[1]))

    return path

def rotateRightList(l, num):
    return l[num:] + l[:num]

def rotateLeftList(l, num):
    return l[-num:] + l[:-num]

def getBezierError(points, params):
    accum = 0
    maxE = 0
    for point in points:
        ct = getClosestPoint(point, params)
        bp = bezier(params, ct)
        e = np.linalg.norm(bp-point)
        accum += e
        if e > maxE:
            maxE = e
    return accum/len(points), maxE

def bezierDistance(t, point, params):
    curvePoint = bezier(params, t)
    return np.sqrt((curvePoint[0] - point[0])**2 + (curvePoint[1] - point[1])**2)

def parsePathBySeg(path):
    newPath = []
    seg = []
    for point in path:
        seg.append(point)
        if point[0] == '=':
            newPath.append(seg)
            seg = [point]
    return newPath

def getBezierParameters(X, Y, aDir=None, bDir=None, degree=2):
    """ Least square qbezier fit using penrose pseudoinverse.

    Parameters:

    X: array of x data.
    Y: array of y data. Y[0] is the y point for X[0].
    degree: degree of the Bézier curve. 2 for quadratic, 3 for cubic.

    Based on https://stackoverflow.com/questions/12643079/b%C3%A9zier-curve-fitting-with-scipy
    and probably on the 1998 thesis by Tim Andrew Pastva, "Bézier Curve Fitting".
    """
    if degree < 1:
        raise ValueError('degree must be 1 or greater.')

    if len(X) != len(Y):
        raise ValueError('X and Y must be of the same length.')

    if len(X) < degree + 1:
        print(X, Y)
        raise ValueError(f'There must be at least {degree + 1} points to '
                         f'determine the parameters of a degree {degree} curve. '
                         f'Got only {len(X)} points.')

    def bpoly(n, t, k):
        """ Bernstein polynomial when a = 0 and b = 1. """
        return t ** k * (1 - t) ** (n - k) * comb(n, k)
        #return comb(n, i) * ( t**(n-i) ) * (1 - t)**i

    def bmatrix(T):
        """      """
        return np.matrix([[bpoly(degree, t, k) for k in range(degree + 1)] for t in T])

    def least_square_fit(points, M):
        M_ = np.linalg.pinv(M)
        return M_ * points

    T = np.linspace(0, 1, len(X))
    M = bmatrix(T)
    points = np.array(list(zip(X, Y)))
    
    if aDir is not None:
        points[0] = (points[0][0] + aDir[0], points[0][1] + aDir[1])

    if bDir is not None:
        points[-1] = (points[-1][0] - bDir[0], points[-1][1] - bDir[1])

    final = least_square_fit(points, M).tolist()
    final[0] = [X[0], Y[0]]
    final[len(final)-1] = [X[len(X)-1], Y[len(Y)-1]]
    return final

def getClosestPoint(point, params):
    result = minimize(bezierDistance, 0.5, args=(point, params), bounds=[(0, 1)])
    return result.x[0]

def main():
    filename = sys.argv[1]
    paths, attributes = svg2paths(filename)
    parseArr = []
    for path in paths:
        for e in pathtoTxt(path):
            parseArr.append(e)

    flat = [x for xs in parseArr for x in xs]

    x = [x for _,x,_ in flat]
    y = [y for _,_,y in flat]

    minx = min(x)
    maxx = max(x)
    miny = min(y)
    maxy = max(y)
    print(minx, maxx, miny, maxy)
    maxd = max((maxx-minx),(maxy-miny))

    yTransform = lambda y:(y-miny)/maxd
    xTransform = lambda x:(x-minx)/maxd
    pTransform = lambda p:(p[0],xTransform(p[1]),yTransform(p[2]))

    paths = []
    for i,e in enumerate(parseArr):
        # print(f'Smoothing: {i}')
        x = list(map(pTransform, e))
        # x = smoothPath(x)
        paths.append(x)

    dataConv = {'':Path.MOVETO, '=':Path.LINETO, '=B':Path.CURVE4}
    fig, ax = plt.subplots()
    colors = ['green', 'blue', 'red']
    for path in paths:
        path_data = [((x,y),dataConv[c]) for c,x,y in path]
        verts, codes = zip(*path_data)
        path = Path(verts, codes)
        x, y = zip(*path.vertices)
        line, = ax.plot(x, y, linewidth=1, marker='o', color='gray', linestyle='dashed', markersize=1)
        patch = patches.PathPatch(path, fill=False, color=random.choice(colors))
        ax.add_patch(patch)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_aspect('equal', adjustable='box')
    plt.show()

    outstr = f'0,0,1,1'
    for path in paths:
        outstr+='\n'
        for point in path:
            outstr+=f'{point[0]}{round(point[1],4)},{round(point[2],4)}'
    file = open(f'{filename.split(".")[0]}.txt','w')
    file.write(outstr)
    file.close()

if __name__ == '__main__':
    sys.setrecursionlimit(100000)
    main()

