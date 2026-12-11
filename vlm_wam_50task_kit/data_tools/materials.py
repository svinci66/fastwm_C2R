"""Generate tabletop materials and opaque toy geometries from numbers only."""
from dataclasses import dataclass

import cv2
import numpy as np

H, W = 240, 320
Y, X = np.indices((H, W), dtype=np.float32)
PIXELS = np.stack([X, Y, np.ones_like(X)], axis=-1)
TABLE_Z, WALL_Y = .74, .40
ATLAS = 768
METRES_PER_TILE = .72
FAMILIES = ("dots", "check", "pinstripe", "stone", "grain", "fleck", "weave")
TABLE, WALL, TASK_OBJECT, ROBOT = 1, 2, 3, 4


def material(rng, family, light):
    y, x = np.indices((ATLAS, ATLAS), dtype=np.float32) / ATLAS
    angle = rng.uniform(0, 2*np.pi)
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    scale = rng.uniform(10, 32)
    low_noise = cv2.resize(rng.random((22, 22), dtype=np.float32), (ATLAS, ATLAS), interpolation=cv2.INTER_CUBIC)
    fine = cv2.resize(rng.random((250, 250), dtype=np.float32), (ATLAS, ATLAS), interpolation=cv2.INTER_LINEAR)
    lo = rng.uniform(8, 67, 3)
    hi = rng.uniform(132, 240, 3)
    duty = .35 if light else .65
    if family == "dots":
        p = np.hypot(np.mod(u*scale,1)-.5, np.mod(v*scale,1)-.5)
        tone = (p > (.30 if light else .47)).astype("f")
    elif family == "check":
        tone = ((np.floor(u*scale)+np.floor(v*scale)) % 2).astype("f")
    elif family == "pinstripe":
        tone = ((u*scale*1.25 + .1*np.sin(v*15))%1 > duty).astype("f")
    elif family == "stone":
        t = np.sin(54*u + 15*low_noise + 4*fine)
        tone = np.clip(abs(t) * (2.1 if light else 1.15), 0, 1) ** (1.7 if light else 3.0)
    elif family == "grain":
        tone = np.clip(.53 + .29*np.sin(v*scale*12+6*low_noise)+.42*(low_noise-.5),0,1)
        if not light:
            tone **= 2
    elif family == "weave":
        tone = .15 + .72*(np.cos(u*scale*6)*np.cos(v*scale*6) > 0) + .1*np.cos(v*scale*23)
    else:
        tone = (fine > (.43 if light else .57)).astype("f")*.81 + low_noise*.18
    texture = lo + tone[...,None]*(hi-lo)
    texture += ((low_noise-.5)*17+(fine-.5)*14)[...,None]
    return np.ascontiguousarray(np.uint8(np.clip(texture, 2, 248)))


def tint(rgb, brightness):
    return tuple(int(c) for c in np.clip(np.array(rgb)*brightness, 0, 255))


@dataclass
class Solid:
    polygons: list
    shadow: np.ndarray
    position: list
    radius: float
    points: np.ndarray
    faces: list
    face_indices: np.ndarray
    face_lengths: np.ndarray


def solid(rng, x, y, tall=False):
    radius = float(rng.uniform(.024, .068) if tall else rng.uniform(.026, .057))
    sides = int(rng.choice([4,5,6,8,12]))
    theta = rng.uniform(0,2*np.pi) + np.arange(sides)*2*np.pi/sides
    rx, ry = radius, radius*rng.uniform(.50,1.10)
    xy = np.stack([rx*np.cos(theta),ry*np.sin(theta)],1)
    height = rng.uniform(.020, .115) if tall else rng.uniform(.018, .073)
    profile = rng.choice(["cap","knob","taper","double"])
    if profile == "cap": levels = [(0,.86),(.16,1),(.72,1),(.72,.94),(1,.82)]
    elif profile == "knob": levels = [(0,.94),(.22,1),(.24,.58),(.92,.58),(1,.45)]
    elif profile == "double": levels = [(0,.74),(.28,1),(.48,.70),(.75,.79),(1,.56)]
    else: levels = [(0,.95),(.18,1),(.94,.55),(1,.42)]
    bandcolor = rng.uniform(40,242,3)
    accent = rng.uniform(35,241,3)
    rings = [np.c_[xy*r+np.array([x,y]),np.full(sides,TABLE_Z+z*height)] for z,r in levels]
    shine = (np.cos(theta+.6)*.26+.77)
    polygons = []
    for k in range(len(rings)-1):
        for i in range(sides):
            j=(i+1)%sides
            points=np.stack([rings[k][i],rings[k][j],rings[k+1][j],rings[k+1][i]])
            polygons.append((points,tint(accent if k==1 else bandcolor,shine[i]*(1-.07*(k%2)))))
    top_color=tint(accent,1.15)
    polygons.append((rings[-1],top_color))
    center = np.array([x,y,rings[-1][0,2]])
    polygons.append(((rings[-1]-center)*.49+center,tint(bandcolor,.52)))
    offset = np.array([.012,-.008,.0001])
    shadow=rings[0]+offset
    polys = [p for p, _ in polygons]
    points, index = np.unique(np.concatenate(polys),axis=0,return_inverse=True)
    face_lengths=np.array(list(map(len,polys)),dtype=np.int32)
    faces=np.split(index,np.cumsum(face_lengths)[:-1])
    maxlen=int(face_lengths.max())
    indices=np.array([np.pad(f,(0,maxlen-len(f)),mode="edge") for f in faces],np.int32)
    return Solid(polygons,shadow,[x,y],radius,points,faces,indices,face_lengths)


def camera_geometry(K, extr):
    R, t=extr[:,:3],extr[:,3]
    origin = -R.T @ t
    rays = (PIXELS @ np.linalg.inv(K).T) @ R
    return origin, rays


def map_for_plane(origin, rays, axis, position, dims, metres_per_tile=METRES_PER_TILE):
    with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
        distance=(position-origin[axis])/rays[:,:,axis]
        vals=[np.remainder((origin[d]+rays[:,:,d]*distance)*ATLAS/metres_per_tile+ATLAS/2,ATLAS) for d in dims]
    return tuple(np.nan_to_num(v.astype("f"),copy=False) for v in vals)


def project_polygon(points, K, extr):
    cam=points @ extr[:,:3].T+extr[:,3]
    if np.any(cam[:,2]<=.005):
        return None
    pix=cam @ K.T
    uv=pix[:,:2] / pix[:,2:]
    if uv[:,0].max()<0 or uv[:,1].max()<0 or uv[:,0].min()>=W or uv[:,1].min()>=H:
        return None
    return np.rint(np.clip(uv, -16000,16000)).astype(np.int32),float(cam[:,2].mean())


def bulb_lut(rng):
    exposure=rng.uniform(.88,1.12)
    temp=rng.uniform(-.065,.065)
    contrast=rng.uniform(.91,1.09)
    gamma=rng.uniform(.93,1.07)
    gains=np.array([1+temp,1+rng.uniform(-.02,.02),1-temp])
    levels=np.arange(256,dtype=float)[:,None]/255
    arr=((levels**gamma-.5)*contrast+.5)*exposure*gains
    return np.ascontiguousarray(np.rint(np.clip(arr*255,0,255)).astype("uint8").reshape(1,256,3))


def bulb_lut_v2(rng):
    extreme = bool(rng.random() < 0.15)
    if extreme:
        exposure = rng.uniform(0.50, 1.48)
        gains = 1.0 + rng.uniform(-0.28, 0.28, 3)
        contrast = rng.uniform(0.70, 1.35)
        gamma = rng.uniform(0.68, 1.35)
    else:
        exposure = rng.uniform(0.68, 1.32)
        gains = 1.0 + rng.uniform(-0.18, 0.18, 3)
        contrast = rng.uniform(0.80, 1.24)
        gamma = rng.uniform(0.78, 1.24)
    levels = np.arange(256, dtype=float)[:, None] / 255.0
    arr = ((levels ** gamma - 0.5) * contrast + 0.5) * exposure * gains
    return np.ascontiguousarray(np.rint(np.clip(arr * 255.0, 0, 255)).astype("uint8").reshape(1, 256, 3))


def bulb_lut_v3(rng):
    # Calibrated against RoboTwin crazy_random_light_rate=0.02 (2x safety margin = 4%)
    # to avoid washing out low-contrast/wall-adjacent targets (e.g. open_microwave, grab_roller).
    extreme = bool(rng.random() < 0.04)
    if extreme:
        exposure = rng.uniform(0.55, 1.42)
        gains = 1.0 + rng.uniform(-0.25, 0.25, 3)
        contrast = rng.uniform(0.74, 1.30)
        gamma = rng.uniform(0.72, 1.30)
    else:
        exposure = rng.uniform(0.72, 1.28)
        gains = 1.0 + rng.uniform(-0.16, 0.16, 3)
        contrast = rng.uniform(0.82, 1.22)
        gamma = rng.uniform(0.80, 1.22)
    levels = np.arange(256, dtype=float)[:, None] / 255.0
    arr = ((levels ** gamma - 0.5) * contrast + 0.5) * exposure * gains
    return np.ascontiguousarray(np.rint(np.clip(arr * 255.0, 0, 255)).astype("uint8").reshape(1, 256, 3))


def lighting_ramp_v2(rng):
    xn = (X / max(W - 1, 1)) * 2.0 - 1.0
    yn = (Y / max(H - 1, 1)) * 2.0 - 1.0
    angle = rng.uniform(0.0, 2.0 * np.pi)
    slope = rng.uniform(-0.18, 0.18)
    ramp = 1.0 + slope * (xn * np.cos(angle) + yn * np.sin(angle))
    if rng.random() < 0.5:
        cx, cy = rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)
        sigma = rng.uniform(0.55, 1.25)
        spot = rng.uniform(-0.22, 0.24)
        ramp = ramp + spot * np.exp(-((xn - cx) ** 2 + (yn - cy) ** 2) / (2.0 * sigma * sigma))
    return np.clip(ramp, 0.72, 1.28).astype(np.float32)[:, :, None]


def lighting_ramp_v3(rng):
    if rng.random() >= 0.70:
        return None
    xn = (X / max(W - 1, 1)) * 2.0 - 1.0
    yn = (Y / max(H - 1, 1)) * 2.0 - 1.0
    angle = rng.uniform(0.0, 2.0 * np.pi)
    slope = rng.uniform(-0.14, 0.14)
    ramp = 1.0 + slope * (xn * np.cos(angle) + yn * np.sin(angle))
    if rng.random() < 0.40:
        cx, cy = rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)
        sigma = rng.uniform(0.60, 1.30)
        spot = rng.uniform(-0.18, 0.18)
        ramp = ramp + spot * np.exp(-((xn - cx) ** 2 + (yn - cy) ** 2) / (2.0 * sigma * sigma))
    return np.clip(ramp, 0.78, 1.22).astype(np.float32)[:, :, None]


class Scene:
    def __init__(self, ep, split, variant, target_xy, wrist_xy, aug_profile="v1"):
        seed=[213217,0 if split=="train" else 703,ep,variant]
        rng=np.random.default_rng(seed)
        self.aug_profile = aug_profile
        self.family=FAMILIES[(ep*3+(variant-1))%len(FAMILIES)]
        self.wall_family=FAMILIES[(ep+variant*2+1)%len(FAMILIES)]
        self.table_tex=material(rng,self.family, bool((ep+variant)%2))
        self.wall_tex=material(rng,self.wall_family, bool((ep+variant+1)%2))
        self.metres_per_tile = METRES_PER_TILE
        self.wall_metres_per_tile = METRES_PER_TILE
        self.light_ramp = None
        is_modern = aug_profile in ("v2", "v3")
        if aug_profile == "v3":
            self.lut = bulb_lut_v3(rng)
            self.light_ramp = lighting_ramp_v3(rng)
            self.paint_wall = bool(rng.random() < 0.75)
            self.metres_per_tile = float(rng.uniform(0.35, 1.05))
            self.wall_metres_per_tile = float(rng.uniform(0.50, 1.25))
        elif aug_profile == "v2":
            self.lut = bulb_lut_v2(rng)
            self.light_ramp = lighting_ramp_v2(rng)
            self.paint_wall = bool(rng.random() < 0.85)
            self.metres_per_tile = float(rng.uniform(0.35, 1.05))
            self.wall_metres_per_tile = float(rng.uniform(0.45, 1.20))
        else:
            self.lut=bulb_lut(rng)
            self.paint_wall=variant==2 or (variant==3 and ep%2==0)
        self.solids=[]
        positions = []
        angle = rng.uniform(0,2*np.pi)
        # Deliberately place geometries in the target neighbourhood and in each
        # wrist's initial visible workspace, fixed in world coordinates across time.
        n_near = int(rng.integers(3, 7 if is_modern else 6))
        for i in range(n_near):
            a = angle+2*np.pi*i/n_near; r=rng.uniform(.043,.125)
            positions.append(target_xy+r*np.array([np.cos(a),np.sin(a)]))
        n_wrist = 4 if is_modern else 3
        for xy in wrist_xy:
            for _ in range(n_wrist):
                positions.append(xy+rng.uniform(-.075,.075,2))
        n_table = int(rng.integers(8, 15)) if is_modern else int(rng.integers(6, 11))
        for _ in range(n_table):
            positions.append(rng.uniform([-.39,-.28],[.39,.29]))
        tall = is_modern
        for xy in positions:
            x,y=np.clip(xy,[-.54,-.30],[.54,.29])
            self.solids.append(solid(rng,x,y,tall=tall))

    def render(self, rgb, labels, K, extr):
        table=labels==TABLE
        wall=labels==WALL
        paint=table | (wall & self.paint_wall)
        foreground=(labels==ROBOT)|(labels==TASK_OBJECT)
        assert not np.any(paint & foreground)
        origin,rays=camera_geometry(np.asarray(K,np.float32),np.asarray(extr,np.float32))
        maps=map_for_plane(origin,rays,2,TABLE_Z,(0,1),self.metres_per_tile)
        replacement=cv2.remap(self.table_tex,*maps,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        if self.paint_wall and np.any(wall):
            wmaps=map_for_plane(origin,rays,1,WALL_Y,(0,2),self.wall_metres_per_tile)
            wallpix=cv2.remap(self.wall_tex,*wmaps,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
            replacement[wall]=wallpix[wall]
        # Draw visible polygons back-to-front. The real clean actors are composited
        # last using the original labels, including their silhouette at every edge.
        shadows=np.zeros((H,W),np.uint8)
        silhouettes=np.zeros((H,W),np.uint8)
        visible=[]
        for item in self.solids:
            sp=project_polygon(item.shadow,K,extr)
            if sp is not None:
                cv2.fillConvexPoly(shadows,sp[0],160,lineType=cv2.LINE_AA)
            # A 3D bounding sphere culls the majority of offscreen wrist objects.
            center=extr[:,:3] @ np.array([*item.position,TABLE_Z+.035])+extr[:,3]
            radius=item.radius+.045
            if center[2]+radius<=.005:
                continue
            if center[2]>radius:
                sx,sy=(K @ center)[:2]/center[2]
                rx = (max(K[0,0],K[1,1])+max(abs(sx-K[0,2]),abs(sy-K[1,2])))*radius/(center[2]-radius)
                if sx+rx<0 or sx-rx>W or sy+rx<0 or sy-rx>H:
                    continue
            cams=item.points @ extr[:,:3].T+extr[:,3]
            projected=cams @ K.T
            uv=projected[:,:2]/np.maximum(projected[:,2:],.005)
            screen=np.rint(np.clip(uv,-16000,16000)).astype(np.int32)
            if np.any(cams[:,2]<=.005):
                eligible=(cams[item.face_indices,2]>.005).all(axis=1)
            else:
                eligible=np.ones(len(item.faces),bool)
            depth=np.add.reduceat(cams[np.concatenate(item.faces),2],np.r_[0,np.cumsum(item.face_lengths)[:-1]])/item.face_lengths
            for i in np.flatnonzero(eligible):
                visible.append((depth[i],screen[item.faces[i]],item.polygons[i][1]))
        shadow=cv2.GaussianBlur(shadows,(5,5),1)
        replacement = (replacement.astype(np.uint16) * (255-shadow.astype(np.uint16)[:,:,None]//2) // 255).astype("uint8")
        for _,pixels,color in sorted(visible,key=lambda t:t[0],reverse=True):
            cv2.fillConvexPoly(replacement,pixels,color,lineType=cv2.LINE_AA)
            cv2.fillConvexPoly(silhouettes,pixels,255,lineType=cv2.LINE_AA)
        image=rgb.copy()
        image[paint]=replacement[paint]
        assert np.array_equal(image[~paint],rgb[~paint])
        image=cv2.LUT(image,self.lut)
        ref_fg = cv2.LUT(rgb,self.lut)
        if self.light_ramp is not None:
            image = np.clip(np.rint(image.astype(np.float32) * self.light_ramp), 0, 255).astype(np.uint8)
            ref_fg = np.clip(np.rint(ref_fg.astype(np.float32) * self.light_ramp), 0, 255).astype(np.uint8)
        fg_error=np.any(image!=ref_fg,axis=-1)&foreground
        assert not np.any(fg_error)
        # This tests assignment coverage, without falsely counting a colour
        # coincidence with the original table as an unmodified pixel.
        assert np.all(paint[table])
        object_mask=(labels==TASK_OBJECT).astype(np.uint8)
        near=cv2.dilate(object_mask,np.ones((19,19),np.uint8)).astype(bool) & table
        close_object=int(np.count_nonzero((silhouettes>127) & near))
        stats=dict(near_task_table_px=int(near.sum()),near_task_object_px=close_object,table_mean=float(image[table].mean()) if table.any() else None,
                   table_px=int(table.sum()),wall_px=int(wall.sum()),paint_px=int(paint.sum()),
                   object_px=int(np.count_nonzero((silhouettes>127)&paint)),task_entity_px=int((labels==TASK_OBJECT).sum()),
                   robot_px=int((labels==ROBOT).sum()),foreground_tint_mismatch_px=int(fg_error.sum()),
                   unchanged_table_rgb=int(np.count_nonzero(np.all(image==rgb,axis=-1)&table)))
        return image,stats
