"""Human-only scene drawing. No raster image enters the learning policy."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .geometry import footprint
from .config import LIDAR_RAYS
from .sensors import scan_lidar

EGO_FILL_ALPHA = 90  # 0: transparent, 255: opaque; keep the outline solid.


def display_frame(state,scene,config,info,trajectory):
    size,margin=900,24
    xmin,ymin,xmax,ymax=scene.world.bounds
    scale=(size-2*margin)/(xmax-xmin)
    map_height=round((ymax-ymin)*scale+2*margin)
    canvas=Image.new('RGB',(size,map_height+140),'white')
    draw=ImageDraw.Draw(canvas)
    def point(x,y):
        return (margin+(x-xmin)*scale,margin+(ymax-y)*scale)
    def polygon(poly,fill=None,outline=None,width=2):
        vertices=[point(x,y) for x,y in poly.exterior.coords]
        draw.polygon(vertices,fill=fill)
        if outline is not None:
            draw.line(vertices,fill=outline,width=width)
    polygon(scene.world,fill=(240,243,244),outline=(45,55,65))
    if scene.target is not None:
        polygon(scene.target,fill=(218,237,224),outline=(64,135,91))
        polygon(footprint(scene.goal_state,config),outline=(110,163,126))
    scan=scan_lidar(state,scene,config)
    # Dashed sensor range circle; the viewport clips parts beyond the scene.
    for start in np.arange(0,2*math.pi,math.pi/36):
        angles=np.linspace(start,start+math.pi/72,4)
        points=[point(*(scan.origin+config.lidar_range*np.array([math.cos(a),math.sin(a)]))) for a in angles]
        draw.line(points,fill=(165,180,192),width=1)
    for obstacle in scene.obstacles:
        polygon(obstacle,fill=(44,49,54),outline=(20,24,28))
    origin=point(*scan.origin)
    for endpoint,kind in zip(scan.endpoints,scan.hit_types):
        color={'obstacle':(217,104,37),'boundary':(111,83,173),'none':(139,158,171)}[kind]
        p=point(*endpoint)
        draw.line([origin,p],fill=color,width=1)
        if kind=='none':
            draw.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),outline=color,width=1)
        else:
            draw.ellipse((p[0]-4,p[1]-4,p[0]+4,p[1]+4),fill=color)
    points=[point(x,y) for x,y in trajectory]
    if len(points)>1:
        draw.line(points,fill=(180,54,54),width=2)
    body_points=[point(x,y) for x,y in footprint(state,config).exterior.coords]
    # Blend the body fill over the existing trajectory, rays and target markings.
    ImageDraw.Draw(canvas,'RGBA').polygon(body_points,fill=(65,135,175,EGO_FILL_ALPHA))
    draw.line(body_points,fill=(24,72,108),width=2)
    x,y,theta=state[:3]
    nose=[point(x+(config.front-.3)*math.cos(theta)-side*config.width*.35*math.sin(theta),
                y+(config.front-.3)*math.sin(theta)+side*config.width*.35*math.cos(theta)) for side in (-1,1)]
    draw.line(nose,fill='white',width=3)
    draw.ellipse((origin[0]-4,origin[1]-4,origin[0]+4,origin[1]+4),fill=(250,229,90))
    goal=scene.goal_state
    center=np.asarray(scene.target.centroid.coords[0])
    axis=np.array([math.cos(goal[2]),math.sin(goal[2])])
    draw.line([point(*(center-axis)),point(*(center+axis))],fill=(50,120,70),width=3)
    # Keep all sensor primitives inside the map viewport.
    draw.rectangle((0,map_height,size,map_height+140),fill='white')
    font=ImageFont.load_default(size=17)
    control=info.get('physical_action',[0,0])
    lines=[
        f"{info.get('mode','check')} | episode={info.get('episode_id',0)} | steps={info.get('control_steps',0)} | reason={info.get('termination_reason') or 'running'} | reversals={info.get('direction_change_count',0)}",
        f"v={state[3]:.3f} m/s | steering={state[4]:.3f} rad | a={control[0]:.3f} | omega={control[1]:.3f}",
        f"reward={info.get('reward',0):.3f} | return={info.get('episode_return',0):.3f} | center error={info.get('position_error_m',0):.3f} m | parallel={math.degrees(info.get('heading_error_rad',0)):.1f} deg",
        f"{LIDAR_RAYS} rays / range={config.lidar_range:g} m | orange: obstacle | purple: boundary | hollow: no hit",
        f"layout={scene.layout_id} | dashed: sensing range | blue: ego | green: target | q: close viewer"]
    for i,line in enumerate(lines):
        draw.text((16,map_height+8+25*i),line,font=font,fill=(28,37,43))
    return np.asarray(canvas).copy()
