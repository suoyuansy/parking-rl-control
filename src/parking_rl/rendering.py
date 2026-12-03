"""Geometry-derived policy images; human overlays never enter observations."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .geometry import footprint


def gray_image(state, scene, config, width=None, height=None):
    width, height = width or config.image_width, height or config.image_height
    image = Image.new('L', (width,height), 65)
    draw = ImageDraw.Draw(image)
    xmin,ymin,xmax,ymax = scene.world.bounds

    def point(x,y):
        return ((x-xmin)/(xmax-xmin)*(width-1), (ymax-y)/(ymax-ymin)*(height-1))

    def polygon(poly, fill=None, outline=None):
        draw.polygon([point(x,y) for x,y in poly.exterior.coords], fill=fill, outline=outline)

    parts = getattr(scene.drivable, 'geoms', [scene.drivable])
    for part in parts:
        polygon(part,235)
    if scene.target is not None:
        polygon(scene.target,185)
        goal = np.array([config.goal_x,config.goal_y,config.goal_heading,0,0])
        polygon(footprint(goal,config),outline=130)
        gx,gy = point(config.goal_x,config.goal_y)
        hx,hy = point(config.goal_x+math.cos(config.goal_heading),config.goal_y+math.sin(config.goal_heading))
        draw.line([(gx,gy),(hx,hy)],fill=130,width=2)
    for obstacle in scene.obstacles:
        polygon(obstacle,25)
    polygon(footprint(state,config),110)
    x,y,theta = state[:3]
    front = config.front-.35
    nose = [(x+front*math.cos(theta)-s*config.width*.35*math.sin(theta),
             y+front*math.sin(theta)+s*config.width*.35*math.cos(theta)) for s in (-1,1)]
    draw.line([point(*p) for p in nose],fill=245,width=max(1,width//300))
    px,py = point(x,y)
    draw.ellipse((px-1,py-1,px+1,py+1),fill=250)
    return np.asarray(image,dtype=np.uint8).copy()


def display_frame(state, scene, config, info, trajectory):
    image = Image.fromarray(gray_image(state,scene,config,960,640)).convert('RGB')
    canvas = Image.new('RGB',(960,752),'white')
    canvas.paste(image)
    draw = ImageDraw.Draw(canvas)
    xmin,ymin,xmax,ymax = scene.world.bounds
    points = [((x-xmin)/(xmax-xmin)*959,(ymax-y)/(ymax-ymin)*639) for x,y in trajectory]
    if len(points)>1:
        draw.line(points,fill=(180,50,40),width=2)
    font = ImageFont.load_default(size=19)
    lines = [f"{info.get('mode','demo')} | episode={info.get('episode_id',0)} | stage={info.get('stage','?')} | t={info.get('sim_time',0):.2f}s | reason={info.get('termination_reason') or 'running'}",
             f"v={state[3]:.3f} m/s  delta={state[4]:.3f} rad  a={info.get('physical_action',[0,0])[0]:.3f}  omega={info.get('physical_action',[0,0])[1]:.3f}",
             f"reward={info.get('reward',0):.3f}  return={info.get('episode_return',0):.3f}  position_error={info.get('position_error_m',0):.3f}m | q: close viewer"]
    for i,line in enumerate(lines):
        draw.text((12,650+i*31),line,font=font,fill='black')
    return np.asarray(canvas).copy()
