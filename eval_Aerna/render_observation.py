"""Export a single recorded near-slot observation as a 10 Hz RGB and telemetry replay."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


fonts = {n: ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', n, index=2)
         for n in (15, 17, 20, 23, 28)}


def draw_frame(rgb, row, trace, slot):
    canvas = Image.new('RGB', (960, 540), '#101a2a')
    draw = ImageDraw.Draw(canvas)
    canvas.paste(Image.fromarray(rgb).resize((448, 448), Image.Resampling.NEAREST), (24, 57))
    step = row['step'] + 1
    hit = bool(row['contacts'])
    color = '#ffae69' if hit else '#69dcc2'
    label = '触发碰撞判据 · 继续' if hit else '本步未触发碰撞判据'
    draw.text((24, 11), f'ACT    /    {slot.upper()}    近箱放货    ·    模型前视 RGB', '#f2f6fc', fonts[23])
    draw.text((507, 14), f'{step:03d} / {len(trace):03d} 步    ·    {step/10:.1f} 秒', '#d2deef', fonts[20])
    draw.rounded_rectangle((504, 57, 935, 113), 8, fill='#202f42')
    draw.ellipse((520, 79, 532, 91), fill=color)
    draw.text((546, 67), label, color, fonts[23])
    x, y, _ = row['next_pose']
    _, lift, shift = row['next_fork']
    values = [('车体位置 X / Y', f'{x:.2f}  /  {y:.2f} m'),
              ('货叉升降', f'{100*lift:.1f} cm'), ('货叉横移', f'{100*shift:+.1f} cm')]
    for n, (key, value) in enumerate(values):
        draw.text((507, 135 + 47*n), key, '#adc1d7', fonts[20])
        draw.text((931, 130 + 47*n), value, '#ffffff', fonts[23], anchor='ra')
    draw.text((507, 293), '实测升降高度（厘米）', '#adc1d7', fonts[17])
    for level in (0, 20, 40):
        line = 450 - 3 * level
        draw.line((544, line, 930, line), fill='#30425a')
        draw.text((507, line - 12), str(level), '#adc1d7', fonts[15])
    draw.line(trace, fill='#476074', width=2)
    if step > 1:
        draw.line(trace[:step], fill='#69dcc2', width=3)
    px, py = trace[step-1]
    draw.ellipse((px-4, py-4, px+4, py+4), fill=color)
    draw.text((506, 477), '物理碰撞开启   /   碰撞仅记录   /   10 Hz', '#a6bbd1', fonts[17])
    return canvas


def main():
    # Read the logged model inputs and measured states, without rerunning Arena.
    path = Path(sys.argv[1])
    episode, = json.loads((path / 'summary.json').read_text())['episodes']
    rows = [json.loads(line) for line in (path / 'steps.jsonl').read_text().splitlines()]
    if episode['collision_mode'] != 'observe' or len(rows) != episode['steps']:
        raise ValueError('Expected a complete single-environment collision observation')
    slot = episode['slot']
    images = np.load(path / f'{slot}_rgb224.npy', mmap_mode='r')
    trace = [(544 + 386 * r['step'] / (len(rows)-1), 450 - 300*r['next_fork'][1]) for r in rows]
    # Encode one video frame per physical control interval.
    target = path / f'{slot}_observe.mp4'
    command = ['ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '960x540',
               '-r', '10', '-i', '-', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for row in rows:
            frame = draw_frame(images[row['step']], row, trace, slot)
            encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise RuntimeError('Video encoding failed')
    print(target, len(rows), 'frames')


if __name__ == '__main__':
    main()
