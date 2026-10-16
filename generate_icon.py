"""
generate_icon.py — Generates a high-quality .ico file for Estagiaúdio.
"""
from PIL import Image, ImageDraw

def render_master_image() -> Image.Image:
    canvas_size = 1024
    img = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    margin = 48
    bbox = [margin, margin, canvas_size - margin, canvas_size - margin]
    radius = 180
    
    # Modern dark indigo background
    base_color = (20, 24, 38)
    draw.rounded_rectangle(bbox, radius=radius, fill=base_color)

    # Gradient highlight border
    draw.rounded_rectangle(bbox, radius=radius, outline=(99, 102, 241, 230), width=18)

    cx = canvas_size // 2
    cy = canvas_size // 2

    # Draw soundwaves (arcs/vertical bars) on left and right
    bar_color = (129, 140, 248, 240)
    bars = [
        (-320, 160), (-230, 280), (-140, 420),
        (140, 420), (230, 280), (320, 160)
    ]
    for x_offset, height in bars:
        bx = cx + x_offset
        h = height
        b_width = 32
        b_radius = 16
        draw.rounded_rectangle(
            [bx - b_width//2, cy - h//2, bx + b_width//2, cy + h//2],
            radius=b_radius,
            fill=bar_color
        )

    # Draw Microphone in the center
    # Mic Capsule
    mic_w = 120
    mic_h = 260
    mic_top = cy - 200
    mic_bottom = mic_top + mic_h
    mic_box = [cx - mic_w, mic_top, cx + mic_w, mic_bottom]
    draw.rounded_rectangle(mic_box, radius=mic_w, fill=(255, 255, 255))
    
    # Mic inner grill accent
    inner_w = 90
    inner_h = 110
    draw.rounded_rectangle(
        [cx - inner_w, mic_top + 28, cx + inner_w, mic_top + 28 + inner_h],
        radius=inner_w,
        fill=(224, 231, 255)
    )

    # Mic Stand Arc (U-shape)
    u_w = 180
    u_h = 220
    u_top = cy - 80
    u_box = [cx - u_w, u_top, cx + u_w, u_top + u_h]
    draw.arc(u_box, start=0, end=180, fill=(255, 255, 255), width=36)

    # Mic Stand Vertical Stem & Base
    stem_top = u_top + u_h // 2 + 70
    stem_bottom = stem_top + 120
    draw.line([(cx, stem_top), (cx, stem_bottom)], fill=(255, 255, 255), width=36)
    
    base_w = 160
    draw.rounded_rectangle(
        [cx - base_w, stem_bottom, cx + base_w, stem_bottom + 32],
        radius=16,
        fill=(255, 255, 255)
    )

    return img

def main():
    master = render_master_image()
    sizes = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    icon_images = [master.resize(s, Image.Resampling.LANCZOS) for s in sizes]
    
    icon_path = "estagiaudio.ico"
    icon_images[-1].save(icon_path, format="ICO", sizes=sizes)
    print(f"Ícone gerado com sucesso: {icon_path}")

if __name__ == "__main__":
    main()
